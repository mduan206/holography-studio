"""Inference components for the CF2/CF3 POD and attention reconstruction."""

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
import torch
from torch import nn
import torch.nn.functional as F

from holography_core.particle_bodies import segment_seeded_body
from holography_core.particles import _feret_diameters_px


EXTENTS = {"CF2": 50.0, "CF3": 35.0}
# Reference pitches for the frozen inference models and the legacy standalone pipeline.
PITCH = {"CF2": 10.0, "CF2_calibrated": 20.0 / 2.08, "CF2_ordinary": 20.0 / 1.50, "CF3": 20.0 / 3.15}
DETECTION_SIZES = (1280, 1536, 1792)
PLANES = 40
RIM = 96
GRID = 15
SIZING_WINDOWS = ((56, 128), (95, 192), (130, 256), (float("inf"), 512))
ADAPTIVE_SCALES_PX = (2.5, 3.5, 5.5, 8., 12., 18., 26., 37., 52., 68., 90., 120., 160., 210.)
FLOW_POD_FRAME_CAP = 32
FLOW_POD_SMOOTHING_PX = 5.0
FLOW_RELIABILITY_FLOOR = 0.15
FLOW_SIGNAL_FLOOR = 0.005


def read_gray(path):
    with Image.open(path) as image:
        if image.mode not in ("I", "F") and not image.mode.startswith("I;16"):
            return np.array(image.convert("L"))
        pixels = np.asarray(image, dtype=np.float32)
        if not np.isfinite(pixels).all() or pixels.min() < 0 or pixels.max() > 65535:
            raise ValueError(f"不支持的灰度范围：{path}")
        if image.mode.startswith("I;16") or pixels.max() > 255:
            pixels = pixels / 257
        return np.rint(pixels).astype(np.uint8)


def relative_signal(gray, reference):
    base = reference.astype(np.float32)
    delta = gray.astype(np.float32) - base
    headroom = 255 - base
    # Match the refocused detector's training input, including the bright-tone inverse.
    recoverable = (delta > 0) & (headroom >= 12)
    delta[recoverable] *= headroom[recoverable] / np.maximum(
        headroom[recoverable] - delta[recoverable], headroom[recoverable] * 0.20
    )
    return np.clip(-delta / (0.55 * np.maximum(base, 24)), -1.5, 1.0)


def raw_signal(gray):
    raw = gray.astype(np.float32)
    h, w = raw.shape
    lp_mid = cv2.GaussianBlur(raw, (0, 0), 45)
    small = cv2.resize(raw, (max(8, w // 8), max(8, h // 8)), interpolation=cv2.INTER_AREA)
    lp_broad = cv2.resize(cv2.GaussianBlur(small, (0, 0), 18), (w, h), interpolation=cv2.INTER_LINEAR)
    lowpass = 0.25 * lp_mid + 0.75 * lp_broad
    return (lowpass - raw) / np.maximum(lowpass, 24)


@lru_cache(maxsize=12)
def phase_per_mm(height, width, group, device, *, pitch_um=None):
    pitch = (PITCH[group] if pitch_um is None else pitch_um) * 1e-6
    fx = torch.fft.rfftfreq(width, d=pitch, device=device, dtype=torch.float64)
    fy = torch.fft.fftfreq(height, d=pitch, device=device, dtype=torch.float64)
    radius = fx[None] ** 2 + fy[:, None] ** 2
    inv_wavelength = 1 / 532e-9
    return (-2 * np.pi * 1e-3 * radius / (torch.sqrt(inv_wavelength ** 2 - radius) + inv_wavelength)).float()


def refocus_features(signal, group, device, check_stop):
    padded = F.pad(torch.from_numpy(signal).to(device), (RIM, RIM, RIM, RIM))
    shape = padded.shape
    phase = phase_per_mm(*shape, group, device)
    spectrum = torch.fft.rfft2(padded)
    z = (torch.arange(PLANES, device=device, dtype=torch.float32) + 0.5) * EXTENTS[group] / PLANES
    maxima = []
    for start in (0, PLANES // 2):
        top = torch.full_like(padded, -torch.inf)
        for i in range(start, start + PLANES // 2, 4):
            check_stop()
            field = torch.fft.irfft2(spectrum * torch.cos(z[i:i + 4, None, None] * phase), s=shape)
            top = torch.maximum(top, field.amax(dim=0))
        maxima.append(top[RIM:-RIM, RIM:-RIM] / 0.95)
    features = torch.stack(((padded[RIM:-RIM, RIM:-RIM] + 0.5) / 1.55, *maxima), dim=-1)
    return (features * 255).round().clamp(0, 255).to(torch.uint8).cpu().numpy()


def detect_particles(model, features, device, confidence, check_stop):
    from torchvision.ops import nms
    from ultralytics.utils.metrics import box_iou

    image = features[..., ::-1].copy()
    mirrored = image[:, ::-1].copy()
    width = image.shape[1]
    views = []
    for size in DETECTION_SIZES:
        for flipped, view in enumerate((image, mirrored)):
            check_stop()
            result = model.predict(view, imgsz=size, device=device.index, quantize=16, conf=0.001,
                                   max_det=450, verbose=False)[0]
            boxes = result.boxes.data[:, :5].cpu().float()
            if flipped:
                boxes[:, [0, 2]] = width - boxes[:, [2, 0]]
            views.append(boxes)
    combined = torch.cat(views)
    chosen = nms(combined[:, :4], combined[:, 4], 0.5)[:450]
    merged = combined[chosen].clone()
    if len(merged):
        strengths, assignment = box_iou(combined[:, :4], merged[:, :4]).max(dim=1)
        close = strengths >= 0.5
        votes = combined[close, 4].square()
        weighted = torch.zeros_like(merged[:, :4])
        total = torch.zeros_like(merged[:, 4])
        weighted.index_add_(0, assignment[close], combined[close, :4] * votes[:, None])
        total.index_add_(0, assignment[close], votes)
        merged[:, :4] = weighted / total[:, None]
    selected = merged[(merged[:, 4] >= confidence) & (merged[:, 2:4] > merged[:, :2]).all(dim=1)]
    return selected.numpy()


@dataclass
class PodBackground:
    mean: np.ndarray
    modes: np.ndarray
    smoothing_px: float = 0.0

    @classmethod
    def from_images(cls, paths, device, check_stop, *, smoothing_px=0.0, max_rank=4):
        check_stop()
        first = read_gray(paths[0])
        snapshots = torch.empty((len(paths), first.size), device=device, dtype=torch.float32)
        for i, path in enumerate(paths):
            check_stop()
            image = first if i == 0 else read_gray(path)
            if image.shape != first.shape:
                raise ValueError(f"背景序列图像尺寸不一致：{path}")
            if smoothing_px:
                image = cv2.GaussianBlur(image.astype(np.float32), (0, 0), smoothing_px)
            snapshots[i] = torch.from_numpy(image.reshape(-1)).to(device)
        mean = snapshots.mean(dim=0)
        snapshots -= mean
        rank = min(max_rank, len(paths) - 1)
        if rank:
            _, vectors = torch.linalg.eigh(snapshots @ snapshots.T / (len(paths) - 1))
            modes = ((vectors[:, -rank:].T @ snapshots) / np.sqrt(len(paths) - 1)).cpu().numpy()
        else:
            modes = np.empty((0, first.size), dtype=np.float32)
        return cls(mean.cpu().numpy().reshape(first.shape), modes.reshape(rank, *first.shape), smoothing_px)

    def fit(self, gray, boxes, excluded):
        mask = (self.mean >= 24) & (gray >= 8) & (gray <= 248) & ~excluded
        height, width = gray.shape
        for x0, y0, x1, y1 in boxes:
            left, top = max(0, int(np.floor(x0)) - 8), max(0, int(np.floor(y0)) - 8)
            right, bottom = min(width, int(np.ceil(x1)) + 8), min(height, int(np.ceil(y1)) + 8)
            mask[top:bottom, left:right] = False
        mask = mask[::5, ::5]
        count = int(mask.sum())
        if count < 100:
            return self.mean.clip(1, 254), count
        modal = self.modes[:, ::5, ::5][:, mask].T
        design = np.column_stack((np.ones(count, dtype=np.float32), modal))
        fit_image = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), self.smoothing_px) if self.smoothing_px else gray
        difference = fit_image[::5, ::5][mask] - self.mean[::5, ::5][mask]
        ridge = np.diag([0.001, *np.full(len(self.modes), 0.25 * count)])
        weights = np.ones_like(difference)
        for _ in range(4):
            weighted = design.T * weights
            coeff = np.linalg.solve(weighted @ design + ridge, weighted @ difference)
            coeff = np.clip(coeff, [-20, *np.full(len(self.modes), -3)], [20, *np.full(len(self.modes), 3)])
            error = np.abs(difference - design @ coeff)
            threshold = max(1.0, 1.5 * 1.4826 * float(np.median(error)))
            weights = np.minimum(1.0, threshold / np.maximum(error, 0.001)).astype(np.float32)
        correction = np.einsum("k,khw->hw", coeff[1:].astype(np.float32), self.modes)
        return (self.mean + np.float32(coeff[0]) + correction).clip(1, 254), count


def conv(inputs, channels, stride=1):
    return nn.Sequential(nn.Conv2d(inputs, channels, 3, stride, 1, bias=False),
                         nn.BatchNorm2d(channels), nn.SiLU())


class RawDepthCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            conv(2, 24), conv(24, 32, 2), conv(32, 40), conv(40, 56, 2),
            conv(56, 64), conv(64, 80, 2), conv(80, 96, 2), nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(),
        )
        self.regressor = nn.Sequential(
            nn.Linear(96 * 9 + 3, 192), nn.LayerNorm(192), nn.SiLU(), nn.Dropout(0.08), nn.Linear(192, PLANES),
        )

    def forward(self, pixels, geometry):
        images = pixels.float().div(255)
        images = (images - images.mean(dim=(2, 3), keepdim=True)) * 4
        return self.regressor(torch.cat((self.features(images), geometry), dim=1))


@lru_cache(maxsize=4)
def stencil_axes(device):
    axis = torch.linspace(-0.8, 0.8, GRID, device=device)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    return x, y


class AttentionCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.SiLU(),
            nn.Conv2d(16, 24, 3, padding=2, dilation=2), nn.SiLU(),
            nn.Conv2d(24, 16, 3, padding=1), nn.SiLU(), nn.Conv2d(16, 1, 1),
        )

    def forward(self, stencils):
        properties = stencils - stencils.mean(dim=(1, 2), keepdim=True)
        properties = properties / stencils.std(dim=(1, 2), keepdim=True).clamp_min(0.01)
        axes = torch.stack(stencil_axes(stencils.device)).expand(len(stencils), -1, -1, -1)
        return self.net(torch.cat((properties[:, None], axes), dim=1)).squeeze(1)


def box_centers(boxes):
    return (boxes[:, :2] + boxes[:, 2:4]) / 2 - 0.5


def estimate_depth(model, gray, boxes, group, device, check_stop, *, extent=None, batch_size=64):
    sizes = boxes[:, 2:4] - boxes[:, :2]
    radius = 88
    padded = cv2.copyMakeBorder(gray, radius, radius, radius, radius, cv2.BORDER_REFLECT_101)
    centers = np.rint(box_centers(boxes)).astype(int) + radius
    output = np.empty(len(boxes), dtype=np.float32)
    bins = torch.arange(PLANES, dtype=torch.float32, device=device) + 0.5
    if extent is not None:
        bins *= extent / PLANES
    for start in range(0, len(boxes), batch_size):
        check_stop()
        sub = slice(start, start + batch_size)
        patches = [(padded[y - 32:y + 32, x - 32:x + 32],
                    cv2.resize(padded[y - 80:y + 80, x - 80:x + 80], (64, 64), interpolation=cv2.INTER_AREA))
                   for x, y in centers[sub]]
        pixels = torch.from_numpy(np.asarray(patches)).to(device).contiguous(memory_format=torch.channels_last)
        geometry = np.column_stack((np.log1p(sizes[sub]) / 5,
                                    np.full(len(patches), group == "CF3"))).astype(np.float32)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(pixels, torch.from_numpy(geometry).to(device))
        depth = logits.float().softmax(1) @ bins
        output[sub] = (depth if extent is not None else depth * EXTENTS[group] / PLANES).cpu().numpy()
    return output


def propagate_crops(signal, centers, depths, side, group, device, *, pitch_um=None):
    radius = side // 2
    padded = np.pad(signal, radius)
    crops = np.stack([padded[y:y + side, x:x + side] for x, y in centers])
    phase = phase_per_mm(side, side, group, device, pitch_um=pitch_um)
    spectrum = torch.fft.rfft2(torch.from_numpy(crops).to(device))[:, None]
    z = torch.as_tensor(depths, device=device, dtype=torch.float32)
    return torch.fft.irfft2(spectrum * torch.cos(z[..., None, None] * phase), s=(side, side))


def flow_reliability(observed, flow):
    residual = (observed - flow).abs() + FLOW_SIGNAL_FLOOR
    unexplained = residual / (residual + flow.abs())
    return FLOW_RELIABILITY_FLOOR + (1 - FLOW_RELIABILITY_FLOOR) * unexplained


def focus_peaks(model, signal, boxes, coarse, group, device, check_stop, *, extent=None, flow_signal=None,
                flow_strength=1.0, pitch_um=None):
    dimensions = boxes[:, 2:4] - boxes[:, :2]
    centers = box_centers(boxes)
    anchors = np.rint(centers).astype(int)
    extent = EXTENTS[group] if extent is None else extent
    axial = np.clip(coarse, 4.05, extent - 4.05)[:, None] + np.arange(-4, 5, dtype=np.float32)
    x, y = stencil_axes(device)
    prior = torch.sigmoid(9 * (0.51 - torch.sqrt(x.square() + y.square())))
    result = np.empty(len(coarse), dtype=np.float32)

    def normalized(curve):
        low, high = curve.amin(dim=1, keepdim=True), curve.amax(dim=1, keepdim=True)
        return (curve - low) / (high - low).clamp_min(1e-6)

    def average(pixels, weights):
        return (pixels * weights[:, None]).sum(dim=(-2, -1)) / weights.sum(dim=(-2, -1)).clamp_min(1e-6)[:, None]

    for side in (128, 192):
        selected = np.flatnonzero((dimensions.max(axis=1) < 60) == (side == 128))
        for start in range(0, len(selected), 32):
            check_stop()
            sub = selected[start:start + 32]
            planes = propagate_crops(signal, anchors[sub], axial[sub], side, group, device, pitch_um=pitch_um)
            size = torch.from_numpy(dimensions[sub]).to(device).clamp_min(3.0)
            offset = torch.from_numpy((centers[sub] - anchors[sub]).astype(np.float32)).to(device)
            gx = (offset[:, 0, None, None] + size[:, 0, None, None] * x + 0.5) * 2 / side
            gy = (offset[:, 1, None, None] + size[:, 1, None, None] * y + 0.5) * 2 / side
            grid = torch.stack((gx, gy), dim=-1)
            profiles = F.grid_sample(planes, grid, padding_mode="border", align_corners=False)
            depth = torch.from_numpy(axial[sub]).to(device)
            row = torch.arange(len(sub), device=device)
            initial_level = (depth - torch.from_numpy(coarse[sub]).to(device)[:, None]).abs().argmin(1)
            weight = 0.10 * prior + 0.90 * model(profiles[row, initial_level]).sigmoid()
            dx, dy = profiles.diff(dim=-1), profiles.diff(dim=-2)
            contrast_signal = profiles
            gx_energy, gy_energy = dx.square(), dy.square()
            if flow_signal is not None:
                flow_planes = propagate_crops(flow_signal, anchors[sub], axial[sub], side, group, device, pitch_um=pitch_um)
                flow = F.grid_sample(flow_planes, grid, padding_mode="border", align_corners=False)
                def reliability(observed, explained):
                    value = flow_reliability(observed, explained)
                    return value if flow_strength == 1 else 1 - flow_strength * (1 - value)

                contrast_signal = profiles * reliability(profiles, flow)
                gx_energy *= reliability(dx, flow.diff(dim=-1))
                gy_energy *= reliability(dy, flow.diff(dim=-2))
            contrast = average(contrast_signal, weight) - average(contrast_signal, 1 - weight)
            wx = (weight[..., 1:] + weight[..., :-1]) / 2
            wy = (weight[..., 1:, :] + weight[..., :-1, :]) / 2
            gradient = average(gx_energy, wx) + average(gy_energy, wy)
            score = 0.70 * normalized(contrast) + 0.30 * normalized(gradient)
            index = score.argmax(dim=1)
            left, right = (index - 1).clamp_min(0), (index + 1).clamp_max(8)
            lo, peak, hi = score[row, left], score[row, index], score[row, right]
            fraction = (0.5 * (lo - hi) / (lo - 2 * peak + hi).clamp(max=-1e-8)).clamp(-0.5, 0.5)
            fraction = torch.where((left != index) & (right != index), fraction, 0)
            result[sub] = (depth[row, index] + fraction).cpu().numpy()
    return result


def _score_seeded_body(plane, body, plane_bg):
    """Score a candidate body by background-normalized core contrast and boundary sharpness."""
    (x0, y0, x1, y1), mask = body
    area = int(mask.sum())
    eq_d = 2.0 * float(np.sqrt(area / np.pi))
    outer_r = max(2, int(round(0.30 * eq_d)))
    h, w = plane.shape
    rx0, ry0 = max(0, x0 - outer_r), max(0, y0 - outer_r)
    rx1, ry1 = min(w, x1 + outer_r), min(h, y1 + outer_r)
    roi = plane[ry0:ry1, rx0:rx1]
    m_loc = np.zeros(roi.shape, dtype=np.uint8)
    m_loc[y0 - ry0:y1 - ry0, x0 - rx0:x1 - rx0] = mask.astype(np.uint8)

    k_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * outer_r + 1, 2 * outer_r + 1))
    k_3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ring_out = (cv2.dilate(m_loc, k_out) > 0) & (m_loc == 0)
    rim_out = (cv2.dilate(m_loc, k_3) > 0) & (m_loc == 0)
    eroded = cv2.erode(m_loc, k_3) > 0
    rim_in = (m_loc > 0) & (~eroded)
    if not rim_in.any():
        rim_in = m_loc > 0

    denom = max(float(plane_bg), 1e-6)
    bg_val = float(np.median(roi[ring_out])) if ring_out.any() else denom
    core_contrast = max(0.0, (bg_val - float(np.mean(roi[m_loc > 0]))) / denom)
    edge_step = max(0.0, (float(np.mean(roi[rim_out])) - float(np.mean(roi[rim_in]))) / denom) if rim_out.any() else 0.0
    return core_contrast * (0.5 + edge_step)


def _needs_larger_crop(plane, res, pitch, side):
    if side >= 512:
        return False
    if res is not None and res["longest_diameter_um"] / pitch > 0.38 * side:
        return True
    mid = side // 2
    p90 = float(np.percentile(plane, 90))
    center_val = float(np.median(plane[max(0, mid - 2):mid + 3, max(0, mid - 2):mid + 3]))
    if center_val >= 0.82 * p90:
        return False
    b = min(10, max(3, side // 12))
    border = np.ones((side, side), dtype=bool)
    border[b:-b, b:-b] = False
    if float((plane[border] < 0.82 * p90).mean()) > 0.12:
        return True
    if res is None:
        r_mid = max(6, side // 5)
        mid_disk = plane[max(0, mid - r_mid):mid + r_mid + 1, max(0, mid - r_mid):mid + r_mid + 1]
        return float(np.median(mid_disk)) < 0.84 * p90
    return False


def measure_contours(signal, boxes, depths, group, device, check_stop, *, adaptive=False, include_bbox=False,
                     pitch_um=None):
    spans = (boxes[:, 2:4] - boxes[:, :2]).max(axis=1)
    anchors = np.rint(box_centers(boxes)).astype(int)
    height, width = signal.shape
    pitch = PITCH[group] if pitch_um is None else pitch_um
    result = [None] * len(boxes)
    promote_256 = []
    promote_512 = []
    lower = 0
    for limit, side in SIZING_WINDOWS:
        selected = np.flatnonzero((spans > lower) & (spans <= limit))
        lower = limit
        for start in range(0, len(selected), 24):
            check_stop()
            sub = selected[start:start + 24]
            planes = (1 - propagate_crops(signal, anchors[sub], depths[sub, None], side, group, device, pitch_um=pitch_um))
            for i, plane in zip(sub, planes[:, 0].cpu().numpy(), strict=True):
                mid = side // 2
                res = contour_metrics(plane, (mid, mid), anchors[i] - mid, (height, width), spans[i], pitch,
                                      adaptive=adaptive, include_bbox=include_bbox)
                result[i] = res
                if adaptive and _needs_larger_crop(plane, res, pitch, side):
                    (promote_256 if side < 256 else promote_512).append(int(i))

    if adaptive:
        for side, queue in ((256, promote_256), (512, promote_512)):
            if not queue:
                continue
            selected = np.asarray(queue, dtype=np.intp)
            for start in range(0, len(selected), 24):
                check_stop()
                sub = selected[start:start + 24]
                planes = (1 - propagate_crops(signal, anchors[sub], depths[sub, None], side, group, device, pitch_um=pitch_um))
                for i, plane in zip(sub, planes[:, 0].cpu().numpy(), strict=True):
                    mid = side // 2
                    seed_span = max(float(spans[i]), side * 0.25)
                    res = contour_metrics(plane, (mid, mid), anchors[i] - mid, (height, width), seed_span, pitch,
                                          adaptive=True, include_bbox=include_bbox)
                    if res is not None:
                        result[i] = res
                    if side == 256 and _needs_larger_crop(plane, res, pitch, side):
                        promote_512.append(int(i))
    return result


def _fourier_4x_subpixel_metrics(plane, center, offset, shape, pitch, *, include_bbox=False, thr_frac=0.52):
    """4x Fourier zero-padded sub-pixel FWHM contour sizing for tiny (< 5.2 px) particles."""
    height, width = shape
    cx, cy = int(center[0]), int(center[1])
    mid = min(cx, cy, plane.shape[1] - cx, plane.shape[0] - cy)
    if mid < 8:
        return None
    half_loc = min(32, (mid // 2) * 2)
    if half_loc < 8:
        return None
    side_loc = 2 * half_loc
    p_loc = np.asarray(plane[cy - half_loc:cy + half_loc, cx - half_loc:cx + half_loc], dtype=np.float32)
    p_mean = float(p_loc.mean())
    spec = np.fft.fftshift(np.fft.fft2(p_loc - p_mean))
    pad_n = 4 * side_loc
    fpad = np.zeros((pad_n, pad_n), dtype=np.complex64)
    k0 = (pad_n - side_loc) // 2
    fpad[k0:k0 + side_loc, k0:k0 + side_loc] = spec
    p4 = np.fft.ifft2(np.fft.ifftshift(fpad)).real * 16.0 + p_mean

    m0 = side_loc
    roi = p4[m0:m0 + 2 * side_loc, m0:m0 + 2 * side_loc]
    roi_mid = side_loc
    yy, xx = np.ogrid[:roi.shape[0], :roi.shape[1]]
    r2 = (xx - roi_mid) ** 2 + (yy - roi_mid) ** 2
    r_bg = min(36, max(16, int(round(0.65 * roi_mid))))
    bg = float(np.median(roi[r2 >= r_bg * r_bg]))

    search = np.where(r2 <= 10 * 10, roi, np.inf)
    sy, sx = np.unravel_index(int(np.argmin(search)), roi.shape)
    core = float(np.median(roi[max(0, sy - 1):sy + 2, max(0, sx - 1):sx + 2]))
    contrast = bg - core
    if contrast < 0.06 * max(abs(bg), 1e-6):
        return None

    fg = roi <= (bg - thr_frac * contrast)
    labels, _ = ndimage.label(fg, structure=np.ones((3, 3), dtype=bool))
    lbl_id = int(labels[sy, sx])
    if lbl_id == 0:
        return None
    mask_full = ndimage.binary_fill_holes(labels == lbl_id)
    if mask_full[0].any() or mask_full[-1].any() or mask_full[:, 0].any() or mask_full[:, -1].any():
        return None

    rows, cols = np.nonzero(mask_full)
    area_subpx = len(rows)
    if area_subpx < 4:
        return None
    area_px = area_subpx / 16.0
    eq_px = float(2.0 * np.sqrt(area_px / np.pi))
    bx0, bx1 = int(cols.min()), int(cols.max()) + 1
    by0, by1 = int(rows.min()), int(rows.max()) + 1
    span_px = max(bx1 - bx0, by1 - by0) / 4.0
    if not (1.2 <= eq_px <= 5.5) or span_px > 12.0:
        return None

    # Native top-left corner of roi in plane coordinates is (cx - half_loc + m0 / 4.0, cy - half_loc + m0 / 4.0).
    base_x = cx - half_loc + m0 / 4.0 + float(offset[0])
    base_y = cy - half_loc + m0 / 4.0 + float(offset[1])
    cent_x = base_x + float(cols.mean()) / 4.0 + 0.5
    cent_y = base_y + float(rows.mean()) / 4.0 + 0.5
    if np.hypot(cent_x - (cx + offset[0] + 0.5), cent_y - (cy + offset[1] + 0.5)) > 2.5:
        return None

    left_px = base_x + bx0 / 4.0
    top_px = base_y + by0 / 4.0
    right_px = base_x + bx1 / 4.0
    bottom_px = base_y + by1 / 4.0
    if left_px < 0 or top_px < 0 or right_px > width or bottom_px > height:
        return None

    sub_mask = mask_full[by0:by1, bx0:bx1]
    long_sub, short_sub = _feret_diameters_px(sub_mask)
    long_px, short_px = long_sub / 4.0, short_sub / 4.0
    result = dict(
        centroid_x_px=float(cent_x),
        centroid_row_px_from_top=float(cent_y),
        apparent_area_px=float(area_px),
        apparent_area_um2=float(area_px * pitch ** 2),
        apparent_equivalent_diameter_um=float(eq_px * pitch),
        longest_diameter_um=float(long_px * pitch),
        shortest_diameter_um=float(short_px * pitch),
    )
    if include_bbox:
        contour, _ = cv2.findContours(sub_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        perimeter = cv2.arcLength(max(contour, key=cv2.contourArea), True) / 4.0
        result.update(
            contour_left_px=int(np.floor(left_px)),
            contour_top_px=int(np.floor(top_px)),
            contour_right_px=int(np.ceil(right_px)),
            contour_bottom_px=int(np.ceil(bottom_px)),
            circularity=min(1., 4 * np.pi * area_px / perimeter ** 2) if perimeter > 0 else None,
        )
    return result


def contour_metrics(plane, center, offset, shape, nominal, pitch, *, adaptive=False, include_bbox=False):
    height, width = shape
    mid = min(*center, plane.shape[1] - center[0], plane.shape[0] - center[1])
    if mid <= 2:
        return None
    limit = (mid - 2) / .9
    if not adaptive:
        body = segment_seeded_body(plane, center, min(float(nominal), limit), polarity=-1)
        if body is None:
            return None
    else:
        candidates = sorted(
            {*(s for s in ADAPTIVE_SCALES_PX if s <= limit), *([float(nominal)] if float(nominal) <= limit else [])}
        )
        plane_bg = float(np.percentile(plane, 85))
        cx, cy = int(center[0]), int(center[1])
        core_min = float(plane[max(0, cy - 2):cy + 3, max(0, cx - 2):cx + 3].min())
        if core_min >= 0.96 * plane_bg:
            candidates = [s for s in candidates if s <= 18.0]
        body, best_score = None, -1.0
        for span in candidates:
            cand = segment_seeded_body(plane, center, span, polarity=-1)
            if cand is None:
                continue
            score = _score_seeded_body(plane, cand, plane_bg)
            if body is None or score > best_score + 1e-5:
                body, best_score = cand, score
        if body is None:
            if (plane_bg - core_min) / max(abs(plane_bg), 1e-6) >= 0.08:
                return _fourier_4x_subpixel_metrics(plane, center, offset, shape, pitch, include_bbox=include_bbox)
            return None
        eq_px_1x = 2.0 * float(np.sqrt(int(body[1].sum()) / np.pi))
        if eq_px_1x < 5.2:
            sub_res = _fourier_4x_subpixel_metrics(plane, center, offset, shape, pitch, include_bbox=include_bbox)
            if sub_res is not None:
                return sub_res
    (x0, y0, x1, y1), mask = body
    offset_x, offset_y = offset
    if x0 + offset_x < 0 or y0 + offset_y < 0 or x1 + offset_x > width or y1 + offset_y > height:
        return None
    rows, columns = np.nonzero(mask)
    area = len(rows)
    long, short = _feret_diameters_px(mask)
    result = dict(
        centroid_x_px=float(columns.mean() + x0 + offset_x + 0.5),
        centroid_row_px_from_top=float(rows.mean() + y0 + offset_y + 0.5),
        apparent_area_px=area, apparent_area_um2=area * pitch ** 2,
        apparent_equivalent_diameter_um=2 * np.sqrt(area / np.pi) * pitch,
        longest_diameter_um=long * pitch, shortest_diameter_um=short * pitch,
    )
    if include_bbox:
        contour, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        perimeter = cv2.arcLength(max(contour, key=cv2.contourArea), True)
        result.update(contour_left_px=int(x0 + offset_x), contour_top_px=int(y0 + offset_y),
                      contour_right_px=int(x1 + offset_x), contour_bottom_px=int(y1 + offset_y),
                      circularity=min(1., 4*np.pi*area/perimeter**2) if perimeter > 0 else None)
    return result
