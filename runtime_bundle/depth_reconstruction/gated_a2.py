"""Wide CoarseNet and the frozen Gated A2 candidate stage for CF2/CF3."""

from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from a2_support import svd6fit, svd6ica1
from pod_temporal import CoarseNet, block, conv, spatial_features

REFERENCE_COUNT = 24
TARGET_WINDOW = 6


def center_head(width):
    layer = nn.Conv2d(width, 6, 1)
    with torch.no_grad():
        layer.bias[:2].fill_(-3.5)
    return layer


class WideCenterBackbone(CoarseNet):
    def __init__(self):
        super().__init__(24)
        # Match the original T0 initialization order before installing deep_wide.
        self.head = center_head(48)
        self.stem = nn.Sequential(nn.PixelUnshuffle(4), conv(24 * 16, 56, 1))
        self.high = nn.Sequential(block(56))
        self.down1 = conv(56, 88, stride=2)
        self.mid = nn.Sequential(*(block(88) for _ in range(3)))
        self.down2 = conv(88, 128, stride=2)
        self.low = nn.Sequential(*(block(128) for _ in range(4)))
        self.mid_merge = nn.Sequential(conv(88 + 128, 88, 1), block(88))
        self.high_merge = nn.Sequential(conv(56 + 88, 64, 1), block(64))
        self.head = center_head(64)


class WideResidualNet(nn.Module):
    def __init__(self, arm="a2"):
        super().__init__()
        if arm not in ("raw", "early", "a2"):
            raise ValueError(f"Unsupported CoarseNet arm: {arm}")
        self.arm = arm
        self.backbone = WideCenterBackbone()
        if arm == "early":
            self.early = nn.Conv2d(4 * 16, 56, 1, bias=False)
            nn.init.zeros_(self.early.weight)
        if arm == "a2":
            self.residual_stem = nn.Sequential(nn.PixelUnshuffle(4), conv(64, 24, 1), block(24))
            self.residual_mid = nn.Sequential(conv(24, 32, stride=2), block(32))
            self.delta = nn.Sequential(conv(56, 64, 1), block(64), nn.Conv2d(64, 64, 1))
            self.gate = nn.Conv2d(128, 1, 1)
            nn.init.zeros_(self.delta[-1].weight)
            nn.init.zeros_(self.delta[-1].bias)

    def forward(self, image, residual=None):
        net = self.backbone
        if self.arm == "early" and residual is not None:
            project, norm, activate = net.stem[1]
            high = activate(norm(project(net.stem[0](image)) + self.early(net.stem[0](residual))))
        else:
            high = net.stem(image)
        high = net.high(high) + high
        mid = net.down1(high)
        mid = net.mid(mid) + mid
        low = net.down2(mid)
        low = net.low(low) + low
        mid = net.mid_merge(torch.cat((mid, F.interpolate(low, size=mid.shape[-2:], mode="nearest")), dim=1))
        high = net.high_merge(torch.cat((high, F.interpolate(mid, size=high.shape[-2:], mode="nearest")), dim=1))
        if self.arm == "a2" and residual is not None:
            side = self.residual_stem(residual)
            context = F.interpolate(self.residual_mid(side), size=side.shape[-2:], mode="nearest")
            delta = self.delta(torch.cat((side, context), dim=1))
            reliability = F.avg_pool2d(residual[:, 2:3].float(), 4).to(high.dtype)
            gate = torch.sigmoid(self.gate(torch.cat((high, delta), dim=1))) * reliability
            high = high + gate * delta
        return {4: net.head(high).unflatten(1, (3, 2))}


def decode_candidates(heads, limit=600):
    head = heads[4][0]
    score, branch = head[0].float().sigmoid().max(0)
    maxima = score == F.max_pool2d(score[None, None], 3, 1, 1)[0, 0]
    values, flat = score.masked_fill(~maxima, -1).flatten().topk(min(limit, score.numel()))
    y, x = flat // score.shape[-1], flat % score.shape[-1]
    dx, dy = head[1:, branch[y, x], y, x].float().clamp(-.5, .5)
    candidates = torch.stack(((x + dx + .5) * 4, (y + dy + .5) * 4, values), 1)
    candidates = candidates[candidates[:, 2].argsort(descending=True, stable=True)].cpu().numpy()
    return candidates[candidates[:, 2] >= 0]


def recording_frame(path):
    match = re.fullmatch(r"(.*?)(\d+)", path.stem)
    if match is not None:
        return (path.parent, match[1].casefold()), int(match[2])
    return None, None


def reference_windows(images, context):
    """Keep the stage range chosen by the caller and hold out each six-frame block."""
    recordings = defaultdict(dict)
    for path in dict.fromkeys(p.resolve() for p in (*images, *context)):
        key, index = recording_frame(path)
        if key is None:
            continue
        # A renamed extension with the same frame index is only one observation.
        recordings[key].setdefault(index, path)
    windows = {}
    for key, entries in recordings.items():
        order = sorted(entries)
        for start in range(0, len(order), TARGET_WINDOW):
            targets = order[start:start + TARGET_WINDOW]
            outside = order[:start] + order[start + len(targets):]
            middle = (targets[0] + targets[-1]) / 2
            nearest = sorted(outside, key=lambda i: (abs(i-middle), i))[:REFERENCE_COUNT]
            refs = tuple(str(entries[i]) for i in sorted(nearest)) if len(nearest)==REFERENCE_COUNT else ()
            windows.update({(key, n): refs for n in targets})
    return {path: windows.get(recording_frame(path.resolve()), ()) for path in images}


def raw_ignore_mask(raw, background=None, sigma=2.):
    signal = raw.astype(np.float32)
    if background is not None:
        signal = signal - background
    local = np.abs(signal - cv2.GaussianBlur(signal, (0, 0), 2.2))
    cutoff = max(6., 3 * sigma, float(np.quantile(local[::2, ::2], .997)))
    candidates = (local >= cutoff) & (local == cv2.dilate(local, np.ones((7, 7), np.uint8)))
    return cv2.dilate(candidates.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0


@lru_cache(maxsize=4)
def background_basis(references, shape, device):
    settings = svd6ica1.FitConfig(alpha=.5, iterations=2, use_teacher=False)
    settings.residual_rank = 0
    with torch.cuda.device(device):
        state = svd6fit.fit_window([Path(p) for p in references], np.zeros(shape, bool), settings)
    return (state["mean"], state["modes"].reshape(-1, *shape),
            state["valid"].mean(axis=0, dtype=np.float32), float(state["sigma"]))


def residual_channels(image, references, device, *, basis_provider=background_basis):
    mean, modes, support, sigma = basis_provider(references, image.shape, device)
    ri = image.astype(np.float32) - mean
    absolute = np.abs(ri)
    compact = np.maximum(absolute - cv2.GaussianBlur(absolute, (0, 0), 6), 0)
    shield = cv2.dilate((compact > max(4., 3*sigma)).astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    valid = (image > 3) & (image < 250) & (support >= .4) & ~shield
    valid[:6] = valid[-6:] = False
    valid[:, :6] = valid[:, -6:] = False
    probe = valid[::4, ::4]
    if np.count_nonzero(probe) < 200:
        return None
    source = np.concatenate((np.ones((1,*image.shape), np.float32), modes))
    predictor = torch.as_tensor(source[:, ::4, ::4][:, probe].T, device=device)
    observation = torch.as_tensor(ri[::4, ::4][probe], device=device)
    weight = torch.ones_like(observation)
    penalty = torch.eye(predictor.shape[1], device=device) * 1e-5
    for _ in range(3):
        coeff = torch.linalg.solve(predictor.T @ (predictor * weight[:, None]) + penalty,
                                   predictor.T @ (observation * weight))
        error = observation - predictor @ coeff
        cutoff = 4.685 * (error.abs().median() * 1.4826).clamp_min(.7)
        weight = (1 - (error / cutoff).square()).clamp_min(0).square()
    bg = np.clip(mean + torch.einsum("i,ihw->hw", coeff, torch.as_tensor(source, device=device)).cpu().numpy(), 0, 255)
    if not np.isfinite(bg).all():
        return None
    reliability = np.clip((support-.15)/.8,0,1).astype(np.float32)
    reliability[(image <= 3) | (image >= 250)] = 0
    if not reliability.any():
        return None
    residual = (image.astype(np.float32) - bg) / np.maximum(bg - 20, 12)
    residual[reliability == 0] = 0
    return np.stack((np.maximum(-residual,0), np.maximum(residual,0), reliability,
                     (reliability > 0).astype(np.float32)))


@lru_cache(maxsize=2048)
def image_size(path):
    with Image.open(path) as image:
        return image.size


class GatedA2Detector:
    def __init__(self, path, device, group, pitch_um):
        if group not in ("CF2", "CF3"):
            raise ValueError("Gated A2 权重支持 CF2 和 CF3。")
        state = torch.load(path, map_location="cpu", weights_only=True)
        config = state["config"]
        if config["arm"] != "a2" or config["background"] != "svd6":
            raise ValueError("Gated A2 权重与保护 SVD6 推理结构不匹配。")
        self.net = WideResidualNet()
        self.net.load_state_dict(state["weights"], strict=True)
        self.net.to(device=device, memory_format=torch.channels_last).eval()
        self.dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0]>=8 else torch.float16
        self.device, self.group, self.pitch_um = device, group, pitch_um

    @torch.inference_mode()
    def predict(self, gray, references, check_stop):
        status = "gated_a2_raw_insufficient_references"
        residual = None
        if len(references) == REFERENCE_COUNT:
            check_stop()
            try:
                if all(image_size(path) == gray.shape[::-1] for path in references):
                    # The event detector may have enabled TF32 in this worker.
                    allow_tf32 = torch.backends.cuda.matmul.allow_tf32
                    try:
                        torch.backends.cuda.matmul.allow_tf32 = False
                        residual = residual_channels(gray, references, self.device)
                    finally:
                        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
                    status = "gated_a2_svd6" if residual is not None else "gated_a2_raw_unreliable_fit"
                else:
                    status = "gated_a2_raw_reference_shape"
            except OSError:
                status = "gated_a2_raw_reference_unreadable"
        check_stop()
        features = spatial_features(gray, self.group, self.device, check_stop, pitch_um=self.pitch_um, as_tensor=True)
        h,w = gray.shape
        pad = (0, (-w)%4, 0, (-h)%4)

        def tensor(channels):
            return F.pad(channels[None], pad, mode="replicate").contiguous(memory_format=torch.channels_last)

        side = None if residual is None else tensor(torch.as_tensor(residual, device=self.device, dtype=torch.float16))
        with torch.autocast("cuda", dtype=self.dtype):
            heads = self.net(tensor(features), side)
        candidates = decode_candidates(heads)
        inside = (candidates[:, 0] < w) & (candidates[:, 1] < h)
        return candidates[inside], status
