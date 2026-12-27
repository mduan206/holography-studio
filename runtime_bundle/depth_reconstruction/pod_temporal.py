"""Full-frame spatial and temporal coarse localization for CF2/CF3 holograms."""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn
import torch.nn.functional as F

from pod_attention_inference import RIM, phase_per_mm


ASSETS = Path(__file__).resolve().parent.parent / 'codexing file' / 'pod_background_reconstruction_20261127' / 'signed_coarse_recall_20261128'
MODEL_PATHS = {
    'refocus': ASSETS / 'refocus_best.pt',
    'difference': ASSETS / 'two_frame_difference_20261129' / 'difference_best.pt',
    'difference_only': ASSETS / 'two_frame_difference_20261129' / 'difference_only_best.pt',
}
DEPTH_MM = 100.


def conv(cin, cout, kernel=3, stride=1, groups=1):
    return nn.Sequential(nn.Conv2d(cin, cout, kernel, stride, kernel // 2, groups=groups, bias=False),
                         nn.BatchNorm2d(cout), nn.SiLU(inplace=True))


def block(width):
    return nn.Sequential(conv(width, width, groups=width), conv(width, width, 1),
                         conv(width, width, groups=width), conv(width, width, 1))


class CoarseNet(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.stem = nn.Sequential(nn.PixelUnshuffle(4), conv(channels * 16, 40, 1))
        self.high = block(40)
        self.down1 = conv(40, 64, stride=2)
        self.mid = block(64)
        self.down2 = conv(64, 96, stride=2)
        self.low = nn.Sequential(block(96), block(96))
        self.mid_merge = nn.Sequential(conv(64 + 96, 64, 1), block(64))
        self.high_merge = nn.Sequential(conv(40 + 64, 48, 1), block(48))
        self.head = nn.Conv2d(48, 8, 1)

    def forward(self, image):
        high = self.stem(image)
        high = self.high(high) + high
        mid = self.down1(high)
        mid = self.mid(mid) + mid
        low = self.down2(mid)
        low = self.low(low) + low
        mid = self.mid_merge(torch.cat((mid, F.interpolate(low, size=mid.shape[-2:], mode='nearest')), dim=1))
        high = self.high_merge(torch.cat((high, F.interpolate(mid, size=high.shape[-2:], mode='nearest')), dim=1))
        return self.head(high).unflatten(1, (4, 2))


def load_coarse(name, device):
    checkpoint = torch.load(MODEL_PATHS[name], map_location='cpu', weights_only=True)
    if checkpoint['variant'] != name:
        raise ValueError(f'粗定位模型类型与权重不一致：{name}')
    model = CoarseNet({'refocus': 24, 'difference': 7, 'difference_only': 4}[name])
    model.load_state_dict(checkpoint['weights'])
    return model.to(device=device, memory_format=torch.channels_last).eval()


def features(gray):
    raw = gray.astype(np.float32)
    lowpass = cv2.GaussianBlur(raw, (0, 0), 17)
    scale = np.maximum(lowpass, 24)
    fine = cv2.GaussianBlur(raw, (0, 0), 3)
    return np.stack(((raw - 128) / 64, 4 * (lowpass - raw) / scale, 4 * (fine - raw) / scale))


def optic_layer(gray, group):
    return np.full((1, *gray.shape), 1 if group == 'CF3' else -1, dtype=np.float32)


@lru_cache(maxsize=4)
def transfer(height, width, group, device, *, pitch_um=None):
    z = torch.arange(1.25, DEPTH_MM, 2.5, device=device)
    phase = phase_per_mm(height, width, group, device, pitch_um=pitch_um)
    return torch.cos(z[:, None, None] * phase)


def spatial_features(gray, group, device, check_stop, *, pitch_um=None, as_tensor=False):
    base = features(gray)
    padded = F.pad(torch.from_numpy(base[1]).to(device), (RIM, RIM, RIM, RIM))
    spectrum = torch.fft.rfft2(padded)
    outputs = []
    for kernels in transfer(*padded.shape, group, device, pitch_um=pitch_um).split(4):
        check_stop()
        field = torch.fft.irfft2(spectrum * kernels, s=padded.shape)[:, RIM:-RIM, RIM:-RIM]
        winner, index = field.max(dim=0)
        outputs.extend((winner, index.float() / 3 - .5))
    optical = torch.stack(outputs)
    if as_tensor:
        local = torch.from_numpy(np.concatenate((base, optic_layer(gray, group)))).to(device)
        return torch.cat((local, optical)).to(torch.float16)
    return np.concatenate((base, optic_layer(gray, group), optical.cpu().numpy())).astype(np.float16)


def signed_difference(current, previous):
    current_f = current.astype(np.float32)
    scale = np.maximum(cv2.GaussianBlur(current_f, (0, 0), 17), 24)
    return 4 * (previous.astype(np.float32) - current_f) / scale


def difference_features(current, previous, group, *, only=False):
    delta = signed_difference(current, previous)
    temporal = np.stack((delta, delta - cv2.GaussianBlur(delta, (0, 0), 17),
                         delta - cv2.GaussianBlur(delta, (0, 0), 3)))
    optics = optic_layer(current, group)
    output = (temporal, optics) if only else (features(current), optics, temporal)
    return np.concatenate(output).astype(np.float16)


@torch.inference_mode()
def predict(model, arrays, device, tta=False):
    _, height, width = arrays.shape
    pad = ((0, 0), (0, (-height) % 4), (0, (-width) % 4))
    if height % 4 or width % 4:
        arrays = np.pad(arrays, pad, mode='edge')
    image = torch.from_numpy(arrays).to(device)[None].contiguous(memory_format=torch.channels_last)
    with torch.autocast('cuda', dtype=torch.float16):
        output = model(image)[0].float()
        if tta:
            views = [output]
            for axis in (-1, -2):
                view = model(image.flip((axis,)))[0].float().flip((axis,))
                view[1 if axis == -1 else 2].neg_().sub_(.25)
                views.append(view)
            output = torch.stack(views).mean(dim=0)
    score, branch = output[0].sigmoid().max(dim=0)
    peaks = score == F.max_pool2d(score[None, None], 3, stride=1, padding=1)[0, 0]
    values, flat = score.masked_fill(~peaks, -1).flatten().topk(min(600, score.numel()))
    y, x = flat // score.shape[-1], flat % score.shape[-1]
    dx, dy, z = output[1:, branch[y, x], y, x]
    points = torch.stack(((x + dx.clamp(-.5, .5) + .5)*4, (y + dy.clamp(-.5, .5) + .5)*4,
                          (10*z).clamp(0, DEPTH_MM), values), dim=1).cpu().numpy()
    return points[(points[:, 0] < width) & (points[:, 1] < height) & (points[:, 3] >= 0)]


def registered_previous(current, previous):
    """Return an aligned frame and a coarse indication that temporal evidence is usable."""
    if previous is None:
        return None, 'no_adjacent_frame'
    if previous.shape != current.shape:
        return None, 'different_shape'
    if np.array_equal(current, previous):
        return None, 'unchanged_frame'
    width, height = current.shape[1], current.shape[0]
    small = (max(16, width // 2), max(16, height // 2))
    a, b = [cv2.resize(frame, small, interpolation=cv2.INTER_AREA).astype(np.float32) for frame in (previous, current)]
    window = cv2.createHanningWindow(small, cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(a, b, window)
    shift = np.array((dx * width / small[0], dy * height / small[1]))
    if not np.isfinite(shift).all() or response < .12 or np.linalg.norm(shift) > 6:
        return None, 'registration_unreliable'
    if np.linalg.norm(shift) >= .75:
        transform = np.float32(((1, 0, shift[0]), (0, 1, shift[1])))
        previous = cv2.warpAffine(previous, transform, (width, height), borderMode=cv2.BORDER_REFLECT_101)
    recent = current[::4, ::4].astype(np.float32) - previous[::4, ::4]
    offset = float(np.median(recent))
    if abs(offset) > 12:
        return None, 'illumination_change'
    if abs(offset) >= 2:
        previous = np.rint(previous.astype(np.float32) + offset).clip(0, 255).astype(np.uint8)
    if float(np.mean(np.abs(recent - offset) >= 3)) < .002:
        return None, 'weak_temporal_change'
    return previous, 'registered'


def add_candidates(spatial, temporal, cap, previous_centers=None):
    reserve = max(1, round(cap * 16 / 250))
    trusted = spatial[:cap-reserve]
    temporal = temporal[temporal[:, 3] >= .25]
    if len(trusted):
        temporal = temporal[cKDTree(trusted[:, :2]).query(temporal[:, :2])[0] > 5]
    if previous_centers is not None and len(previous_centers) and len(temporal):
        old_hits = cKDTree(previous_centers[:, :2]).query(temporal[:, :2])[0] <= 4
        support = cKDTree(spatial[:, :2]).query(temporal[:, :2])[0] <= 5
        temporal = temporal[~old_hits | support]
    temporal = temporal[:reserve]
    tail = spatial[len(trusted):]
    if len(temporal):
        tail = tail[cKDTree(temporal[:, :2]).query(tail[:, :2])[0] > 5]
    combined = np.concatenate((trusted, temporal, tail))[:cap]
    source = np.full(len(combined), 'current_frame', dtype='U20')
    source[len(trusted):len(trusted)+len(temporal)] = 'temporal_supplement'
    return combined, source


def candidate_boxes(points, spans):
    centers = points[:, :2] + .5
    half = np.asarray(spans).reshape(-1, 1) / 2
    return np.column_stack((centers-half, centers+half, points[:, 3])).astype(np.float32)


class MicroburstTracks:
    """Associate ordinary continuations and flag one-to-many event candidates."""

    def __init__(self):
        self.previous = []
        self.next_track = 1
        self.next_event = 1

    @staticmethod
    def coordinates(row):
        return np.array((row['detection_x_px'], row['detection_row_px_from_top'], row['reconstruction_z_mm']))

    def update(self, records, aligned_previous, gray, consecutive):
        previous = self.previous if consecutive else []
        retained = set()
        pairs = []
        for a, old in enumerate(previous):
            delta = np.array([self.coordinates(r) - self.coordinates(old) for r in records])
            if not len(delta):
                continue
            xy = np.linalg.norm(delta[:, :2], axis=1)
            pairs.extend((xy[b] + abs(delta[b, 2]), a, int(b)) for b in
                         np.flatnonzero((xy <= 14) & (np.abs(delta[:, 2]) <= 8)))
        assigned = set()
        for _, a, b in sorted(pairs):
            if a in retained or b in assigned:
                continue
            records[b]['track_id'] = previous[a]['track_id']
            retained.add(a)
            assigned.add(b)
        for record in records:
            if 'track_id' not in record:
                record['track_id'] = self.next_track
                self.next_track += 1
        self.previous = records
        if aligned_previous is None or not previous:
            return []
        delta = np.abs(gray.astype(np.float32) - aligned_previous)

        def changed(row):
            x, y = np.rint(self.coordinates(row)[:2]).astype(int)
            patch = delta[max(0, y-6):y+7, max(0, x-6):x+7]
            return patch.size and np.quantile(patch, .85) >= 4

        events = []
        for a, parent in sorted(enumerate(previous), key=lambda item: -item[1]['confidence']):
            size = parent.get('apparent_equivalent_diameter_um', 0)
            if a in retained or size < 95 or parent['confidence'] < .2 or not changed(parent):
                continue
            origin = self.coordinates(parent)
            children = []
            for b, child in enumerate(records):
                d = child.get('apparent_equivalent_diameter_um', 0)
                # Apparent diameters carry segmentation error. Allow overlap with the mother estimate.
                if b in assigned or not 32 <= d <= min(size * 1.10, 170) or child['confidence'] < .13:
                    continue
                offset = self.coordinates(child) - origin
                distance = np.linalg.norm(offset[:2])
                current_evidence = child['confidence'] >= .60 or changed(child)
                if .09 * gray.shape[1] <= distance <= .32 * gray.shape[1] and abs(offset[2]) <= 12 and current_evidence:
                    children.append((child['confidence'], b))
            candidates = [b for _, b in sorted(children, reverse=True)[:7]]
            if len(candidates) < 3:
                continue
            event = self.next_event
            self.next_event += 1
            for b in candidates:
                records[b]['parent_track_id'] = parent['track_id']
                records[b]['microburst_event_id'] = event
                assigned.add(b)
            events.append(dict(event_id=event, parent_track_id=parent['track_id'],
                               child_track_ids=[records[b]['track_id'] for b in candidates],
                               parent_x_px=float(origin[0]), parent_row_px_from_top=float(origin[1]),
                               parent_abs_z_mm=float(origin[2])))
        return events
