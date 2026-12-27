"""Streaming Hybrid candidate detector using the frozen second-generation 3D volume."""
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

from gated_a2 import REFERENCE_COUNT, image_size, recording_frame, reference_windows
from pod_attention_inference import read_gray
from .background import fit_clean_residual_gpu
from .features import (
    build_t3_neighbor_context_gpu,
    propagation_residual_20slab_s2_v2,
    spatial_features_v2_gpu,
)
from .model import Overlap3Dv2Net, decode_overlap3d_v2, optics_vector, to_fast_device

RELEASE_VERSION = "unified_overlap3d_v2_ablation_20261210"


def residual_evidence(image, references, group, pitch, device):
    if len(references) != REFERENCE_COUNT:
        return (None, None, None), "raw_insufficient_references"
    try:
        if not all(image_size(path) == image.shape[::-1] for path in references):
            return (None, None, None), "raw_reference_shape"
        residual, background, status = fit_clean_residual_gpu(image, references, device, "svd6")
    except (OSError, torch.linalg.LinAlgError):
        return (None, None, None), "raw_reference_or_fit_error"
    if residual is None:
        return (None, None, None), "raw_unreliable_fit"
    volume, projected = propagation_residual_20slab_s2_v2(image, background, residual[2], group, pitch, device)
    return (residual, volume, projected), status


def _batch(tensor, last=False):
    if tensor is None:
        return None
    return tensor[None].contiguous(memory_format=torch.channels_last) if last else tensor[None]


@torch.inference_mode()
def predict_frame(net, image, evidence, neighbors, group, pitch, magnification, device, dtype):
    raw, raw_volume = spatial_features_v2_gpu(image, group, pitch, device)
    residual, volume, projected = evidence
    motion = envelope = None
    if net.use_t3 and volume is not None:
        (prev, prev_volume), (next_, next_volume) = neighbors
        motion, envelope = build_t3_neighbor_context_gpu(image, prev, next_, prev_volume, next_volume, device)
    with torch.autocast("cuda", dtype=dtype):
        output = net(_batch(raw, True), _batch(raw_volume), _batch(residual, True), _batch(volume),
                     _batch(projected, True), optics_vector(pitch, magnification, 532, device)[None],
                     _batch(motion, True), _batch(envelope))
    points = decode_overlap3d_v2(output, _batch(raw_volume), _batch(volume))
    xyzs = np.isfinite(points).all(axis=1)
    inside = ((points[:, :2] >= 0) & (points[:, :2] < image.shape[::-1])).all(axis=1)
    keep = points[xyzs & inside]
    # Hybrid's candidate convention is x, y, coarse depth, score.
    return keep[:, [0, 1, 3, 2]], motion is not None and envelope is not None


class Overlap3DDetector:
    def __init__(self, path, arm, device, group, magnification, images, context):
        if group not in ("CF2", "CF3"):
            raise ValueError("3D20 粗定位权重支持 CF2 与 CF3。")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state.get("version") != RELEASE_VERSION or state.get("arm") != arm or not state.get("ema"):
            raise ValueError("3D20 权重的模型、发布版本或 EMA 状态不匹配。")
        self.net = to_fast_device(Overlap3Dv2Net(arm, state["seed"]), device).eval()
        self.net.load_state_dict(state["weights"], strict=True)
        self.dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
        self.group, self.mag, self.pitch, self.device = group, magnification, 20 / magnification, device
        paths = list(dict.fromkeys(p.resolve() for p in (*images, *context)))
        self.references = reference_windows(paths, ())
        self.frame_number = {}
        for p in paths:
            key, index = recording_frame(p)
            if key is not None:
                self.frame_number.setdefault((key, index), p)
        self._rolling = OrderedDict()

    def _components(self, path, image, check_stop):
        if path in self._rolling:
            self._rolling.move_to_end(path)
            return self._rolling[path]
        check_stop()
        evidence, mode = residual_evidence(image, self.references[path], self.group, self.pitch, self.device)
        item = (image, evidence, mode)
        if self.net.use_t3:
            self._rolling[path] = item
            if len(self._rolling) > 4:
                self._rolling.popitem(last=False)
        return item

    @torch.inference_mode()
    def predict(self, path, image, check_stop):
        path = Path(path).resolve()
        if min(image.shape) < 32 or any(n % 2 for n in image.shape):
            raise ValueError("3D20 需要宽、高为偶数且均至少 32 px 的原始图像。")
        key, index = recording_frame(path)

        def neighbor(offset):
            selected = self.frame_number.get((key, index + offset)) if key is not None else None
            if selected is None:
                return None, None, None
            if selected in self._rolling:
                gray, (_, volume, _), _ = self._rolling[selected]
            else:
                try:
                    gray = read_gray(selected)
                except OSError:
                    return None, None, None
                if gray.shape != image.shape:
                    return None, None, None
                _, (_, volume, _), _ = self._components(selected, gray, check_stop)
            return (gray, volume, selected) if gray.shape == image.shape else (None, None, None)

        allow_tf32 = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            with torch.cuda.device(self.device):
                _, evidence, mode = self._components(path, image, check_stop)
                prev, next_ = (neighbor(-1), neighbor(1)) if self.net.use_t3 and evidence[0] is not None else (
                    (None, None, None), (None, None, None))
                check_stop()
                points, t3_enabled = predict_frame(self.net, image, evidence, (prev[:2], next_[:2]), self.group,
                                                    self.pitch, self.mag, self.device, self.dtype)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        if mode == "svd6" and self.net.use_t3:
            mode = "t3_svd6" if t3_enabled else "t1_svd6"
        return points, dict(mode=mode, references=list(self.references[path]),
                            neighbors=[str(item[2]) for item in (prev, next_) if item[2] is not None] if t3_enabled else [])
