"""Streaming Hybrid candidate detector for MultiMagPhysDeformNet (CF2/CF3/CF4/CF5 & arbitrary magnification)."""
from __future__ import annotations

from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np
import torch

from gated_a2 import image_size, recording_frame
from pod_attention_inference import read_gray
from .background import BGConfig, estimate_background, frame_focal_core
from .features import propagation_residual_multimag_gpu, spatial_features_multimag_gpu
from .model import MultiMagPhysDeformNet, decode_phys_deform_v2, optics_phys_vector, to_fast_device

RELEASE_VERSION = "multimag_phys_deform_v3_20261218"


def _select_seq12_references(target_path: Path, recordings: dict) -> list[Path]:
    """Select up to 10 nearest non-adjacent reference frames (excluding t-1, t, t+1) in the same recording."""
    resolved = target_path.resolve()
    key, idx = recording_frame(resolved)
    if key is None or key not in recordings:
        return []
    entries = recordings[key]
    try:
        tgt_size = image_size(resolved)
    except OSError:
        return []
    candidates = []
    for r_idx, r_path in entries.items():
        if abs(r_idx - idx) <= 1:
            continue
        try:
            if image_size(r_path) != tgt_size:
                continue
        except OSError:
            continue
        candidates.append((abs(r_idx - idx), r_idx, r_path))
    candidates.sort()
    chosen = [p for _, _, p in candidates[:10]]
    chosen.sort(key=lambda p: recording_frame(p)[1])
    return chosen


class PhysDeformDetector:
    def __init__(self, path, device, group, magnification, images, context):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state.get("version") != RELEASE_VERSION or state.get("arm") != "multimag_static_pod" or not state.get("ema"):
            raise ValueError("phys_deform_v2 权重的模型、发布版本或 EMA 状态不匹配。")
        self.net = to_fast_device(MultiMagPhysDeformNet(state["seed"]), device).eval()
        self.net.load_state_dict(state["weights"], strict=True)
        self.dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
        self.group = group
        self.mag = float(magnification)
        self.pitch = 20.0 / self.mag
        self.device = device
        self.bg_cfg = BGConfig()

        paths = list(dict.fromkeys(Path(p).resolve() for p in (*images, *context)))
        self._recordings = defaultdict(dict)
        for p in paths:
            k, idx = recording_frame(p)
            if k is not None:
                self._recordings[k].setdefault(idx, p)
        self._core_cache: OrderedDict[tuple[Path, float], torch.Tensor] = OrderedDict()

    def _cached_core(self, frame_path: Path, gray: np.ndarray | None = None) -> torch.Tensor:
        ckey = (frame_path, round(self.pitch, 5))
        if ckey in self._core_cache:
            self._core_cache.move_to_end(ckey)
            return self._core_cache[ckey].to(self.device)
        if gray is None:
            gray = read_gray(frame_path)
        core = frame_focal_core(gray, self.pitch, self.group, self.device, self.bg_cfg.protect)
        self._core_cache[ckey] = core.cpu()
        while len(self._core_cache) > 36:
            self._core_cache.popitem(last=False)
        return core

    @torch.inference_mode()
    def predict(self, path, image: np.ndarray, check_stop) -> tuple[np.ndarray, dict]:
        path = Path(path).resolve()
        if min(image.shape) < 32 or any(n % 2 for n in image.shape):
            raise ValueError("phys_deform_v2 需要宽、高为偶数且均至少 32 px 的原始图像。")

        check_stop()
        allow_tf32 = torch.backends.cuda.matmul.allow_tf32
        mode = "phys_deform_raw"
        refs = _select_seq12_references(path, self._recordings)

        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            with torch.cuda.device(self.device):
                raw_base, raw_vol_s2 = spatial_features_multimag_gpu(image, self.pitch, self.device, group=self.group)
                rb_t = raw_base.unsqueeze(0)
                rv_t = raw_vol_s2.unsqueeze(0)
                opt_t = optics_phys_vector(self.pitch, self.mag, 532.0, device=self.device).unsqueeze(0)

                sr4_t = spv_t = sp2_t = None
                pr4_t = ppv_t = pp2_t = None
                ppv_for_decode = None
                if len(refs) >= 4:
                    ref_arrays, ref_cores = [], []
                    for rp in refs:
                        check_stop()
                        arr = read_gray(rp)
                        if arr.shape != image.shape:
                            ref_arrays = []
                            break
                        ref_arrays.append(arr)
                        ref_cores.append(self._cached_core(rp, arr))
                    if len(ref_arrays) >= 4:
                        t_core = self._cached_core(path, image)
                        bg = estimate_background(
                            image, ref_arrays, self.pitch, self.group,
                            ref_cores=ref_cores, target_core=t_core, cfg=self.bg_cfg, device=self.device,
                        )
                        check_stop()
                        st = bg["static"]
                        spv, sp2 = propagation_residual_multimag_gpu(
                            image, st["res4"], st["bg"], st["reliability"], self.group, self.pitch, self.device
                        )
                        pd = bg["pod"]
                        ppv, pp2 = propagation_residual_multimag_gpu(
                            image, pd["res4"], pd["bg"], pd["reliability"], self.group, self.pitch, self.device
                        )
                        sr4_t, spv_t, sp2_t = st["res4"].unsqueeze(0), spv.unsqueeze(0), sp2.unsqueeze(0)
                        pr4_t, ppv_t, pp2_t = pd["res4"].unsqueeze(0), ppv.unsqueeze(0), pp2.unsqueeze(0)
                        ppv_for_decode = ppv_t
                        if st["status"] != "raw_fallback_low_probes" or pd["status"] != "raw_fallback_low_probes":
                            mode = "phys_deform_static_pod"

                with torch.amp.autocast("cuda", dtype=self.dtype):
                    out = self.net(
                        rb_t, rv_t,
                        static_res_4ch=sr4_t, static_prop_vol_s2=spv_t, static_prop_2d_s2=sp2_t,
                        pod_res_4ch=pr4_t, pod_prop_vol_s2=ppv_t, pod_prop_2d_s2=pp2_t,
                        optics=opt_t, return_aux=False,
                    )
                points = decode_phys_deform_v2(
                    out, raw_vol_s2=rv_t, prop_vol_s2=ppv_for_decode, pitch_um=self.pitch, limit=600, halo_dedup=True
                )
        finally:
            torch.backends.cuda.matmul.allow_tf32 = allow_tf32

        xyzs = np.isfinite(points).all(axis=1)
        inside = ((points[:, :2] >= 0) & (points[:, :2] < image.shape[::-1])).all(axis=1)
        keep = points[xyzs & inside]
        return keep[:, [0, 1, 3, 2]], {"mode": mode, "references": [str(p) for p in refs]}
