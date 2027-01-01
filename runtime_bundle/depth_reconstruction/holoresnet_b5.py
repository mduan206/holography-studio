"""Production adapter for the adopted HoloResNet B5 Step 600 EMA."""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from pathlib import Path
import sys
import threading

import numpy as np
import torch

from gated_a2 import image_size, recording_frame
from hybrid_release import B5_CANDIDATE_BUDGET, B5_DECODE_LIMIT
from pod_attention_inference import read_gray
from phys_deform_v2.model import decode_phys_deform_v2

# Use the same backbone and feature implementations as the accepted K=350 evaluation.
RESEARCH = Path(__file__).resolve().parent.parent / "combustion foc" / "hybrid_ablation"
for folder in (
    RESEARCH,
    RESEARCH / "multimag_v3_plus8x",
    RESEARCH / "multimag_v4_phys",
    RESEARCH / "multimag_v5_phys",
    RESEARCH / "multimag_v7_ortho",
    RESEARCH / "multimag_v7_planb",
):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from bg_degrade_methods import _res4_exact, estimate_bg_method
from multimag_v3_features import (
    _pack_arm_2d, _unpack_arm_2d, propagation_residual_v3_gpu, spatial_features_v3_gpu,
)
from multimag_v3_model import MultiMagPhysDeformV3Net, optics_phys_vector, to_fast_device
from seq12_background import reference_offsets
from v4_features import propagation_residual_v4_gpu, spatial_features_v4_gpu
from v4_model import MultiMagPhysV4Net, to_fast_device as to_fast_v4
from v4_slot_attn import MultiMagPhysV4SlotAttnNet, build_bg_phys_4ch_s2
from v5_features import propagation_residual_v5_gpu, spatial_features_v5_gpu
from v5_model import MultiMagPhysV5Net, decode_phys_v5, stitch_two_band_detections
from decode_v5_dedup import decode_phys_v5_dedup
from schlieren_sheath_gate import calibrate_schlieren_scores, compute_schlieren_sheath_gate
from ortho_bg_methods import build_ortho_phys_s2, estimate_clean_logpod4
from v5_ortho_model import MultiMagPhysV5OrthoNet
from diff_asm_v5 import _res4_diff, propagation_residual_v5_diff_gpu
from phys_subspace_mixer import PhysSubspaceMixer2D, synthesize_bg_fullres
from subspace_bank import build_subspace_diag_s2, estimate_subspace_bank

B5_WINDOW = 12
B5_REFERENCE_COUNT = 9

import os

_CUDA_WATERMARK_CACHE: dict[tuple[int, str], int] = {}


def _cuda_empty_cache_watermark_bytes(device: torch.device) -> int:
    """Adaptive PyTorch cache watermark scaled to physical GPU VRAM (supports 6 GB - 80+ GB GPUs)."""
    override = os.environ.get("HOLORESNET_GPU_VRAM_GIB", "").strip()
    dev_idx = int(device.index) if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, override)
    cached = _CUDA_WATERMARK_CACHE.get(key)
    if cached is not None:
        return cached
    total_bytes = int(torch.cuda.get_device_properties(dev_idx).total_memory)
    if override:
        try:
            ov = float(override)
            if ov > 0:
                total_bytes = int(round(ov * (1024 ** 3)))
        except ValueError:
            pass
    total_gib = total_bytes / float(1024 ** 3)
    if total_gib >= 20.0:
        wm = 12 * 1024 * 1024 * 1024  # 12 GiB (zero overhead on 24 GB+ GPUs)
    elif total_gib >= 14.0:
        wm = int(total_bytes * 0.40)  # ~6.4 GiB on 16 GB GPUs
    elif total_gib >= 10.0:
        wm = int(total_bytes * 0.25)  # ~3.0 GiB on 12 GB GPUs
    else:
        wm = 0  # <= 8 GB GPUs: immediately release PyTorch cache so CuPy never OOMs
    _CUDA_WATERMARK_CACHE[key] = wm
    return wm


def _maybe_empty_cuda_cache(device: torch.device) -> None:
    """Avoid WDDM allocator thrashing on high-VRAM GPUs while protecting 8-12 GB GPUs from CuPy OOM."""
    if torch.cuda.is_available():
        try:
            wm = _cuda_empty_cache_watermark_bytes(device)
            if wm <= 0 or torch.cuda.memory_reserved(device) > wm:
                torch.cuda.empty_cache()
        except Exception:
            pass


class SharedFrameFeatureCache:
    """Bit-identical CPU-RAM LRU cache of cross-model shared frame features for multi-model batch suites.

    Shares `spatial_features_v5_gpu` across all 6 v5-family models, `estimate_subspace_bank`
    across all 3 Plan B models, and `estimate_clean_logpod4` across `clean_pod4` + `ortho_dual_pga`.
    """

    def __init__(self, max_items: int = 24) -> None:
        self._max = max(1, int(max_items))
        self._lock = threading.Lock()
        self._raw_v5: OrderedDict[tuple, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = OrderedDict()
        self._subspace_bank: OrderedDict[tuple, tuple[dict[str, torch.Tensor], dict]] = OrderedDict()
        self._clean_pod4: OrderedDict[tuple, tuple[tuple[torch.Tensor, ...], dict]] = OrderedDict()

    def clear(self) -> None:
        with self._lock:
            self._raw_v5.clear()
            self._subspace_bank.clear()
            self._clean_pod4.clear()

    def _put(self, store: OrderedDict, key: tuple, val) -> None:
        with self._lock:
            store[key] = val
            store.move_to_end(key)
            while len(store) > self._max:
                store.popitem(last=False)

    def _get(self, store: OrderedDict, key: tuple):
        with self._lock:
            val = store.get(key)
            if val is not None:
                store.move_to_end(key)
            return val

    def get_raw_v5(
        self,
        cache_key: str | None,
        padded: np.ndarray,
        pitch: float,
        device: torch.device,
        group: str,
        z_lo: float,
        z_hi: float,
    ):
        if not cache_key:
            return spatial_features_v5_gpu(padded, pitch, device, group=group, z_min_mm=z_lo, z_max_mm=z_hi)
        key = (cache_key, padded.shape, round(float(pitch), 6), str(group), round(float(z_lo), 4), round(float(z_hi), 4))
        hit = self._get(self._raw_v5, key)
        if hit is not None:
            return tuple(t.to(device=device, non_blocking=True) for t in hit)
        rb, rv, rp, rc = spatial_features_v5_gpu(padded, pitch, device, group=group, z_min_mm=z_lo, z_max_mm=z_hi)
        self._put(self._raw_v5, key, (rb.detach().cpu(), rv.detach().cpu(), rp.detach().cpu(), rc.detach().cpu()))
        return rb, rv, rp, rc

    def get_subspace_bank(
        self,
        cache_key: str | None,
        refs_key: tuple[str, ...],
        padded: np.ndarray,
        padded_refs: list[np.ndarray],
        device: torch.device,
        mixer_mode: str,
    ):
        if cache_key and refs_key:
            key = (cache_key, refs_key, padded.shape)
            hit = self._get(self._subspace_bank, key)
            if hit is not None:
                cpu_dict, base_status = hit
                gpu_dict = {k: v.to(device=device, non_blocking=True) for k, v in cpu_dict.items()}
                return gpu_dict, {**base_status, "mixer_mode": mixer_mode}
        bk = estimate_subspace_bank(
            padded, padded_refs, device,
            rank_coarse=4, rank_mid=2, k_coarse=31, k_mid=21, eps=PLANB_SUBSPACE_EPS,
        )
        base_status = {
            "coarse_ok": bool(bk["coarse_ok"]),
            "mid_ok": bool(bk["mid_ok"]),
            "sup0_frac": round(float(bk["sup0_frac"]), 4),
        }
        bg_bundle = _quantize_subspace_bank_outputs(bk, device)
        if cache_key and refs_key:
            cpu_dict = {k: v.detach().cpu() for k, v in bg_bundle.items()}
            self._put(self._subspace_bank, (cache_key, refs_key, padded.shape), (cpu_dict, base_status))
        return bg_bundle, {**base_status, "mixer_mode": mixer_mode}

    def get_clean_logpod4(
        self,
        cache_key: str | None,
        refs_key: tuple[str, ...],
        padded: np.ndarray,
        padded_refs: list[np.ndarray],
        device: torch.device,
    ):
        if cache_key and refs_key:
            key = (cache_key, refs_key, padded.shape)
            hit = self._get(self._clean_pod4, key)
            if hit is not None:
                cpu_tup, bg_status = hit
                gpu_tup = tuple(t.to(device=device, non_blocking=True) for t in cpu_tup)
                return gpu_tup, dict(bg_status)
        res = estimate_clean_logpod4(padded, padded_refs, device, rank=4, k_lp=31)
        bg_status = {key: res[key]["status"] for key in ("static", "pod")}
        bg_bundle = _quantize_clean_logpod4_outputs(res, device)
        if cache_key and refs_key:
            cpu_tup = tuple(t.detach().cpu() for t in bg_bundle)
            self._put(self._clean_pod4, (cache_key, refs_key, padded.shape), (cpu_tup, bg_status))
        return bg_bundle, bg_status


SHARED_FRAME_FEATURE_CACHE = SharedFrameFeatureCache(max_items=24)


class B5ReferenceSelector:
    """Build the frozen 12-frame reference geometry from a selected stage."""

    def __init__(self, images, context):
        self.recordings = defaultdict(dict)
        for path in dict.fromkeys(Path(p).resolve() for p in (*images, *context)):
            key, frame = recording_frame(path)
            if key is not None:
                self.recordings[key].setdefault(frame, path)

    def select(self, target, shape):
        target = Path(target).resolve()
        key, frame = recording_frame(target)
        if key is None:
            return ()
        source = self.recordings.get(key, {})
        offsets = range(B5_WINDOW)
        # Prefer the same 3–8 target offsets used for benchmarks. At a stage edge
        # use the nearest complete window. Every reference excludes t and t±1.
        anchor_order = sorted(offsets, key=lambda off: (not 3 <= off <= 8, abs(off - 6), off))
        for off in anchor_order:
            start = frame - off
            if any(start + j not in source for j in offsets):
                continue
            refs, _ = reference_offsets(offsets, off)
            nearest = sorted(refs, key=lambda j: (abs(j-off), j))[:B5_REFERENCE_COUNT]
            paths = tuple(source[start+j] for j in sorted(nearest))
            try:
                if all(image_size(path) == shape[::-1] for path in paths):
                    return paths
            except OSError:
                continue
        return ()


class HoloResNetB5Detector:
    def __init__(self, weights, device, group, magnification, images, context):
        state = torch.load(weights, map_location="cpu", weights_only=True)
        if state.get("method") != "B5" or state.get("step") != 600 or "ema" not in state:
            raise ValueError("HoloResNet 需要 B5 Step 600 EMA 权重。")
        self.net = to_fast_device(MultiMagPhysDeformV3Net(state["seed"]), device).eval()
        self.net.load_state_dict(state["ema"], strict=True)
        self.device = device
        self.dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
        self.group = group
        self.mag = float(magnification)
        self.pitch = 20.0 / self.mag
        self.references = B5ReferenceSelector(images, context)

    def _arm_features(self, image, arm):
        # Reproduce cache quantization in the evaluation without persisting frames.
        r4, bg, rel = _unpack_arm_2d(_pack_arm_2d(arm), self.device)
        volume, planar = propagation_residual_v3_gpu(image, bg, rel, self.group, self.pitch, self.device)
        return r4.unsqueeze(0), volume.unsqueeze(0), planar.unsqueeze(0)

    @torch.inference_mode()
    def predict(self, path, image, check_stop, *, candidate_limit=B5_CANDIDATE_BUDGET):
        height, width = image.shape
        if min(height, width) < 32:
            raise ValueError("HoloResNet B5 原图宽、高均须至少 32 px。")
        # Keep the pixel pitch for arbitrary input dimensions. Regular 1024×1280
        # camera frames are passed through without any padding.
        pad = ((0, -height % 32), (0, -width % 32))
        padded = np.pad(image, pad, mode="edge") if any(end for _, end in pad) else image
        refs = self.references.select(path, image.shape)
        refs_arrays = []
        mode = "b5_raw_insufficient_references"
        if refs:
            try:
                for ref in refs:
                    check_stop()
                    arr = read_gray(ref)
                    if arr.shape != image.shape:
                        raise ValueError("Reference frame dimensions have changed")
                    refs_arrays.append(np.pad(arr, pad, mode="edge") if padded is not image else arr)
            except (OSError, ValueError):
                refs_arrays.clear()
                mode = "b5_raw_unreadable_reference"

        check_stop()
        previous_tf32 = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            with torch.cuda.device(self.device):
                raw_base, raw_vol = spatial_features_v3_gpu(padded, self.pitch, self.device, group=self.group)
                rb, rv = raw_base.unsqueeze(0), raw_vol.unsqueeze(0)
                opt = optics_phys_vector(self.pitch, self.mag, 532., device=self.device)
                sr4 = spv = sp2 = pr4 = ppv = pp2 = None
                bg_status = {}
                if refs_arrays:
                    bg = estimate_bg_method("B5", padded, refs_arrays, self.pitch, self.group, self.device)
                    bg_status = {key: bg[key]["status"] for key in ("static", "pod")}
                    sr4, spv, sp2 = self._arm_features(padded, bg["static"])
                    pr4, ppv, pp2 = self._arm_features(padded, bg["pod"])
                    mode = ("b5_protected_pod4_dngate" if bg_status["pod"] == "repaired_pod4_dngate"
                            else "b5_static_fallback" if bg_status["static"] == "static"
                            else "b5_raw_low_probes")
                check_stop()
                with torch.amp.autocast("cuda", dtype=self.dtype):
                    heads = self.net(
                        rb, rv, static_res_4ch=sr4, static_prop_vol_s2=spv, static_prop_2d_s2=sp2,
                        pod_res_4ch=pr4, pod_prop_vol_s2=ppv, pod_prop_2d_s2=pp2, optics=opt, return_aux=False,
                    )
                candidates = decode_phys_deform_v2(heads, raw_vol_s2=rv, prop_vol_s2=ppv,
                                                   pitch_um=self.pitch, limit=B5_DECODE_LIMIT, halo_dedup=True)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous_tf32
            _maybe_empty_cuda_cache(self.device)

        valid = (np.isfinite(candidates[:, :4]).all(axis=1) & (candidates[:, 2] > -1e8) &
                 ((candidates[:, :2] >= 0) & (candidates[:, :2] < [width, height])).all(axis=1))
        top = candidates[valid][:candidate_limit]
        return top[:, [0, 1, 3, 2]], dict(mode=mode, references=list(map(str, refs)) if refs_arrays else [],
                                          background_status=bg_status)


class HoloResNetV4Detector:
    """Production adapter for HoloResNet v4 (`decode_v3`): Dual-B5 or Raw-Only."""

    def __init__(self, weights, device, group, magnification, images, context, *, use_bg=True):
        self.use_bg = bool(use_bg)
        self.arm_name = "v4_dual_b5" if self.use_bg else "v4_raw_only"
        self.last_focus_attn_map = None
        self.last_review_context = None
        state = torch.load(weights, map_location="cpu", weights_only=True)
        if state.get("arm") != self.arm_name or state.get("step") != 400 or "ema" not in state:
            raise ValueError(f"HoloResNet v4 需要 {self.arm_name} Step 400 EMA 权重。")
        self.net = to_fast_v4(MultiMagPhysV4Net(state["seed"]), device).eval()
        self.net.load_state_dict(state["ema"], strict=True)
        self.device = device
        self.dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
        self.group = group
        self.mag = float(magnification)
        self.pitch = 20.0 / self.mag
        self.references = B5ReferenceSelector(images, context) if self.use_bg else None

    def _arm_features(self, image, arm):
        # Reproduce cache quantization in the evaluation without persisting frames.
        r4, bg, rel = _unpack_arm_2d(_pack_arm_2d(arm), self.device)
        volume, planar, poly = propagation_residual_v4_gpu(image, bg, rel, self.group, self.pitch, self.device)
        return r4.unsqueeze(0), volume.unsqueeze(0), planar.unsqueeze(0), poly.unsqueeze(0)

    @torch.inference_mode()
    def predict(self, path, image, check_stop, *, candidate_limit=B5_CANDIDATE_BUDGET):
        height, width = image.shape
        if min(height, width) < 32:
            raise ValueError("HoloResNet v4 原图宽、高均须至少 32 px。")
        pad = ((0, -height % 32), (0, -width % 32))
        padded = np.pad(image, pad, mode="edge") if any(end for _, end in pad) else image
        refs = ()
        refs_arrays = []
        mode = "v4_raw_only_single_frame" if not self.use_bg else "v4_b5_raw_insufficient_references"
        if self.use_bg:
            refs = self.references.select(path, image.shape)
            if refs:
                try:
                    for ref in refs:
                        check_stop()
                        arr = read_gray(ref)
                        if arr.shape != image.shape:
                            raise ValueError("Reference frame dimensions have changed")
                        refs_arrays.append(np.pad(arr, pad, mode="edge") if padded is not image else arr)
                except (OSError, ValueError):
                    refs_arrays.clear()
                    mode = "v4_b5_raw_unreadable_reference"

        check_stop()
        previous_tf32 = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            with torch.cuda.device(self.device):
                raw_base, raw_vol, raw_poly = spatial_features_v4_gpu(padded, self.pitch, self.device, group=self.group)
                rb, rv, rp = raw_base.unsqueeze(0), raw_vol.unsqueeze(0), raw_poly.unsqueeze(0)
                opt = optics_phys_vector(self.pitch, self.mag, 532., device=self.device)
                sr4 = spv = sp2 = sppoly = pr4 = ppv = pp2 = pppoly = None
                bg_status = {}
                if self.use_bg and refs_arrays:
                    bg = estimate_bg_method("B5", padded, refs_arrays, self.pitch, self.group, self.device)
                    bg_status = {key: bg[key]["status"] for key in ("static", "pod")}
                    sr4, spv, sp2, sppoly = self._arm_features(padded, bg["static"])
                    pr4, ppv, pp2, pppoly = self._arm_features(padded, bg["pod"])
                    mode = ("v4_b5_protected_pod4_dngate" if bg_status["pod"] == "repaired_pod4_dngate"
                            else "v4_b5_static_fallback" if bg_status["static"] == "static"
                            else "v4_b5_raw_low_probes")
                check_stop()
                with torch.amp.autocast("cuda", dtype=self.dtype):
                    heads = self.net(
                        rb, rv, raw_poly_s2=rp,
                        static_res_4ch=sr4, static_prop_vol_s2=spv, static_prop_2d_s2=sp2, static_prop_poly_s2=sppoly,
                        pod_res_4ch=pr4, pod_prop_vol_s2=ppv, pod_prop_2d_s2=pp2, pod_prop_poly_s2=pppoly,
                        optics=opt, return_aux=False,
                    )
                fg_s2 = torch.maximum(
                    torch.sigmoid(heads["vote_20"][0, 0].float()).amax(dim=0),
                    torch.sigmoid(heads["3d_20"][0, 0].float()).amax(dim=0),
                )
                fg_full = torch.nn.functional.interpolate(
                    fg_s2[None, None], size=padded.shape, mode="bilinear", align_corners=False
                )[0, 0, :height, :width].clamp(0.0, 1.0)
                self.last_focus_attn_map = fg_full.detach().cpu().numpy().astype(np.float32, copy=False)
                self.last_review_context = {
                    "cls_logits_20": heads["3d_20"][0, 0].float().detach().cpu().numpy(),
                    "scale_20": heads["scale_20"][0, 0].float().detach().cpu().numpy(),
                    "vote_fg_20": torch.sigmoid(heads["vote_20"][0, 0].float()).detach().cpu().numpy(),
                    "alpha_pod_s2": None,
                    "bg_dn": None,
                }
                candidates = decode_phys_deform_v2(heads, raw_vol_s2=rv, prop_vol_s2=ppv,
                                                   pitch_um=self.pitch, limit=B5_DECODE_LIMIT, halo_dedup=True)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous_tf32
            _maybe_empty_cuda_cache(self.device)

        valid = (np.isfinite(candidates[:, :4]).all(axis=1) & (candidates[:, 2] > -1e8) &
                 ((candidates[:, :2] >= 0) & (candidates[:, :2] < [width, height])).all(axis=1))
        top = candidates[valid][:candidate_limit]
        return top[:, [0, 1, 3, 2]], dict(
            mode=mode, decoder="decode_v3", architecture=self.arm_name,
            references=list(map(str, refs)) if refs_arrays else [],
            background_status=bg_status,
        )


class HoloResNetV4DualB5Detector(HoloResNetV4Detector):
    def __init__(self, weights, device, group, magnification, images, context):
        super().__init__(weights, device, group, magnification, images, context, use_bg=True)


class HoloResNetV4RawDetector(HoloResNetV4Detector):
    def __init__(self, weights, device, group, magnification, images, context):
        super().__init__(weights, device, group, magnification, images, context, use_bg=False)


class HoloResNetV4DualPGADetector:
    """Production adapter for adopted HoloResNet v4 Dual-PGA (`step0400 EMA` + `decode_v3`)."""

    def __init__(self, weights, device, group, magnification, images, context):
        state = torch.load(weights, map_location="cpu", weights_only=True)
        if (state.get("arm") != "v4_dual_pga" or state.get("bg_method") != "B1"
                or state.get("step") != 400 or "ema" not in state):
            raise ValueError("HoloResNet v4 Dual-PGA 需要 v4_dual_pga (B1) Step 400 EMA 权重。")
        self.net = to_fast_v4(MultiMagPhysV4SlotAttnNet(state["seed"]), device).eval()
        self.net.load_state_dict(state["ema"], strict=True)
        self.device = device
        self.dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
        self.group = group
        self.mag = float(magnification)
        self.pitch = 20.0 / self.mag
        self.references = B5ReferenceSelector(images, context)
        self.last_focus_attn_map = None
        self.last_review_context = None

    def _arm_features(self, image, arm):
        # Reproduce cache quantization in the evaluation without persisting frames.
        r4, bg, rel = _unpack_arm_2d(_pack_arm_2d(arm), self.device)
        volume, planar, poly = propagation_residual_v4_gpu(image, bg, rel, self.group, self.pitch, self.device)
        return r4.unsqueeze(0), volume.unsqueeze(0), planar.unsqueeze(0), poly.unsqueeze(0), bg

    @torch.inference_mode()
    def predict(self, path, image, check_stop, *, candidate_limit=B5_CANDIDATE_BUDGET):
        height, width = image.shape
        if min(height, width) < 32:
            raise ValueError("HoloResNet v4 Dual-PGA 原图宽、高均须至少 32 px。")
        pad = ((0, -height % 32), (0, -width % 32))
        padded = np.pad(image, pad, mode="edge") if any(end for _, end in pad) else image
        refs = self.references.select(path, image.shape)
        refs_arrays = []
        mode = "v4_pga_raw_insufficient_references"
        if refs:
            try:
                for ref in refs:
                    check_stop()
                    arr = read_gray(ref)
                    if arr.shape != image.shape:
                        raise ValueError("Reference frame dimensions have changed")
                    refs_arrays.append(np.pad(arr, pad, mode="edge") if padded is not image else arr)
            except (OSError, ValueError):
                refs_arrays.clear()
                mode = "v4_pga_raw_unreadable_reference"

        check_stop()
        previous_tf32 = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            with torch.cuda.device(self.device):
                raw_base, raw_vol, raw_poly = spatial_features_v4_gpu(padded, self.pitch, self.device, group=self.group)
                rb, rv, rp = raw_base.unsqueeze(0), raw_vol.unsqueeze(0), raw_poly.unsqueeze(0)
                opt = optics_phys_vector(self.pitch, self.mag, 532., device=self.device)
                sr4 = spv = sp2 = sppoly = sphys = None
                pr4 = ppv = pp2 = pppoly = pphys = None
                p_bg_np = None
                bg_status = {}
                if refs_arrays:
                    bg = estimate_bg_method("B1", padded, refs_arrays, self.pitch, self.group, self.device)
                    bg_status = {key: bg[key]["status"] for key in ("static", "pod")}
                    sr4, spv, sp2, sppoly, s_bg = self._arm_features(padded, bg["static"])
                    pr4, ppv, pp2, pppoly, p_bg = self._arm_features(padded, bg["pod"])
                    p_bg_np = p_bg[:height, :width].detach().cpu().numpy().astype(np.float32)
                    # Match cache_B1_phys quantization (mad_fp16, neff_u8) bit-for-bit.
                    phys_aux = bg["phys_aux"]
                    mad_t = phys_aux["mad"].detach().to(dtype=torch.float16).to(device=self.device, dtype=torch.float32)
                    neff_u8 = (phys_aux["n_eff_frac"].detach() * 255.0).round().clamp(0.0, 255.0).to(dtype=torch.uint8)
                    neff_t = neff_u8.to(device=self.device, dtype=torch.float32) / 255.0
                    tgt_t = torch.from_numpy(padded.astype(np.float32)).to(device=self.device)
                    sphys = build_bg_phys_4ch_s2(tgt_t, s_bg, mad_t, neff_t)
                    pphys = build_bg_phys_4ch_s2(tgt_t, p_bg, mad_t, neff_t)
                    mode = ("v4_pga_protected_pod4_learnable_gate" if bg_status["pod"] == "repaired_pod4"
                            else "v4_pga_static_fallback" if bg_status["static"] == "static"
                            else "v4_pga_raw_low_probes")
                check_stop()
                with torch.amp.autocast("cuda", dtype=self.dtype):
                    heads = self.net(
                        rb, rv, raw_poly_s2=rp,
                        static_res_4ch=sr4, static_prop_vol_s2=spv, static_prop_2d_s2=sp2,
                        static_prop_poly_s2=sppoly, static_phys_s2=sphys,
                        pod_res_4ch=pr4, pod_prop_vol_s2=ppv, pod_prop_2d_s2=pp2,
                        pod_prop_poly_s2=pppoly, pod_phys_s2=pphys,
                        optics=opt, return_aux=False, return_gate_maps=True,
                    )
                fg_s2 = torch.maximum(
                    torch.sigmoid(heads["vote_20"][0, 0].float()).amax(dim=0),
                    torch.sigmoid(heads["3d_20"][0, 0].float()).amax(dim=0),
                )
                fg_full = torch.nn.functional.interpolate(
                    fg_s2[None, None], size=padded.shape, mode="bilinear", align_corners=False
                )[0, 0, :height, :width].clamp(0.0, 1.0)
                self.last_focus_attn_map = fg_full.detach().cpu().numpy().astype(np.float32, copy=False)
                gmaps = heads.get("gate_maps") or {}
                alpha_pod = gmaps.get("alpha_pod")
                self.last_review_context = {
                    "cls_logits_20": heads["3d_20"][0, 0].float().detach().cpu().numpy(),
                    "scale_20": heads["scale_20"][0, 0].float().detach().cpu().numpy(),
                    "vote_fg_20": torch.sigmoid(heads["vote_20"][0, 0].float()).detach().cpu().numpy(),
                    "alpha_pod_s2": alpha_pod[0, 0].float().detach().cpu().numpy() if alpha_pod is not None else None,
                    "bg_dn": p_bg_np,
                }
                candidates = decode_phys_deform_v2(heads, raw_vol_s2=rv, prop_vol_s2=ppv,
                                                   pitch_um=self.pitch, limit=B5_DECODE_LIMIT, halo_dedup=True)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous_tf32
            _maybe_empty_cuda_cache(self.device)

        valid = (np.isfinite(candidates[:, :4]).all(axis=1) & (candidates[:, 2] > -1e8) &
                 ((candidates[:, :2] >= 0) & (candidates[:, :2] < [width, height])).all(axis=1))
        top = candidates[valid][:candidate_limit]
        return top[:, [0, 1, 3, 2]], dict(
            mode=mode, decoder="decode_v3", architecture="v4_dual_pga",
            references=list(map(str, refs)) if refs_arrays else [],
            background_status=bg_status,
        )


def _compute_b4_with_phys_aux(target_np, refs_np, pitch, grp, device):
    res = estimate_bg_method("B4", target_np, refs_np, pitch, grp, device)
    if "phys_aux" not in res or res["phys_aux"] is None:
        stack = torch.stack([torch.as_tensor(r, dtype=torch.float32, device=device) for r in refs_np], dim=0)
        mad_map = (stack - stack.median(dim=0).values[None]).abs().median(dim=0).values * 1.4826
        rel_f = res["pod"]["rel"].float()
        n_eff_frac = (rel_f > 0).float().clamp(0.0, 1.0) * 0.90
        res["phys_aux"] = {"mad": mad_map, "n_eff_frac": n_eff_frac}
    return res


def _v5_guard_band(keep_lo: float, keep_hi: float):
    """Expand a shifted 5 cm working band by 2.5–5.0 mm guard margins matching TRAIN-007 validation."""
    lo = float(np.clip(keep_lo, 0.0, 95.0))
    hi = float(np.clip(keep_hi, lo + 5.0, 100.0))
    if lo <= 0.1 and hi >= 99.9:
        return 0.0, 100.0, 0.0, 100.0
    if lo <= 0.1:
        return 0.0, min(100.0, hi + 5.0), 0.0, hi
    if hi >= 99.9:
        return max(0.0, lo - 5.0), 100.0, lo, 100.0
    return max(0.0, lo - 2.5), min(100.0, hi + 2.5), lo, hi


class HoloResNetV5PhysDetector:
    """Production adapter for HoloResNet v5 (`MultiMagPhysV5Net` + `B4_LogBand` + movable 5 cm band)."""

    def __init__(
        self,
        weights,
        device,
        group,
        magnification,
        images,
        context,
        *,
        v5_band_mode: str = "full100",
        v5_z_min_mm: float = 0.0,
        v5_z_max_mm: float = 100.0,
    ):
        state = torch.load(weights, map_location="cpu", weights_only=True)
        if state.get("version") != "multimag_phys_v5" or "ema" not in state:
            raise ValueError("HoloResNet v5 需要 multimag_phys_v5 EMA 权重。")
        self.net = to_fast_v4(MultiMagPhysV5Net(state.get("seed", 20261227)), device).eval()
        self.net.load_state_dict(state["ema"], strict=True)
        self.device = device
        self.dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
        self.group = group
        self.mag = float(magnification)
        self.pitch = 20.0 / self.mag
        self.references = B5ReferenceSelector(images, context)
        raw_bm = str(v5_band_mode or "auto").strip().lower()
        self.band_mode = "full100" if raw_bm == "auto" else raw_bm
        self.z_min_mm = float(v5_z_min_mm)
        self.z_max_mm = float(v5_z_max_mm)
        self.last_focus_attn_map = None
        self.last_review_context = None

    def _run_band(self, padded, height, width, arms_unpacked, mad_t, neff_t, z_lo, z_hi, check_stop, *, cache_key=None):
        check_stop()
        rb, rv, rp, rc = SHARED_FRAME_FEATURE_CACHE.get_raw_v5(
            cache_key, padded, self.pitch, self.device, self.group, z_lo, z_hi
        )
        opt = optics_phys_vector(self.pitch, self.mag, 532.0, device=self.device)
        zr_t = torch.tensor([[float(z_lo), float(z_hi)]], device=self.device, dtype=torch.float32)

        sr4 = spv = sp2 = sppoly = spcpx = sphys = None
        pr4 = ppv = pp2 = pppoly = ppcpx = pphys = None
        p_bg_np = None
        if arms_unpacked is not None:
            s_r4, s_bg, s_rel = arms_unpacked["static"]
            p_r4, p_bg, p_rel = arms_unpacked["pod"]
            spv_t, sp2_t, sppo_t, spc_t = propagation_residual_v5_gpu(
                padded, s_bg, s_rel, self.group, self.pitch, self.device, z_min_mm=z_lo, z_max_mm=z_hi
            )
            ppv_t, pp2_t, pppo_t, ppc_t = propagation_residual_v5_gpu(
                padded, p_bg, p_rel, self.group, self.pitch, self.device, z_min_mm=z_lo, z_max_mm=z_hi
            )
            tgt_t = torch.from_numpy(padded.astype(np.float32)).to(device=self.device)
            sr4, spv, sp2, sppoly, spcpx = (
                s_r4.unsqueeze(0), spv_t.unsqueeze(0), sp2_t.unsqueeze(0), sppo_t.unsqueeze(0), spc_t.unsqueeze(0)
            )
            pr4, ppv, pp2, pppoly, ppcpx = (
                p_r4.unsqueeze(0), ppv_t.unsqueeze(0), pp2_t.unsqueeze(0), pppo_t.unsqueeze(0), ppc_t.unsqueeze(0)
            )
            sphys = build_bg_phys_4ch_s2(tgt_t, s_bg, mad_t, neff_t)
            pphys = build_bg_phys_4ch_s2(tgt_t, p_bg, mad_t, neff_t)
            p_bg_np = p_bg[:height, :width].detach().cpu().numpy().astype(np.float32)

        check_stop()
        with torch.amp.autocast("cuda", dtype=self.dtype):
            heads = self.net(
                rb.unsqueeze(0), rv.unsqueeze(0),
                raw_poly_s2=rp.unsqueeze(0), raw_cpx_s2=rc.unsqueeze(0),
                static_res_4ch=sr4, static_prop_vol_s2=spv, static_prop_2d_s2=sp2,
                static_prop_poly_s2=sppoly, static_prop_cpx_s2=spcpx, static_phys_s2=sphys,
                pod_res_4ch=pr4, pod_prop_vol_s2=ppv, pod_prop_2d_s2=pp2,
                pod_prop_poly_s2=pppoly, pod_prop_cpx_s2=ppcpx, pod_phys_s2=pphys,
                optics=opt, z_range=zr_t, return_aux=False, return_gate_maps=True,
            )

        fg_s2 = torch.maximum(
            torch.sigmoid(heads["vote_20"][0, 0].float()).amax(dim=0),
            torch.sigmoid(heads["3d_20"][0, 0].float()).amax(dim=0),
        )
        fg_full = torch.nn.functional.interpolate(
            fg_s2[None, None], size=padded.shape, mode="bilinear", align_corners=False
        )[0, 0, :height, :width].clamp(0.0, 1.0)
        attn_np = fg_full.detach().cpu().numpy().astype(np.float32, copy=False)
        gmaps = heads.get("gate_maps") or {}
        alpha_pod = gmaps.get("alpha_pod")
        mad_s2_np = (
            mad_t[:height, :width][::2, ::2].detach().cpu().numpy().astype(np.float32)
            if mad_t is not None else None
        )
        review_ctx = {
            "cls_logits_20": heads["3d_20"][0, 0].float().detach().cpu().numpy(),
            "scale_20": heads["scale_20"][0, 0].float().detach().cpu().numpy(),
            "vote_fg_20": torch.sigmoid(heads["vote_20"][0, 0].float()).detach().cpu().numpy(),
            "alpha_pod_s2": alpha_pod[0, 0].float().detach().cpu().numpy() if alpha_pod is not None else None,
            "mad_s2": mad_s2_np,
            "bg_dn": p_bg_np,
            "z_min_mm": float(z_lo),
            "z_max_mm": float(z_hi),
        }
        cands = decode_phys_v5_dedup(
            heads, raw_vol_s2=rv.unsqueeze(0), prop_vol_s2=ppv,
            pitch_um=self.pitch, z_min_mm=float(z_lo), z_max_mm=float(z_hi),
            limit=B5_DECODE_LIMIT, halo_dedup=True, vote_boost=0.0,
        )
        del rb, rv, rp, rc, sr4, spv, sp2, sppoly, spcpx, sphys, pr4, ppv, pp2, pppoly, ppcpx, pphys, heads
        return cands, attn_np, review_ctx

    @torch.inference_mode()
    def predict(self, path, image, check_stop, *, candidate_limit=B5_CANDIDATE_BUDGET):
        height, width = image.shape
        if min(height, width) < 32:
            raise ValueError("HoloResNet v5 原图宽、高均须至少 32 px。")
        pad = ((0, -height % 32), (0, -width % 32))
        padded = np.pad(image, pad, mode="edge") if any(end for _, end in pad) else image
        refs = self.references.select(path, image.shape)
        refs_arrays = []
        mode = "v5_raw_insufficient_references"
        if refs:
            try:
                for ref in refs:
                    check_stop()
                    arr = read_gray(ref)
                    if arr.shape != image.shape:
                        raise ValueError("Reference frame dimensions have changed")
                    refs_arrays.append(np.pad(arr, pad, mode="edge") if padded is not image else arr)
            except (OSError, ValueError):
                refs_arrays.clear()
                mode = "v5_raw_unreadable_reference"

        check_stop()
        previous_tf32 = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            with torch.cuda.device(self.device):
                arms_unpacked = None
                mad_t = neff_t = None
                bg_status = {}
                if refs_arrays:
                    bg = _compute_b4_with_phys_aux(padded, refs_arrays, self.pitch, self.group, self.device)
                    bg_status = {key: bg[key]["status"] for key in ("static", "pod")}
                    arms_unpacked = {
                        sl: _unpack_arm_2d(_pack_arm_2d(bg[sl]), self.device) for sl in ("static", "pod")
                    }
                    phys_aux = bg["phys_aux"]
                    mad_t = phys_aux["mad"].detach().to(dtype=torch.float16).to(device=self.device, dtype=torch.float32)
                    neff_u8 = (phys_aux["n_eff_frac"].detach() * 255.0).round().clamp(0.0, 255.0).to(dtype=torch.uint8)
                    neff_t = neff_u8.to(device=self.device, dtype=torch.float32) / 255.0
                    mode = f"v5_b4_logband_{self.band_mode}"

                path_key = str(Path(path).resolve()) if path is not None else None
                if self.band_mode == "stitch_2band":
                    c_lo, attn_lo, ctx_lo = self._run_band(
                        padded, height, width, arms_unpacked, mad_t, neff_t, 0.0, 55.0, check_stop, cache_key=path_key
                    )
                    if len(c_lo):
                        c_lo = c_lo[c_lo[:, 3] < 50.0]
                    c_hi, attn_hi, ctx_hi = self._run_band(
                        padded, height, width, arms_unpacked, mad_t, neff_t, 45.0, 100.0, check_stop, cache_key=path_key
                    )
                    if len(c_hi):
                        c_hi = c_hi[c_hi[:, 3] >= 50.0]
                    candidates = stitch_two_band_detections(c_lo, c_hi, limit=B5_DECODE_LIMIT)
                    self.last_focus_attn_map = np.maximum(attn_lo, attn_hi)
                    use_hi = len(c_hi) >= len(c_lo)
                    self.last_review_context = {
                        **(ctx_hi if use_hi else ctx_lo),
                        "split_mm": 50.0,
                        "bands": [ctx_lo, ctx_hi],
                    }
                    used_range = [0.0, 100.0]
                elif self.band_mode == "band_5cm":
                    inf_lo, inf_hi, keep_lo, keep_hi = _v5_guard_band(self.z_min_mm, self.z_max_mm)
                    candidates, attn_np, rev_ctx = self._run_band(
                        padded, height, width, arms_unpacked, mad_t, neff_t, inf_lo, inf_hi, check_stop, cache_key=path_key
                    )
                    if len(candidates):
                        if keep_hi >= 99.9:
                            candidates = candidates[candidates[:, 3] >= keep_lo]
                        else:
                            candidates = candidates[(candidates[:, 3] >= keep_lo) & (candidates[:, 3] < keep_hi)]
                    self.last_focus_attn_map = attn_np
                    self.last_review_context = rev_ctx
                    used_range = [keep_lo, keep_hi]
                else:
                    candidates, attn_np, rev_ctx = self._run_band(
                        padded, height, width, arms_unpacked, mad_t, neff_t, 0.0, 100.0, check_stop, cache_key=path_key
                    )
                    self.last_focus_attn_map = attn_np
                    self.last_review_context = rev_ctx
                    used_range = [0.0, 100.0]
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous_tf32
            _maybe_empty_cuda_cache(self.device)

        valid = (np.isfinite(candidates[:, :4]).all(axis=1) & (candidates[:, 2] > -1e8) &
                 ((candidates[:, :2] >= 0) & (candidates[:, :2] < [width, height])).all(axis=1)) if len(candidates) else np.zeros(0, dtype=bool)
        top = candidates[valid][:candidate_limit] if len(candidates) else np.zeros((0, 4), dtype=np.float32)
        return top[:, [0, 1, 3, 2]], dict(
            mode=mode, decoder="decode_phys_v5", architecture="multimag_phys_v5",
            band_mode=self.band_mode, z_range_mm=used_range,
            references=list(map(str, refs)) if refs_arrays else [],
            background_status=bg_status,
        )


TRAIN009_SEED = 20261229
TRAIN009_NATIVE_BANDS = {
    "CF2": (0.0, 100.0),
    "CF3": (0.0, 100.0),
    "CF4": (0.0, 80.0),
    "CF5": (0.0, 30.0),
    "M8X": (0.0, 30.0),
}


def _quantize_clean_logpod4_outputs(res: dict, device: torch.device):
    """Exact fp16/u8 quantization round-trip matching `train_v7_ortho.py::build_v7_ortho_cache`."""
    naive_bg = res["naive_bg"].detach().to(dtype=torch.float16).to(device=device, dtype=torch.float32)
    pod_bg = res["pod"]["bg"].detach().to(dtype=torch.float16).to(device=device, dtype=torch.float32)
    pod_rel_u8 = (res["pod"]["reliability"].detach() * 255.0).round().clamp(0.0, 255.0).to(dtype=torch.uint8)
    pod_rel = pod_rel_u8.to(device=device, dtype=torch.float32) / 255.0
    mad_t = res["phys_aux"]["mad"].detach().to(dtype=torch.float16).to(device=device, dtype=torch.float32)
    neff_u8 = (res["phys_aux"]["n_eff_frac"].detach() * 255.0).round().clamp(0.0, 255.0).to(dtype=torch.uint8)
    neff_t = neff_u8.to(device=device, dtype=torch.float32) / 255.0
    return naive_bg, pod_bg, pod_rel, mad_t, neff_t


class _Train009V5BaseDetector:
    """Shared band-execution & reference-loading framework for TRAIN-009 (`ortho_dual_pga` & `clean_pod4`)."""

    arm_name: str = ""
    arch_name: str = ""

    def _init_common(
        self,
        device,
        group,
        magnification,
        images,
        context,
        *,
        v5_band_mode: str = "native",
        v5_z_min_mm: float = 0.0,
        v5_z_max_mm: float = 100.0,
        enable_schlieren_gate: bool = True,
        force_native_proxy: bool = True,
    ):
        self.device = device
        self.dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
        self.group = group
        self.mag = float(magnification)
        self.pitch = 20.0 / self.mag
        self.references = B5ReferenceSelector(images, context)
        raw_bm = str(v5_band_mode or "native").strip().lower()
        self.band_mode = "native" if raw_bm == "auto" else raw_bm
        self.z_min_mm = float(v5_z_min_mm)
        self.z_max_mm = float(v5_z_max_mm)
        self.enable_schlieren_gate = bool(enable_schlieren_gate)
        self.force_native_proxy = bool(force_native_proxy)
        self.last_focus_attn_map = None
        self.last_review_context = None
        self.last_slot_weights_maps = None
        self.last_schlieren_attenuated = 0

    def _run_band(self, padded, height, width, bg_bundle, z_lo, z_hi, check_stop, *, cache_key=None):
        raise NotImplementedError

    def _dispatch_bands(self, padded, height, width, bg_bundle, check_stop, *, cache_key=None, subrange_margin_mm: float = 0.0):
        native_lo, native_hi = TRAIN009_NATIVE_BANDS.get(str(self.group).upper(), (0.0, 100.0))
        if self.force_native_proxy:
            if self.band_mode == "band_5cm":
                keep_lo = float(np.clip(self.z_min_mm, 0.0, 95.0))
                keep_hi = float(np.clip(self.z_max_mm, keep_lo + 5.0, 100.0))
                candidates, attn_np, rev_ctx, sw_maps = self._run_band(
                    padded, height, width, bg_bundle, native_lo, native_hi, check_stop, cache_key=cache_key
                )
                eff_lo = max(native_lo, keep_lo - float(subrange_margin_mm))
                eff_hi = min(native_hi, keep_hi + float(subrange_margin_mm))
                if len(candidates):
                    candidates = candidates[(candidates[:, 3] >= eff_lo) & (candidates[:, 3] <= eff_hi)]
                self.last_focus_attn_map = attn_np
                self.last_review_context = rev_ctx
                self.last_slot_weights_maps = sw_maps
                return candidates, [keep_lo, min(keep_hi, native_hi)], "native_subrange_filter"
            # Rule 1 (SW-Fix-1): auto / native / stitch_2band / full100 all run single native band (2x faster & zero OOD)
            candidates, attn_np, rev_ctx, sw_maps = self._run_band(
                padded, height, width, bg_bundle, native_lo, native_hi, check_stop, cache_key=cache_key
            )
            self.last_focus_attn_map = attn_np
            self.last_review_context = rev_ctx
            self.last_slot_weights_maps = sw_maps
            return candidates, [native_lo, native_hi], "native"

        if self.band_mode == "stitch_2band":
            c_lo, attn_lo, ctx_lo, sw_lo = self._run_band(
                padded, height, width, bg_bundle, 0.0, 55.0, check_stop, cache_key=cache_key
            )
            if len(c_lo):
                c_lo = c_lo[c_lo[:, 3] < 50.0]
            c_hi, attn_hi, ctx_hi, sw_hi = self._run_band(
                padded, height, width, bg_bundle, 45.0, 100.0, check_stop, cache_key=cache_key
            )
            if len(c_hi):
                c_hi = c_hi[c_hi[:, 3] >= 50.0]
            candidates = stitch_two_band_detections(c_lo, c_hi, limit=B5_DECODE_LIMIT)
            self.last_focus_attn_map = np.maximum(attn_lo, attn_hi)
            use_hi = len(c_hi) >= len(c_lo)
            self.last_review_context = {
                **(ctx_hi if use_hi else ctx_lo),
                "split_mm": 50.0,
                "bands": [ctx_lo, ctx_hi],
            }
            self.last_slot_weights_maps = sw_hi if use_hi else sw_lo
            return candidates, [0.0, 100.0], "stitch_2band"
        if self.band_mode == "band_5cm":
            inf_lo, inf_hi, keep_lo, keep_hi = _v5_guard_band(self.z_min_mm, self.z_max_mm)
            candidates, attn_np, rev_ctx, sw_maps = self._run_band(
                padded, height, width, bg_bundle, inf_lo, inf_hi, check_stop, cache_key=cache_key
            )
            if len(candidates):
                if keep_hi >= 99.9:
                    candidates = candidates[candidates[:, 3] >= keep_lo]
                else:
                    candidates = candidates[(candidates[:, 3] >= keep_lo) & (candidates[:, 3] < keep_hi)]
            self.last_focus_attn_map = attn_np
            self.last_review_context = rev_ctx
            self.last_slot_weights_maps = sw_maps
            return candidates, [keep_lo, keep_hi], "band_5cm"
        if self.band_mode == "native":
            candidates, attn_np, rev_ctx, sw_maps = self._run_band(
                padded, height, width, bg_bundle, native_lo, native_hi, check_stop, cache_key=cache_key
            )
            self.last_focus_attn_map = attn_np
            self.last_review_context = rev_ctx
            self.last_slot_weights_maps = sw_maps
            return candidates, [native_lo, native_hi], "native"
        candidates, attn_np, rev_ctx, sw_maps = self._run_band(
            padded, height, width, bg_bundle, 0.0, 100.0, check_stop, cache_key=cache_key
        )
        self.last_focus_attn_map = attn_np
        self.last_review_context = rev_ctx
        self.last_slot_weights_maps = sw_maps
        return candidates, [0.0, 100.0], "full100"

    @torch.inference_mode()
    def predict_with_refs(
        self,
        image: np.ndarray,
        refs_arrays: list[np.ndarray],
        check_stop,
        *,
        candidate_limit=B5_CANDIDATE_BUDGET,
        refs_paths=(),
        cache_key: str | None = None,
        subrange_margin_mm: float = 0.0,
    ):
        height, width = image.shape
        if min(height, width) < 32:
            raise ValueError(f"{self.arm_name} 原图宽、高均须至少 32 px。")
        pad = ((0, -height % 32), (0, -width % 32))
        padded = np.pad(image, pad, mode="edge") if any(end for _, end in pad) else image
        padded_refs = [
            np.pad(arr, pad, mode="edge") if (padded is not image and arr.shape == image.shape) else arr
            for arr in refs_arrays
        ]

        check_stop()
        previous_tf32 = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            with torch.cuda.device(self.device):
                bg_bundle = None
                bg_status = {}
                mode = f"{self.arm_name}_raw_only_fallback"
                if padded_refs:
                    refs_key = tuple(str(Path(p).resolve()) for p in refs_paths) if refs_paths else ()
                    bg_bundle, bg_status = SHARED_FRAME_FEATURE_CACHE.get_clean_logpod4(
                        cache_key, refs_key, padded, padded_refs, self.device
                    )
                    mode = f"{self.arm_name}_{self.band_mode}"

                self.last_slot_weights_maps = None
                self.last_schlieren_attenuated = 0
                candidates, used_range, eff_band_mode = self._dispatch_bands(
                    padded, height, width, bg_bundle, check_stop,
                    cache_key=cache_key, subrange_margin_mm=subrange_margin_mm,
                )
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous_tf32
            _maybe_empty_cuda_cache(self.device)

        valid = (
            np.isfinite(candidates[:, :4]).all(axis=1)
            & (candidates[:, 2] > -1e8)
            & ((candidates[:, :2] >= 0) & (candidates[:, :2] < [width, height])).all(axis=1)
        ) if len(candidates) else np.zeros(0, dtype=bool)
        top = candidates[valid][:candidate_limit] if len(candidates) else np.zeros((0, 4), dtype=np.float32)
        return top[:, [0, 1, 3, 2]], dict(
            mode=mode,
            decoder="decode_phys_v5_dedup",
            architecture=self.arch_name,
            arm=self.arm_name,
            band_mode=self.band_mode,
            effective_band_mode=eff_band_mode,
            z_range_mm=used_range,
            schlieren_attenuated=int(self.last_schlieren_attenuated),
            references=list(map(str, refs_paths)) if padded_refs else [],
            background_status=bg_status,
        )

    @torch.inference_mode()
    def predict(self, path, image, check_stop, *, candidate_limit=B5_CANDIDATE_BUDGET, subrange_margin_mm: float = 0.0):
        refs = self.references.select(path, image.shape)
        refs_arrays = []
        if refs:
            try:
                for ref in refs:
                    check_stop()
                    arr = read_gray(ref)
                    if arr.shape != image.shape:
                        raise ValueError("Reference frame dimensions have changed")
                    refs_arrays.append(arr)
            except (OSError, ValueError):
                refs_arrays.clear()
        return self.predict_with_refs(
            image, refs_arrays, check_stop, candidate_limit=candidate_limit,
            refs_paths=refs if refs_arrays else (),
            cache_key=str(Path(path).resolve()) if path is not None else None,
            subrange_margin_mm=subrange_margin_mm,
        )


class HoloResNetOrthoDualPGADetector(_Train009V5BaseDetector):
    """TRAIN-009 `ortho_dual_pga`: v5 + orthogonal 3-slot (Raw / Naive-Static / Clean-LogPOD4) + 7-ch Simplex PGA."""

    arm_name = "ortho_dual_pga"
    arch_name = "multimag_phys_v5_ortho"

    def __init__(
        self,
        weights,
        device,
        group,
        magnification,
        images,
        context,
        *,
        v5_band_mode: str = "native",
        v5_z_min_mm: float = 0.0,
        v5_z_max_mm: float = 100.0,
        enable_schlieren_gate: bool = True,
        force_native_proxy: bool = True,
    ):
        state = torch.load(weights, map_location="cpu", weights_only=True)
        if state.get("arm") != "ortho_dual_pga" or state.get("step") != 400 or "ema" not in state:
            raise ValueError("Ortho-Dual-PGA 需要 TRAIN-009 ortho_dual_pga Step 400 EMA 权重。")
        self.net = to_fast_v4(
            MultiMagPhysV5OrthoNet(seed=TRAIN009_SEED, use_level2_cross_slot=True), device
        ).eval()
        self.net.load_state_dict(state["ema"], strict=True)
        self._init_common(
            device, group, magnification, images, context,
            v5_band_mode=v5_band_mode, v5_z_min_mm=v5_z_min_mm, v5_z_max_mm=v5_z_max_mm,
            enable_schlieren_gate=enable_schlieren_gate, force_native_proxy=force_native_proxy,
        )

    def _run_band(self, padded, height, width, bg_bundle, z_lo, z_hi, check_stop, *, cache_key=None):
        check_stop()
        rb, rv, rp, rc = SHARED_FRAME_FEATURE_CACHE.get_raw_v5(
            cache_key, padded, self.pitch, self.device, self.group, z_lo, z_hi
        )
        opt = optics_phys_vector(self.pitch, self.mag, 532.0, device=self.device)
        zr_t = torch.tensor([[float(z_lo), float(z_hi)]], device=self.device, dtype=torch.float32)

        bg_in = {}
        spv_out = ppv_out = None
        p_bg_np = None
        mad_s2_np = None
        sh_mov_s2 = sh_l2_s2 = None
        if bg_bundle is not None:
            naive_bg, pod_bg, pod_rel, mad_t, neff_t = bg_bundle
            tgt_t = torch.as_tensor(padded, dtype=torch.float32, device=self.device)

            s_bg = naive_bg.float()
            s_rel = torch.ones_like(s_bg)
            s_r4 = _res4_exact(tgt_t, s_bg, s_rel)
            spv, sp2, sppoly, spcpx = propagation_residual_v5_gpu(
                padded, s_bg, s_rel, self.group, self.pitch, self.device, z_min_mm=z_lo, z_max_mm=z_hi
            )

            p_bg = pod_bg.float()
            p_rel = pod_rel.float()
            if self.enable_schlieren_gate:
                att_hw, _att_s2, sh_mov_s2, sh_l2_s2 = compute_schlieren_sheath_gate(tgt_t, p_bg)
                p_rel = (p_rel * att_hw).clamp(0.05, 1.0)
            p_r4 = _res4_exact(tgt_t, p_bg, p_rel)
            ppv, pp2, pppoly, ppcpx = propagation_residual_v5_gpu(
                padded, p_bg, p_rel, self.group, self.pitch, self.device, z_min_mm=z_lo, z_max_mm=z_hi
            )

            s_phys, p_phys, _ = build_ortho_phys_s2(
                tgt_t, s_bg, p_bg, mad_t, neff_t, has_static=True, has_pod=True
            )
            spv_out = spv.unsqueeze(0)
            ppv_out = ppv.unsqueeze(0)
            bg_in = {
                "static_res_4ch": s_r4.unsqueeze(0),
                "static_prop_vol_s2": spv_out,
                "static_prop_2d_s2": sp2.unsqueeze(0),
                "static_prop_poly_s2": sppoly.unsqueeze(0),
                "static_prop_cpx_s2": spcpx.unsqueeze(0),
                "static_phys_s2": s_phys,
                "pod_res_4ch": p_r4.unsqueeze(0),
                "pod_prop_vol_s2": ppv_out,
                "pod_prop_2d_s2": pp2.unsqueeze(0),
                "pod_prop_poly_s2": pppoly.unsqueeze(0),
                "pod_prop_cpx_s2": ppcpx.unsqueeze(0),
                "pod_phys_s2": p_phys,
            }
            p_bg_np = p_bg[:height, :width].detach().cpu().numpy().astype(np.float32)
            mad_s2_np = mad_t[:height, :width][::2, ::2].detach().cpu().numpy().astype(np.float32)

        check_stop()
        with torch.amp.autocast("cuda", dtype=self.dtype):
            heads = self.net(
                rb.unsqueeze(0), rv.unsqueeze(0),
                raw_poly_s2=rp.unsqueeze(0), raw_cpx_s2=rc.unsqueeze(0),
                optics=opt, z_range=zr_t, return_aux=False, return_gate_maps=True, **bg_in,
            )

        fg_s2 = torch.maximum(
            torch.sigmoid(heads["vote_20"][0, 0].float()).amax(dim=0),
            torch.sigmoid(heads["3d_20"][0, 0].float()).amax(dim=0),
        )
        fg_full = torch.nn.functional.interpolate(
            fg_s2[None, None], size=padded.shape, mode="bilinear", align_corners=False
        )[0, 0, :height, :width].clamp(0.0, 1.0)
        attn_np = fg_full.detach().cpu().numpy().astype(np.float32, copy=False)

        gmaps = heads.get("gate_maps") or {}
        alpha_pod = gmaps.get("alpha_pod")
        sw = gmaps.get("slot_weights_3d")
        sw_maps = {}
        if sw is not None:
            sw_2d = sw.float().mean(dim=2)[0]  # (3, H/2, W/2)
            sw_maps.update({
                "w_raw": (sw_2d[0].clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().numpy(),
                "w_static": (sw_2d[1].clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().numpy(),
                "w_pod": (sw_2d[2].clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().numpy(),
            })
        if sh_mov_s2 is not None and sh_l2_s2 is not None:
            sw_maps["sheath_mov"] = (sh_mov_s2[0, 0].float().clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().numpy()
            sw_maps["sheath_l2"] = (sh_l2_s2[0, 0].float().clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().numpy()
        sw_maps_out = sw_maps or None

        if spv_out is not None and ppv_out is not None and sw is not None:
            sw_f = sw.float()
            w_s, w_p = sw_f[:, 1:2], sw_f[:, 2:3]
            prop_dec = ((w_s * spv_out.float() + w_p * ppv_out.float()) / (w_s + w_p).clamp_min(1e-4)).to(dtype=ppv_out.dtype)
        else:
            prop_dec = ppv_out if ppv_out is not None else spv_out

        review_ctx = {
            "cls_logits_20": heads["3d_20"][0, 0].float().detach().cpu().numpy(),
            "scale_20": heads["scale_20"][0, 0].float().detach().cpu().numpy(),
            "vote_fg_20": torch.sigmoid(heads["vote_20"][0, 0].float()).detach().cpu().numpy(),
            "alpha_pod_s2": alpha_pod[0, 0].float().detach().cpu().numpy() if alpha_pod is not None else None,
            "mad_s2": mad_s2_np,
            "bg_dn": p_bg_np,
            "z_min_mm": float(z_lo),
            "z_max_mm": float(z_hi),
        }
        cands = decode_phys_v5_dedup(
            heads, raw_vol_s2=rv.unsqueeze(0), prop_vol_s2=prop_dec,
            pitch_um=self.pitch, z_min_mm=float(z_lo), z_max_mm=float(z_hi),
            limit=B5_DECODE_LIMIT, halo_dedup=True, vote_boost=0.0,
        )
        if sh_l2_s2 is not None and len(cands):
            cands, n_sh = calibrate_schlieren_scores(cands, sh_l2_s2)
            self.last_schlieren_attenuated += int(n_sh)
        del rb, rv, rp, rc, bg_in, spv_out, ppv_out, prop_dec, heads
        return cands, attn_np, review_ctx, sw_maps_out


class HoloResNetCleanPod4Detector(_Train009V5BaseDetector):
    """TRAIN-009 `clean_pod4`: v5 + single Clean-LogPOD4 background slot (fastest, zero slow_fp erasure)."""

    arm_name = "clean_pod4"
    arch_name = "multimag_phys_v5"

    def __init__(
        self,
        weights,
        device,
        group,
        magnification,
        images,
        context,
        *,
        v5_band_mode: str = "native",
        v5_z_min_mm: float = 0.0,
        v5_z_max_mm: float = 100.0,
        enable_schlieren_gate: bool = True,
        force_native_proxy: bool = True,
    ):
        state = torch.load(weights, map_location="cpu", weights_only=True)
        if state.get("arm") != "clean_pod4" or state.get("step") != 400 or "ema" not in state:
            raise ValueError("Clean-LogPOD4 需要 TRAIN-009 clean_pod4 Step 400 EMA 权重。")
        self.net = to_fast_v4(
            MultiMagPhysV5Net(seed=TRAIN009_SEED, use_level2_cross_slot=False), device
        ).eval()
        self.net.load_state_dict(state["ema"], strict=True)
        self._init_common(
            device, group, magnification, images, context,
            v5_band_mode=v5_band_mode, v5_z_min_mm=v5_z_min_mm, v5_z_max_mm=v5_z_max_mm,
            enable_schlieren_gate=enable_schlieren_gate, force_native_proxy=force_native_proxy,
        )

    def _run_band(self, padded, height, width, bg_bundle, z_lo, z_hi, check_stop, *, cache_key=None):
        check_stop()
        rb, rv, rp, rc = SHARED_FRAME_FEATURE_CACHE.get_raw_v5(
            cache_key, padded, self.pitch, self.device, self.group, z_lo, z_hi
        )
        opt = optics_phys_vector(self.pitch, self.mag, 532.0, device=self.device)
        zr_t = torch.tensor([[float(z_lo), float(z_hi)]], device=self.device, dtype=torch.float32)

        bg_in = {}
        ppv_out = None
        p_bg_np = None
        pod_rel_s2_np = None
        mad_s2_np = None
        sh_mov_s2 = sh_l2_s2 = None
        diag_maps = None
        if bg_bundle is not None:
            _naive_bg, pod_bg, pod_rel, _mad_t, _neff_t = bg_bundle
            tgt_t = torch.as_tensor(padded, dtype=torch.float32, device=self.device)
            p_bg = pod_bg.float()
            p_rel = pod_rel.float()
            if self.enable_schlieren_gate:
                att_hw, _att_s2, sh_mov_s2, sh_l2_s2 = compute_schlieren_sheath_gate(tgt_t, p_bg)
                p_rel = (p_rel * att_hw).clamp(0.05, 1.0)
                diag_maps = {
                    "sheath_mov": (sh_mov_s2[0, 0].float().clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().numpy(),
                    "sheath_l2": (sh_l2_s2[0, 0].float().clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().numpy(),
                }
            p_r4 = _res4_exact(tgt_t, p_bg, p_rel)
            ppv, pp2, pppoly, ppcpx = propagation_residual_v5_gpu(
                padded, p_bg, p_rel, self.group, self.pitch, self.device, z_min_mm=z_lo, z_max_mm=z_hi
            )
            ppv_out = ppv.unsqueeze(0)
            bg_in = {
                "pod_res_4ch": p_r4.unsqueeze(0),
                "pod_prop_vol_s2": ppv_out,
                "pod_prop_2d_s2": pp2.unsqueeze(0),
                "pod_prop_poly_s2": pppoly.unsqueeze(0),
                "pod_prop_cpx_s2": ppcpx.unsqueeze(0),
            }
            p_bg_np = p_bg[:height, :width].detach().cpu().numpy().astype(np.float32)
            pod_rel_s2_np = p_rel[:height, :width][::2, ::2].detach().cpu().numpy().astype(np.float32)
            mad_s2_np = _mad_t[:height, :width][::2, ::2].detach().cpu().numpy().astype(np.float32)

        check_stop()
        with torch.amp.autocast("cuda", dtype=self.dtype):
            heads = self.net(
                rb.unsqueeze(0), rv.unsqueeze(0),
                raw_poly_s2=rp.unsqueeze(0), raw_cpx_s2=rc.unsqueeze(0),
                optics=opt, z_range=zr_t, return_aux=False, return_gate_maps=False, **bg_in,
            )

        fg_s2 = torch.maximum(
            torch.sigmoid(heads["vote_20"][0, 0].float()).amax(dim=0),
            torch.sigmoid(heads["3d_20"][0, 0].float()).amax(dim=0),
        )
        fg_full = torch.nn.functional.interpolate(
            fg_s2[None, None], size=padded.shape, mode="bilinear", align_corners=False
        )[0, 0, :height, :width].clamp(0.0, 1.0)
        attn_np = fg_full.detach().cpu().numpy().astype(np.float32, copy=False)

        review_ctx = {
            "cls_logits_20": heads["3d_20"][0, 0].float().detach().cpu().numpy(),
            "scale_20": heads["scale_20"][0, 0].float().detach().cpu().numpy(),
            "vote_fg_20": torch.sigmoid(heads["vote_20"][0, 0].float()).detach().cpu().numpy(),
            "alpha_pod_s2": pod_rel_s2_np,
            "mad_s2": mad_s2_np,
            "bg_dn": p_bg_np,
            "z_min_mm": float(z_lo),
            "z_max_mm": float(z_hi),
        }
        cands = decode_phys_v5_dedup(
            heads, raw_vol_s2=rv.unsqueeze(0), prop_vol_s2=ppv_out,
            pitch_um=self.pitch, z_min_mm=float(z_lo), z_max_mm=float(z_hi),
            limit=B5_DECODE_LIMIT, halo_dedup=True, vote_boost=0.0,
        )
        if sh_l2_s2 is not None and len(cands):
            cands, n_sh = calibrate_schlieren_scores(cands, sh_l2_s2)
            self.last_schlieren_attenuated += int(n_sh)
        del rb, rv, rp, rc, bg_in, ppv_out, heads
        return cands, attn_np, review_ctx, diag_maps


TRAIN010_SEED = 20261230
PLANB_SUBSPACE_EPS = 12.0


def _quantize_subspace_bank_outputs(bk: dict, device: torch.device) -> dict:
    """Exact fp16/u8 quantization round-trip matching `train_train010_planb.py::build_planb_cache`."""
    return {
        "mu_log": bk["mu_log"].detach().to(dtype=torch.float16).to(device=device, dtype=torch.float32),
        "mode_maps": bk["mode_maps"].detach().to(dtype=torch.float16).to(device=device, dtype=torch.float32),
        "energy_ratios": bk["energy_ratios"].detach().to(device=device, dtype=torch.float32),
        "mov_leak": bk["mov_leak"].detach().to(device=device, dtype=torch.float32),
        "rel_base": (bk["rel_base"].detach() * 255.0).round().clamp(0.0, 255.0).to(dtype=torch.uint8).to(device=device, dtype=torch.float32) / 255.0,
        "mad": bk["mad"].detach().to(dtype=torch.float16).to(device=device, dtype=torch.float32),
        "neff_frac": (bk["neff_frac"].detach() * 255.0).round().clamp(0.0, 255.0).to(dtype=torch.uint8).to(device=device, dtype=torch.float32) / 255.0,
    }


class HoloResNetPlanBDetector(_Train009V5BaseDetector):
    """TRAIN-010 Plan B: `PhysSubspaceMixer2D` adaptive multi-scale log-subspace + `MultiMagPhysV5Net`."""

    arch_name = "multimag_phys_v5_planb"

    def __init__(
        self,
        weights,
        device,
        group,
        magnification,
        images,
        context,
        *,
        v5_band_mode: str = "native",
        v5_z_min_mm: float = 0.0,
        v5_z_max_mm: float = 100.0,
        enable_schlieren_gate: bool = True,
        force_native_proxy: bool = True,
    ):
        state = torch.load(weights, map_location="cpu", weights_only=True)
        arm = str(state.get("arm") or "")
        mixer_mode = str(state.get("mixer_mode") or "")
        if (
            arm not in ("planb_selective_sup", "planb_nested_sup", "planb_nested_selfsup")
            or mixer_mode not in ("nested_rank", "mode_selective")
            or state.get("step") != 400
            or "ema" not in state
            or "mixer_ema" not in state
        ):
            raise ValueError(f"Plan B 需要 TRAIN-010 Step 400 EMA + mixer_ema 权重，收到 arm={arm!r}, mixer_mode={mixer_mode!r}。")
        self.arm_name = arm
        self.mixer_mode = mixer_mode
        self.net = to_fast_v4(
            MultiMagPhysV5Net(seed=TRAIN010_SEED, use_level2_cross_slot=False), device
        ).eval()
        self.net.load_state_dict(state["ema"], strict=True)
        self.mixer = PhysSubspaceMixer2D(n_modes=6, rank_coarse=4, hidden=24, mode=mixer_mode).to(device).eval()
        self.mixer.load_state_dict(state["mixer_ema"], strict=True)
        self._init_common(
            device, group, magnification, images, context,
            v5_band_mode=v5_band_mode, v5_z_min_mm=v5_z_min_mm, v5_z_max_mm=v5_z_max_mm,
            enable_schlieren_gate=enable_schlieren_gate, force_native_proxy=force_native_proxy,
        )

    def _run_band(self, padded, height, width, bg_bundle, z_lo, z_hi, check_stop, *, cache_key=None):
        check_stop()
        rb, rv, rp, rc = SHARED_FRAME_FEATURE_CACHE.get_raw_v5(
            cache_key, padded, self.pitch, self.device, self.group, z_lo, z_hi
        )
        opt = optics_phys_vector(self.pitch, self.mag, 532.0, device=self.device)
        zr_t = torch.tensor([[float(z_lo), float(z_hi)]], device=self.device, dtype=torch.float32)

        bg_in = {}
        ppv_out = None
        bg_dn_np = None
        alpha_pod_s2_np = None
        mad_s2_np = None
        diag_maps = None
        sh_mov_s2 = sh_l2_s2 = None

        if bg_bundle is not None:
            tgt_t = torch.as_tensor(padded, dtype=torch.float32, device=self.device)
            diag_s2, _daux = build_subspace_diag_s2(
                tgt_t,
                bg_bundle["mu_log"],
                bg_bundle["mode_maps"],
                bg_bundle["energy_ratios"],
                bg_bundle["mov_leak"],
                bg_bundle["mad"],
                bg_bundle["neff_frac"],
                eps=PLANB_SUBSPACE_EPS,
            )
            w_s2, a_s2, k_eff_s2 = self.mixer(diag_s2, opt)
            if self.enable_schlieren_gate:
                bg_star0, _ = synthesize_bg_fullres(
                    bg_bundle["mu_log"], bg_bundle["mode_maps"], w_s2, a_s2, bg_bundle["rel_base"], eps=PLANB_SUBSPACE_EPS
                )
                _att_hw, att_s2, sh_mov_s2, sh_l2_s2 = compute_schlieren_sheath_gate(tgt_t, bg_star0)
                a_use = (a_s2 * att_s2).clamp(0.05, 1.0)
            else:
                a_use = a_s2
            bg_star, rel_star = synthesize_bg_fullres(
                bg_bundle["mu_log"], bg_bundle["mode_maps"], w_s2, a_use, bg_bundle["rel_base"], eps=PLANB_SUBSPACE_EPS
            )
            r4_d = _res4_diff(tgt_t, bg_star, rel_star).unsqueeze(0)
            pv, p2, ppo, pcp = propagation_residual_v5_diff_gpu(
                tgt_t, bg_star, bg_bundle["rel_base"], self.group, self.pitch, self.device,
                z_min_mm=z_lo, z_max_mm=z_hi, use_checkpoint=False, use_peel=True,
                alpha_s2_override=a_use,
            )
            ppv_out = pv.unsqueeze(0)
            bg_in = {
                "pod_res_4ch": r4_d,
                "pod_prop_vol_s2": ppv_out,
                "pod_prop_2d_s2": p2.unsqueeze(0),
                "pod_prop_poly_s2": ppo.unsqueeze(0),
                "pod_prop_cpx_s2": pcp.unsqueeze(0),
            }
            bg_dn_np = bg_star[:height, :width].detach().cpu().numpy().astype(np.float32)
            alpha_pod_s2_np = a_use[0, 0].float().detach().cpu().numpy()
            mad_s2_np = bg_bundle["mad"][:height, :width][::2, ::2].detach().cpu().numpy().astype(np.float32)
            diag_maps = {
                "alpha_pod": (a_use[0, 0].float().clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().numpy(),
                "k_eff": ((k_eff_s2[0, 0].float() / 6.0).clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().numpy(),
            }
            if sh_mov_s2 is not None and sh_l2_s2 is not None:
                diag_maps["sheath_mov"] = (sh_mov_s2[0, 0].float().clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().numpy()
                diag_maps["sheath_l2"] = (sh_l2_s2[0, 0].float().clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().numpy()

        check_stop()
        with torch.amp.autocast("cuda", dtype=self.dtype):
            heads = self.net(
                rb.unsqueeze(0), rv.unsqueeze(0),
                raw_poly_s2=rp.unsqueeze(0), raw_cpx_s2=rc.unsqueeze(0),
                optics=opt, z_range=zr_t, return_aux=False, return_gate_maps=False, **bg_in,
            )

        fg_s2 = torch.maximum(
            torch.sigmoid(heads["vote_20"][0, 0].float()).amax(dim=0),
            torch.sigmoid(heads["3d_20"][0, 0].float()).amax(dim=0),
        )
        fg_full = torch.nn.functional.interpolate(
            fg_s2[None, None], size=padded.shape, mode="bilinear", align_corners=False
        )[0, 0, :height, :width].clamp(0.0, 1.0)
        attn_np = fg_full.detach().cpu().numpy().astype(np.float32, copy=False)

        review_ctx = {
            "cls_logits_20": heads["3d_20"][0, 0].float().detach().cpu().numpy(),
            "scale_20": heads["scale_20"][0, 0].float().detach().cpu().numpy(),
            "vote_fg_20": torch.sigmoid(heads["vote_20"][0, 0].float()).detach().cpu().numpy(),
            "alpha_pod_s2": alpha_pod_s2_np,
            "mad_s2": mad_s2_np,
            "bg_dn": bg_dn_np,
            "z_min_mm": float(z_lo),
            "z_max_mm": float(z_hi),
        }
        cands = decode_phys_v5_dedup(
            heads, raw_vol_s2=rv.unsqueeze(0), prop_vol_s2=ppv_out,
            pitch_um=self.pitch, z_min_mm=float(z_lo), z_max_mm=float(z_hi),
            limit=B5_DECODE_LIMIT, halo_dedup=True, vote_boost=0.0,
        )
        if sh_l2_s2 is not None and len(cands):
            cands, n_sh = calibrate_schlieren_scores(cands, sh_l2_s2)
            self.last_schlieren_attenuated += int(n_sh)
        del rb, rv, rp, rc, bg_in, ppv_out, heads
        return cands, attn_np, review_ctx, diag_maps

    @torch.inference_mode()
    def predict_with_refs(
        self,
        image: np.ndarray,
        refs_arrays: list[np.ndarray],
        check_stop,
        *,
        candidate_limit=B5_CANDIDATE_BUDGET,
        refs_paths=(),
        cache_key: str | None = None,
        subrange_margin_mm: float = 0.0,
    ):
        height, width = image.shape
        if min(height, width) < 32:
            raise ValueError(f"{self.arm_name} 原图宽、高均须至少 32 px。")
        pad = ((0, -height % 32), (0, -width % 32))
        padded = np.pad(image, pad, mode="edge") if any(end for _, end in pad) else image
        padded_refs = [
            np.pad(arr, pad, mode="edge") if (padded is not image and arr.shape == image.shape) else arr
            for arr in refs_arrays
        ]

        check_stop()
        previous_tf32 = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            with torch.cuda.device(self.device):
                bg_bundle = None
                bg_status = {}
                mode = f"{self.arm_name}_raw_only_fallback"
                if padded_refs:
                    refs_key = tuple(str(Path(p).resolve()) for p in refs_paths) if refs_paths else ()
                    bg_bundle, bg_status = SHARED_FRAME_FEATURE_CACHE.get_subspace_bank(
                        cache_key, refs_key, padded, padded_refs, self.device, self.mixer_mode
                    )
                    mode = f"{self.arm_name}_{self.band_mode}"

                self.last_slot_weights_maps = None
                self.last_schlieren_attenuated = 0
                candidates, used_range, eff_band_mode = self._dispatch_bands(
                    padded, height, width, bg_bundle, check_stop,
                    cache_key=cache_key, subrange_margin_mm=subrange_margin_mm,
                )
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous_tf32
            _maybe_empty_cuda_cache(self.device)

        valid = (
            np.isfinite(candidates[:, :4]).all(axis=1)
            & (candidates[:, 2] > -1e8)
            & ((candidates[:, :2] >= 0) & (candidates[:, :2] < [width, height])).all(axis=1)
        ) if len(candidates) else np.zeros(0, dtype=bool)
        top = candidates[valid][:candidate_limit] if len(candidates) else np.zeros((0, 4), dtype=np.float32)
        return top[:, [0, 1, 3, 2]], dict(
            mode=mode,
            decoder="decode_phys_v5_dedup",
            architecture=self.arch_name,
            arm=self.arm_name,
            mixer_mode=self.mixer_mode,
            band_mode=self.band_mode,
            effective_band_mode=eff_band_mode,
            z_range_mm=used_range,
            schlieren_attenuated=int(self.last_schlieren_attenuated),
            references=list(map(str, refs_paths)) if padded_refs else [],
            background_status=bg_status,
        )
