"""Production adapter for the adopted HoloResNet B5 Step 600 EMA."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import torch

from gated_a2 import image_size, recording_frame
from hybrid_release import B5_CANDIDATE_BUDGET, B5_DECODE_LIMIT
from pod_attention_inference import read_gray
from phys_deform_v2.model import decode_phys_deform_v2

# Use the same backbone and feature implementations as the accepted K=350 evaluation.
RESEARCH = Path(__file__).resolve().parent.parent / "combustion foc" / "hybrid_ablation"
for folder in (RESEARCH, RESEARCH / "multimag_v3_plus8x", RESEARCH / "multimag_v4_phys"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from bg_degrade_methods import estimate_bg_method
from multimag_v3_features import (
    _pack_arm_2d, _unpack_arm_2d, propagation_residual_v3_gpu, spatial_features_v3_gpu,
)
from multimag_v3_model import MultiMagPhysDeformV3Net, optics_phys_vector, to_fast_device
from seq12_background import reference_offsets
from v4_features import propagation_residual_v4_gpu, spatial_features_v4_gpu
from v4_model import MultiMagPhysV4Net, to_fast_device as to_fast_v4
from v4_slot_attn import MultiMagPhysV4SlotAttnNet, build_bg_phys_4ch_s2

B5_WINDOW = 12
B5_REFERENCE_COUNT = 9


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

        valid = (np.isfinite(candidates[:, :4]).all(axis=1) & (candidates[:, 2] > -1e8) &
                 ((candidates[:, :2] >= 0) & (candidates[:, :2] < [width, height])).all(axis=1))
        top = candidates[valid][:candidate_limit]
        return top[:, [0, 1, 3, 2]], dict(
            mode=mode, decoder="decode_v3", architecture="v4_dual_pga",
            references=list(map(str, refs)) if refs_arrays else [],
            background_status=bg_status,
        )
