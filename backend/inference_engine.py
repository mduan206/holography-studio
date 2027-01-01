"""Warm-cached accelerated HoloResNet inference engine with explainable diagnostics capture.

Zero modifications to `E:\\processing program\\depth reconstruction\\`:
- Installs Phase 1 C++17+OpenMP+CUDA accelerators via `core_cpp.accelerated_pipeline`.
- Caches loaded PyTorch model weights (`nn.Module`) on GPU across jobs (0s cold start).
- Extends `B5ReferenceSelector` with explicit ordered-list fallback while staying
  100% bit-identical for standard numbered recordings (`MgCF4`, etc.).
- Attaches zero-overhead read-only forward hooks to `phys_rel_static` & `phys_rel_pod`
  to capture `alpha_static`, `alpha_pod`, and `focus_attn` maps per frame.
- Supports atomic per-frame DuckDB ingestion, pause/resume/cancel, and crash-safe
  resume from already-completed frame directories.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import csv
import json
from pathlib import Path
import re
import shutil
import sys
import threading
import time
from typing import Any, Callable

import numpy as np
import torch

from backend.config import DEPTH_RECON_ROOT, STUDIO_ROOT, resolve_effective_band_mode

for _p in (STUDIO_ROOT, DEPTH_RECON_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


class WarmModelRegistry:
    """Thread-safe GPU model weight pool to eliminate repeated disk loads between jobs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._nets: dict[tuple[str, str, str], tuple[torch.nn.Module, dict[str, Any]]] = {}
        self._latest_diag: dict[str, np.ndarray | None] = {
            "alpha_static": None,
            "alpha_pod": None,
            "focus_attn": None,
            "bg_eff_webp": None,
            "k_eff": None,
            "w_raw": None,
            "w_static": None,
            "w_pod": None,
            "sheath_mov": None,
            "sheath_l2": None,
        }
        self._installed = False
        self._worker_mod = None
        self._lru_reader = None

    def clear_latest_diagnostics(self) -> None:
        for k in self._latest_diag:
            self._latest_diag[k] = None

    def snapshot_diagnostics(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for k, v in self._latest_diag.items():
            if v is not None:
                out[k] = v.copy()
        return out

    def warm_model_keys(self) -> list[str]:
        with self._lock:
            return [f"{cls_name}@{dev}" for (cls_name, _w, dev) in self._nets.keys()]

    def release_all(self) -> None:
        with self._lock:
            self._nets.clear()
        if self._lru_reader is not None:
            self._lru_reader.clear()
        try:
            import holoresnet_b5 as hb5
            if hasattr(hb5, "SHARED_FRAME_FEATURE_CACHE"):
                hb5.SHARED_FRAME_FEATURE_CACHE.clear()
        except Exception:
            pass
        try:
            import hybrid_masks as hm
            if hasattr(hm, "clear_substrate_cache"):
                hm.clear_substrate_cache()
        except Exception:
            pass
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def ensure_initialized(self):
        with self._lock:
            if self._installed:
                return self._worker_mod

            from core_cpp.accelerated_pipeline import install_phase1_cpp_accelerators

            worker_mod, lru_reader = install_phase1_cpp_accelerators(fast_png_compress=True)
            self._worker_mod = worker_mod
            self._lru_reader = lru_reader
            self._install_warm_detector_wrappers()
            self._installed = True
            return self._worker_mod

    def _get_or_load_net(
        self,
        key: tuple[str, str, str],
        loader: Callable[[], tuple[torch.nn.Module, dict[str, Any]]],
    ) -> tuple[torch.nn.Module, dict[str, Any]]:
        with self._lock:
            cached = self._nets.get(key)
            if cached is not None:
                return cached
        net, meta = loader()
        with self._lock:
            self._nets[key] = (net, meta)
        return net, meta

    def _install_warm_detector_wrappers(self) -> None:
        import holoresnet_b5 as hb5
        from gated_a2 import image_size
        from seq12_background import reference_offsets

        registry = self
        OrigSelector = hb5.B5ReferenceSelector

        class StudioReferenceSelector(OrigSelector):
            """Exact `B5ReferenceSelector` with explicit ordered-sequence fallback."""

            def __init__(self, images, context):
                super().__init__(images, context)
                self._ordered_paths = list(dict.fromkeys(Path(p).resolve() for p in (*context, *images)))
                self._index_map = {p: idx for idx, p in enumerate(self._ordered_paths)}

            def select(self, target, shape):
                # 1. Exact legacy behavior first (guarantees 0.000e+00 drift on numbered recordings)
                paths = super().select(target, shape)
                if paths:
                    return paths
                # 2. Fallback for arbitrary filenames / non-contiguous numbering / explicit lists
                t_path = Path(target).resolve()
                idx = self._index_map.get(t_path)
                if idx is None or len(self._ordered_paths) < hb5.B5_WINDOW:
                    return ()
                offsets = range(hb5.B5_WINDOW)
                anchor_order = sorted(offsets, key=lambda off: (not 3 <= off <= 8, abs(off - 6), off))
                n = len(self._ordered_paths)
                for off in anchor_order:
                    start = idx - off
                    if start < 0 or start + hb5.B5_WINDOW > n:
                        continue
                    refs, _ = reference_offsets(offsets, off)
                    nearest = sorted(refs, key=lambda j: (abs(j - off), j))[: hb5.B5_REFERENCE_COUNT]
                    cand = tuple(self._ordered_paths[start + j] for j in sorted(nearest))
                    try:
                        if all(image_size(p) == shape[::-1] for p in cand):
                            return cand
                    except OSError:
                        continue
                return ()

        hb5.B5ReferenceSelector = StudioReferenceSelector

        OrigV4PGA = hb5.HoloResNetV4DualPGADetector
        OrigV4Raw = hb5.HoloResNetV4RawDetector
        OrigB5 = hb5.HoloResNetB5Detector
        OrigV5Phys = getattr(hb5, "HoloResNetV5PhysDetector", None)
        OrigOrthoPGA = getattr(hb5, "HoloResNetOrthoDualPGADetector", None)
        OrigCleanPod4 = getattr(hb5, "HoloResNetCleanPod4Detector", None)
        OrigPlanB = getattr(hb5, "HoloResNetPlanBDetector", None)

        def _make_gate_hook(slot_name: str):
            def _hook(_mod, _inp, output):
                try:
                    t = output.detach()
                    if t.ndim == 4:
                        t = t[0, 0]
                    arr = (t.float().clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().numpy()
                    registry._latest_diag[slot_name] = arr
                except Exception:
                    pass
            return _hook

        def _capture_bg_eff_s2(image_arr: np.ndarray, review_ctx: dict[str, Any] | None) -> None:
            try:
                import cv2
                from complex_physical_focus_v2 import build_clean_transmittance_v2
                bg_pod = review_ctx.get("bg_dn") if isinstance(review_ctx, dict) else None
                alpha_s2 = review_ctx.get("alpha_pod_s2") if isinstance(review_ctx, dict) else None
                _, bg_eff = build_clean_transmittance_v2(
                    image_arr,
                    bg_pod=bg_pod,
                    alpha_pod_s2=alpha_s2,
                    adaptive_dark=True,
                    return_bg_eff=True,
                )
                # Full-res WebP Q=90 preserves pixel-sharp static fringes (~115 KB < 120 KB/frame)
                # without 2x strided aliasing (which loses up to ~96 DN on laser dust fringes).
                bg_u8 = np.clip(np.rint(bg_eff), 0.0, 255.0).astype(np.uint8)
                ok, enc = cv2.imencode(".webp", bg_u8, [int(cv2.IMWRITE_WEBP_QUALITY), 90])
                if ok:
                    registry._latest_diag["bg_eff_webp"] = np.frombuffer(enc.tobytes(), dtype=np.uint8).copy()
                else:
                    registry._latest_diag["bg_eff_s2"] = bg_u8[::2, ::2].copy()
            except Exception:
                pass

        class WarmV4DualPGADetector(OrigV4PGA):
            def __init__(self, weights, device, group, magnification, images, context):
                key = ("v4_dual_pga", str(Path(weights).resolve()), str(device))

                def _load():
                    state = torch.load(weights, map_location="cpu", weights_only=True)
                    if (
                        state.get("arm") != "v4_dual_pga"
                        or state.get("bg_method") != "B1"
                        or state.get("step") != 400
                        or "ema" not in state
                    ):
                        raise ValueError("HoloResNet v4 Dual-PGA 需要 v4_dual_pga (B1) Step 400 EMA 权重。")
                    net = hb5.to_fast_v4(hb5.MultiMagPhysV4SlotAttnNet(state["seed"]), device).eval()
                    net.load_state_dict(state["ema"], strict=True)
                    # Attach zero-overhead read-only hooks for explainable diagnostics
                    net.phys_rel_static.register_forward_hook(_make_gate_hook("alpha_static"))
                    net.phys_rel_pod.register_forward_hook(_make_gate_hook("alpha_pod"))
                    return net, {"seed": state["seed"]}

                self.net, _ = registry._get_or_load_net(key, _load)
                self.device = device
                self.dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
                self.group = group
                self.mag = float(magnification)
                self.pitch = 20.0 / self.mag
                self.references = StudioReferenceSelector(images, context)
                self.last_focus_attn_map = None
                self.last_review_context = None

            def predict(self, path, image, check_stop, *, candidate_limit=hb5.B5_CANDIDATE_BUDGET):
                from core_cpp.accelerated_pipeline import FULLFRAME_SIZING_CTX
                FULLFRAME_SIZING_CTX.current_image_path = str(Path(path).resolve())
                FULLFRAME_SIZING_CTX.current_magnification = float(self.mag)
                registry.clear_latest_diagnostics()
                out = super().predict(path, image, check_stop, candidate_limit=candidate_limit)
                if self.last_focus_attn_map is not None:
                    arr = np.rint(np.clip(self.last_focus_attn_map, 0.0, 1.0) * 255.0).astype(np.uint8)
                    registry._latest_diag["focus_attn"] = arr
                _capture_bg_eff_s2(image, self.last_review_context)
                return out

        class WarmV4RawDetector(OrigV4Raw):
            def __init__(self, weights, device, group, magnification, images, context):
                self.use_bg = False
                self.arm_name = "v4_raw_only"
                self.last_focus_attn_map = None
                self.last_review_context = None
                key = ("v4_raw_only", str(Path(weights).resolve()), str(device))

                def _load():
                    state = torch.load(weights, map_location="cpu", weights_only=True)
                    if state.get("arm") != "v4_raw_only" or state.get("step") != 400 or "ema" not in state:
                        raise ValueError("HoloResNet v4 需要 v4_raw_only Step 400 EMA 权重。")
                    net = hb5.to_fast_v4(hb5.MultiMagPhysV4Net(state["seed"]), device).eval()
                    net.load_state_dict(state["ema"], strict=True)
                    return net, {"seed": state["seed"]}

                self.net, _ = registry._get_or_load_net(key, _load)
                self.device = device
                self.dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
                self.group = group
                self.mag = float(magnification)
                self.pitch = 20.0 / self.mag
                self.references = None

            def predict(self, path, image, check_stop, *, candidate_limit=hb5.B5_CANDIDATE_BUDGET):
                from core_cpp.accelerated_pipeline import FULLFRAME_SIZING_CTX
                FULLFRAME_SIZING_CTX.current_image_path = str(Path(path).resolve())
                FULLFRAME_SIZING_CTX.current_magnification = float(self.mag)
                registry.clear_latest_diagnostics()
                out = super().predict(path, image, check_stop, candidate_limit=candidate_limit)
                if self.last_focus_attn_map is not None:
                    arr = np.rint(np.clip(self.last_focus_attn_map, 0.0, 1.0) * 255.0).astype(np.uint8)
                    registry._latest_diag["focus_attn"] = arr
                _capture_bg_eff_s2(image, self.last_review_context)
                return out

        class WarmB5Detector(OrigB5):
            def __init__(self, weights, device, group, magnification, images, context):
                key = ("b5", str(Path(weights).resolve()), str(device))

                def _load():
                    state = torch.load(weights, map_location="cpu", weights_only=True)
                    if state.get("method") != "B5" or state.get("step") != 600 or "ema" not in state:
                        raise ValueError("HoloResNet 需要 B5 Step 600 EMA 权重。")
                    net = hb5.to_fast_device(hb5.MultiMagPhysDeformV3Net(state["seed"]), device).eval()
                    net.load_state_dict(state["ema"], strict=True)
                    return net, {"seed": state["seed"]}

                self.net, _ = registry._get_or_load_net(key, _load)
                self.device = device
                self.dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
                self.group = group
                self.mag = float(magnification)
                self.pitch = 20.0 / self.mag
                self.references = StudioReferenceSelector(images, context)

            def predict(self, path, image, check_stop, *, candidate_limit=hb5.B5_CANDIDATE_BUDGET):
                from core_cpp.accelerated_pipeline import FULLFRAME_SIZING_CTX
                FULLFRAME_SIZING_CTX.current_image_path = str(Path(path).resolve())
                FULLFRAME_SIZING_CTX.current_magnification = float(self.mag)
                registry.clear_latest_diagnostics()
                return super().predict(path, image, check_stop, candidate_limit=candidate_limit)

        hb5.HoloResNetV4DualPGADetector = WarmV4DualPGADetector
        hb5.HoloResNetV4RawDetector = WarmV4RawDetector
        hb5.HoloResNetB5Detector = WarmB5Detector

        if OrigV5Phys is not None:
            class WarmV5PhysDetector(OrigV5Phys):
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
                    key = ("v5_phys", str(Path(weights).resolve()), str(device))

                    def _load():
                        state = torch.load(weights, map_location="cpu", weights_only=True)
                        if state.get("version") != "multimag_phys_v5" or "ema" not in state:
                            raise ValueError("HoloResNet v5 需要 multimag_phys_v5 EMA 权重。")
                        net = hb5.to_fast_v4(hb5.MultiMagPhysV5Net(state.get("seed", 20261227)), device).eval()
                        net.load_state_dict(state["ema"], strict=True)
                        net.phys_rel_static.register_forward_hook(_make_gate_hook("alpha_static"))
                        net.phys_rel_pod.register_forward_hook(_make_gate_hook("alpha_pod"))
                        return net, {"seed": state.get("seed", 20261227), "step": state.get("step", 100)}

                    self.net, _ = registry._get_or_load_net(key, _load)
                    self.device = device
                    self.dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
                    self.group = group
                    self.mag = float(magnification)
                    self.pitch = 20.0 / self.mag
                    self.references = StudioReferenceSelector(images, context)
                    raw_bm = str(v5_band_mode or "auto").strip().lower()
                    self.band_mode = "full100" if raw_bm == "auto" else raw_bm
                    self.z_min_mm = float(v5_z_min_mm)
                    self.z_max_mm = float(v5_z_max_mm)
                    self.last_focus_attn_map = None
                    self.last_review_context = None

                def predict(self, path, image, check_stop, *, candidate_limit=hb5.B5_CANDIDATE_BUDGET):
                    from core_cpp.accelerated_pipeline import FULLFRAME_SIZING_CTX
                    FULLFRAME_SIZING_CTX.current_image_path = str(Path(path).resolve())
                    FULLFRAME_SIZING_CTX.current_magnification = float(self.mag)
                    registry.clear_latest_diagnostics()
                    out = super().predict(path, image, check_stop, candidate_limit=candidate_limit)
                    if self.last_focus_attn_map is not None:
                        arr = np.rint(np.clip(self.last_focus_attn_map, 0.0, 1.0) * 255.0).astype(np.uint8)
                        registry._latest_diag["focus_attn"] = arr
                    _capture_bg_eff_s2(image, self.last_review_context)
                    return out

            hb5.HoloResNetV5PhysDetector = WarmV5PhysDetector

        if OrigOrthoPGA is not None:
            class WarmOrthoDualPGADetector(OrigOrthoPGA):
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
                    key = ("ortho_dual_pga", str(Path(weights).resolve()), str(device))

                    def _load():
                        state = torch.load(weights, map_location="cpu", weights_only=True)
                        if state.get("arm") != "ortho_dual_pga" or state.get("step") != 400 or "ema" not in state:
                            raise ValueError("Ortho-Dual-PGA 需要 TRAIN-009 ortho_dual_pga Step 400 EMA 权重。")
                        net = hb5.to_fast_v4(
                            hb5.MultiMagPhysV5OrthoNet(seed=hb5.TRAIN009_SEED, use_level2_cross_slot=True), device
                        ).eval()
                        net.load_state_dict(state["ema"], strict=True)
                        net.phys_rel_static.register_forward_hook(_make_gate_hook("alpha_static"))
                        net.phys_rel_pod.register_forward_hook(_make_gate_hook("alpha_pod"))
                        return net, {"seed": hb5.TRAIN009_SEED, "step": state.get("step", 400)}

                    self.net, _ = registry._get_or_load_net(key, _load)
                    self._init_common(
                        device, group, magnification, images, context,
                        v5_band_mode=v5_band_mode, v5_z_min_mm=v5_z_min_mm, v5_z_max_mm=v5_z_max_mm,
                        enable_schlieren_gate=enable_schlieren_gate, force_native_proxy=force_native_proxy,
                    )
                    self.references = StudioReferenceSelector(images, context)

                def predict(self, path, image, check_stop, *, candidate_limit=hb5.B5_CANDIDATE_BUDGET, subrange_margin_mm: float = 0.0):
                    from core_cpp.accelerated_pipeline import FULLFRAME_SIZING_CTX
                    FULLFRAME_SIZING_CTX.current_image_path = str(Path(path).resolve())
                    FULLFRAME_SIZING_CTX.current_magnification = float(self.mag)
                    registry.clear_latest_diagnostics()
                    out = super().predict(
                        path, image, check_stop,
                        candidate_limit=candidate_limit, subrange_margin_mm=subrange_margin_mm,
                    )
                    if self.last_focus_attn_map is not None:
                        arr = np.rint(np.clip(self.last_focus_attn_map, 0.0, 1.0) * 255.0).astype(np.uint8)
                        registry._latest_diag["focus_attn"] = arr
                    if self.last_slot_weights_maps:
                        for sw_k, sw_arr in self.last_slot_weights_maps.items():
                            registry._latest_diag[sw_k] = sw_arr
                    _capture_bg_eff_s2(image, self.last_review_context)
                    return out

            hb5.HoloResNetOrthoDualPGADetector = WarmOrthoDualPGADetector

        if OrigCleanPod4 is not None:
            class WarmCleanPod4Detector(OrigCleanPod4):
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
                    key = ("clean_pod4", str(Path(weights).resolve()), str(device))

                    def _load():
                        state = torch.load(weights, map_location="cpu", weights_only=True)
                        if state.get("arm") != "clean_pod4" or state.get("step") != 400 or "ema" not in state:
                            raise ValueError("Clean-LogPOD4 需要 TRAIN-009 clean_pod4 Step 400 EMA 权重。")
                        net = hb5.to_fast_v4(
                            hb5.MultiMagPhysV5Net(seed=hb5.TRAIN009_SEED, use_level2_cross_slot=False), device
                        ).eval()
                        net.load_state_dict(state["ema"], strict=True)
                        return net, {"seed": hb5.TRAIN009_SEED, "step": state.get("step", 400)}

                    self.net, _ = registry._get_or_load_net(key, _load)
                    self._init_common(
                        device, group, magnification, images, context,
                        v5_band_mode=v5_band_mode, v5_z_min_mm=v5_z_min_mm, v5_z_max_mm=v5_z_max_mm,
                        enable_schlieren_gate=enable_schlieren_gate, force_native_proxy=force_native_proxy,
                    )
                    self.references = StudioReferenceSelector(images, context)

                def predict(self, path, image, check_stop, *, candidate_limit=hb5.B5_CANDIDATE_BUDGET, subrange_margin_mm: float = 0.0):
                    from core_cpp.accelerated_pipeline import FULLFRAME_SIZING_CTX
                    FULLFRAME_SIZING_CTX.current_image_path = str(Path(path).resolve())
                    FULLFRAME_SIZING_CTX.current_magnification = float(self.mag)
                    registry.clear_latest_diagnostics()
                    out = super().predict(
                        path, image, check_stop,
                        candidate_limit=candidate_limit, subrange_margin_mm=subrange_margin_mm,
                    )
                    if self.last_focus_attn_map is not None:
                        arr = np.rint(np.clip(self.last_focus_attn_map, 0.0, 1.0) * 255.0).astype(np.uint8)
                        registry._latest_diag["focus_attn"] = arr
                    if isinstance(self.last_review_context, dict) and self.last_review_context.get("alpha_pod_s2") is not None:
                        a_arr = np.clip(self.last_review_context["alpha_pod_s2"], 0.0, 1.0)
                        registry._latest_diag["alpha_pod"] = np.rint(a_arr * 255.0).astype(np.uint8)
                    if self.last_slot_weights_maps:
                        for sw_k, sw_arr in self.last_slot_weights_maps.items():
                            registry._latest_diag[sw_k] = sw_arr
                    _capture_bg_eff_s2(image, self.last_review_context)
                    return out

            hb5.HoloResNetCleanPod4Detector = WarmCleanPod4Detector

        if OrigPlanB is not None:
            class WarmPlanBDetector(OrigPlanB):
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
                    key = ("planb", str(Path(weights).resolve()), str(device))

                    def _load():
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
                            raise ValueError(f"Plan B 需要 TRAIN-010 Step 400 EMA + mixer_ema 权重，收到 arm={arm!r}")
                        net = hb5.to_fast_v4(
                            hb5.MultiMagPhysV5Net(seed=hb5.TRAIN010_SEED, use_level2_cross_slot=False), device
                        ).eval()
                        net.load_state_dict(state["ema"], strict=True)
                        mixer = hb5.PhysSubspaceMixer2D(
                            n_modes=6, rank_coarse=4, hidden=24, mode=mixer_mode
                        ).to(device).eval()
                        mixer.load_state_dict(state["mixer_ema"], strict=True)
                        return net, {
                            "mixer": mixer,
                            "arm": arm,
                            "mixer_mode": mixer_mode,
                            "seed": hb5.TRAIN010_SEED,
                            "step": state.get("step", 400),
                        }

                    self.net, meta = registry._get_or_load_net(key, _load)
                    self.mixer = meta["mixer"]
                    self.arm_name = meta["arm"]
                    self.mixer_mode = meta["mixer_mode"]
                    self._init_common(
                        device, group, magnification, images, context,
                        v5_band_mode=v5_band_mode, v5_z_min_mm=v5_z_min_mm, v5_z_max_mm=v5_z_max_mm,
                        enable_schlieren_gate=enable_schlieren_gate, force_native_proxy=force_native_proxy,
                    )
                    self.references = StudioReferenceSelector(images, context)

                def predict(self, path, image, check_stop, *, candidate_limit=hb5.B5_CANDIDATE_BUDGET, subrange_margin_mm: float = 0.0):
                    from core_cpp.accelerated_pipeline import FULLFRAME_SIZING_CTX
                    FULLFRAME_SIZING_CTX.current_image_path = str(Path(path).resolve())
                    FULLFRAME_SIZING_CTX.current_magnification = float(self.mag)
                    registry.clear_latest_diagnostics()
                    out = super().predict(
                        path, image, check_stop,
                        candidate_limit=candidate_limit, subrange_margin_mm=subrange_margin_mm,
                    )
                    if self.last_focus_attn_map is not None:
                        arr = np.rint(np.clip(self.last_focus_attn_map, 0.0, 1.0) * 255.0).astype(np.uint8)
                        registry._latest_diag["focus_attn"] = arr
                    if self.last_slot_weights_maps:
                        for dm_k, dm_arr in self.last_slot_weights_maps.items():
                            registry._latest_diag[dm_k] = dm_arr
                    _capture_bg_eff_s2(image, self.last_review_context)
                    return out

            hb5.HoloResNetPlanBDetector = WarmPlanBDetector


WARM_REGISTRY = WarmModelRegistry()


def build_worker_job_payload(req_dict: dict[str, Any], *, images_override: list[str] | None = None) -> dict[str, Any]:
    """Translate Studio `JobCreateRequest` dict into frozen `pod_attention_worker.run_hybrid` schema."""
    images = list(images_override) if images_override is not None else list(req_dict["images"])
    all_images = list(req_dict["images"])
    extra_ctx = list(req_dict.get("temporal_context") or [])
    # Always pass full original sequence as temporal_context during partial resume so 9-ref window stays exact!
    merged_ctx = list(dict.fromkeys([*extra_ctx, *all_images]))

    pf = req_dict.get("physical_focus") or {"mode": "learned"}
    pm = req_dict.get("particle_merge") or {"enabled": True}
    af = req_dict.get("all_focus") or {"direction": 1}

    payload: dict[str, Any] = {
        "method": "depth_reconstruction_hybrid",
        "task": "focus",
        "pipeline": req_dict["pipeline"],
        "optics": req_dict["optics"],
        "optical_magnification": req_dict.get("optical_magnification"),
        "lens_calibration": req_dict.get("lens_calibration"),
        "images": images,
        "temporal_context": merged_ctx,
        "substrate_mode": req_dict.get("substrate_mode", "auto"),
        "candidate_cap": int(req_dict.get("max_particles_per_frame", 350)),
        "max_particles_per_frame": int(req_dict.get("max_particles_per_frame", 350)),
        "b5_score_threshold": req_dict.get("b5_score_threshold"),
        "physical_focus": pf,
        "particle_merge": pm,
        "all_focus": af,
        "complex_physical_focus": bool(req_dict.get("complex_physical_focus", True)),
        "morph_contour_sizing": bool(req_dict.get("morph_contour_sizing", True)),
        "large_particle_soot_review": req_dict.get("large_particle_soot_review", True),
        "v5_band_mode": resolve_effective_band_mode(req_dict["pipeline"], req_dict.get("v5_band_mode", "auto")),
        "v5_z_min_mm": float(req_dict.get("v5_z_min_mm", 0.0)),
        "v5_z_max_mm": float(req_dict.get("v5_z_max_mm", 100.0)),
        "storage_profile": str(req_dict.get("storage_profile", "full") or "full"),
        # v5_phys / v4_dual_pga / v4_raw_only / b5 perform their own built-in POD+PGA background modeling
        # and never consume legacy CF2/CF3 NeuralFlameBackground; disable to avoid unused legacy
        # checkpoint loading and keep runtime_bundle 100% self-contained across CF2/CF3/CF4/CF5.
        "neural_flame_pod": False,
        "gpu_device": int(req_dict.get("gpu_device", 0)),
    }
    if req_dict.get("mask_reference"):
        payload["mask_reference"] = req_dict["mask_reference"]
    if req_dict.get("substrate_threshold") is not None:
        payload["substrate_threshold"] = int(req_dict["substrate_threshold"])
    if req_dict.get("substrate_mask_file"):
        payload["substrate_mask_file"] = req_dict["substrate_mask_file"]
    if req_dict.get("substrate_reference_file"):
        payload["substrate_reference_file"] = req_dict["substrate_reference_file"]
    return payload


def _read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, Any]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    return fields, rows


def _write_csv_rows(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def _save_diagnostics_npz(frame_dir: Path, maps: dict[str, np.ndarray]) -> list[str]:
    if not maps:
        return []
    npz_path = frame_dir / "diagnostics.npz"
    tmp_path = frame_dir / "diagnostics.tmp.npz"
    np.savez_compressed(tmp_path, **maps)
    tmp_path.replace(npz_path)
    return sorted(maps.keys())


def _parse_frame_dir_record(
    job_id: str,
    frame_index: int,
    frame_dir: Path,
    *,
    avail_diag_override: list[str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    summary_path = frame_dir / "summary.json"
    csv_path = frame_dir / "focused_particle_measurements.csv"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    _fields, rows = _read_csv_rows(csv_path) if csv_path.is_file() else ([], [])

    diag_path = frame_dir / "diagnostics.npz"
    if avail_diag_override is not None:
        avail_diag = sorted(list(avail_diag_override))
        has_diag = len(avail_diag) > 0
    else:
        avail_diag = []
        has_diag = diag_path.is_file()
        if has_diag:
            with np.load(diag_path) as data:
                avail_diag = sorted(list(data.files))

    src = str(summary.get("source_image") or "")
    frame_meta = {
        "job_id": job_id,
        "frame_index": int(frame_index),
        "source_image": src,
        "frame_name": Path(src).name if src else frame_dir.name,
        "frame_dir": str(frame_dir),
        "particle_count": int(summary.get("particle_count", len(rows))),
        "sized_particle_count": int(summary.get("sized_particle_count", 0)),
        "d10_um": summary.get("d10_um"),
        "d50_um": summary.get("d50_um"),
        "d90_um": summary.get("d90_um"),
        "mean_diameter_um": summary.get("mean_diameter_um"),
        "min_z_mm": summary.get("min_z_mm"),
        "max_z_mm": summary.get("max_z_mm"),
        "coarse_ms": summary.get("coarse_ms"),
        "temporal_state": summary.get("temporal_state"),
        "has_all_focus": (frame_dir / "ALL_FOCUS.png").is_file()
        or (frame_dir / "ALL_FOCUS_clean.jpg").is_file()
        or (frame_dir / "ALL_FOCUS_clean.png").is_file(),
        "has_all_focus_clean": (frame_dir / "ALL_FOCUS_clean.png").is_file()
        or (frame_dir / "ALL_FOCUS_clean.jpg").is_file()
        or (frame_dir / "ALL_FOCUS_clean.webp").is_file(),
        "has_diagnostics": has_diag,
        "available_diagnostics": avail_diag,
    }
    return frame_meta, rows


_FRAME_SAVED_RE = re.compile(r"帧\s+(\d+)/(\d+)\s*·\s*已保存")


def detect_completed_frames(output_dir: Path, images: list[str]) -> dict[int, Path]:
    """Return mapping of 1-based global frame_index -> completed frame_dir for checkpoint resume."""
    frames_root = output_dir / "frames"
    if not frames_root.is_dir():
        return {}
    completed: dict[int, Path] = {}
    for idx, img in enumerate(images, 1):
        stem = Path(img).stem
        cand = frames_root / f"{idx:05d}_{stem}"
        if (
            cand.is_dir()
            and (cand / "summary.json").is_file()
            and ((cand / "focused_particle_measurements.csv").is_file() or (cand / ".compacted").is_file())
        ):
            completed[idx] = cand
    return completed


def execute_studio_job(
    *,
    job_id: str,
    req_dict: dict[str, Any],
    output_dir: Path,
    on_progress: Callable[[float, str, int, int], None],
    on_frame_saved: Callable[[dict[str, Any], list[dict[str, Any]]], None],
    has_checkpoint: Callable[[int], bool],
    check_control: Callable[[], None],
) -> dict[str, Any]:
    """Run (or resume) a Studio batch job with warm models, C++/CUDA acceleration & diagnostics."""
    worker_mod = WARM_REGISTRY.ensure_initialized()
    from core_cpp.accelerated_pipeline import FULLFRAME_SIZING_CTX
    output_dir.mkdir(parents=True, exist_ok=True)

    FULLFRAME_SIZING_CTX.enabled = bool(req_dict.get("high_fidelity_sizing", True))
    FULLFRAME_SIZING_CTX.direction = int((req_dict.get("all_focus") or {}).get("direction", 1))
    FULLFRAME_SIZING_CTX.gpu_device = int(req_dict.get("gpu_device", 0))
    FULLFRAME_SIZING_CTX.clear_cache()

    all_images = [str(Path(p).resolve()) for p in req_dict["images"]]
    total_frames = len(all_images)
    save_diag = bool(req_dict.get("save_diagnostics", True))
    storage_profile = str(req_dict.get("storage_profile", "full") or "full")
    key_frame_indices = {1, max(1, (total_frames + 1) // 2), max(1, total_frames)}
    from backend.batch_suite import apply_storage_profile_to_frame

    completed_map: dict[int, Path] = {}
    for fidx, path in detect_completed_frames(output_dir, all_images).items():
        if has_checkpoint(fidx):
            completed_map[fidx] = path
        elif (path / "focused_particle_measurements.csv").is_file():
            fmeta, frows = _parse_frame_dir_record(job_id, fidx, path)
            on_frame_saved(fmeta, frows)
            completed_map[fidx] = path
    pending_indices = [i for i in range(1, total_frames + 1) if i not in completed_map]

    # Case A: All frames already completed (e.g., interrupted right before final summary)
    if not pending_indices:
        summary_path = output_dir / "hybrid_summary.json"
        return json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}

    # Case B: Fresh run (0 completed frames) — invoke `run_hybrid` directly into `output_dir`
    if not completed_map:
        payload = build_worker_job_payload(req_dict)
        (output_dir / "job.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

        frames_root = output_dir / "frames"
        ingested: set[int] = set()
        t_start = time.perf_counter()
        diag_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="diag_io")
        diag_futures: list[Future] = []

        def _progress(pct: float, msg: str) -> None:
            m = _FRAME_SAVED_RE.search(msg)
            if m:
                fidx = int(m.group(1))
                if fidx not in ingested and 1 <= fidx <= total_frames:
                    stem = Path(all_images[fidx - 1]).stem
                    fdir = frames_root / f"{fidx:05d}_{stem}"
                    if fdir.is_dir():
                        is_kf = fidx in key_frame_indices
                        avail_override: list[str] | None = None
                        if save_diag and (storage_profile != "compact" or is_kf):
                            maps = WARM_REGISTRY.snapshot_diagnostics()
                            if maps:
                                avail_override = sorted(maps.keys())
                                diag_futures.append(diag_pool.submit(_save_diagnostics_npz, fdir, maps))
                        if storage_profile != "full":
                            apply_storage_profile_to_frame(
                                fdir, storage_profile, is_keyframe=is_kf, remove_frame_csv=False
                            )
                        fmeta, frows = _parse_frame_dir_record(
                            job_id, fidx, fdir, avail_diag_override=avail_override
                        )
                        ingested.add(fidx)
                        on_frame_saved(fmeta, frows)
            on_progress(float(pct), msg, len(ingested), total_frames)

        try:
            summary = worker_mod.run_hybrid(payload, output_dir, _progress, check_control)
        finally:
            for fut in diag_futures:
                fut.result()
            diag_pool.shutdown(wait=True)

        # Ensure any remaining frames not caught by regex are ingested
        for fidx in range(1, total_frames + 1):
            if fidx not in ingested:
                stem = Path(all_images[fidx - 1]).stem
                fdir = frames_root / f"{fidx:05d}_{stem}"
                if fdir.is_dir():
                    fmeta, frows = _parse_frame_dir_record(job_id, fidx, fdir)
                    ingested.add(fidx)
                    on_frame_saved(fmeta, frows)

        summary["studio_wall_seconds"] = time.perf_counter() - t_start
        return summary

    # Case C: Checkpoint Resume — run only missing frames in a staging dir, then merge atomically
    stage_dir = output_dir / f".resume_stage_{int(time.time() * 1000)}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    frames_root = output_dir / "frames"
    frames_root.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    try:
        pending_images = [all_images[i - 1] for i in pending_indices]
        payload = build_worker_job_payload(req_dict, images_override=pending_images)
        stage_frames_root = stage_dir / "frames"
        already_done = len(completed_map)
        done_now: set[int] = set()

        def _stage_progress(pct: float, msg: str) -> None:
            m = _FRAME_SAVED_RE.search(msg)
            if m:
                local_idx = int(m.group(1))
                if 1 <= local_idx <= len(pending_indices) and local_idx not in done_now:
                    global_idx = pending_indices[local_idx - 1]
                    stem = Path(all_images[global_idx - 1]).stem
                    src_dir = stage_frames_root / f"{local_idx:05d}_{stem}"
                    dst_dir = frames_root / f"{global_idx:05d}_{stem}"
                    if src_dir.is_dir():
                        is_kf = global_idx in key_frame_indices
                        if save_diag and (storage_profile != "compact" or is_kf):
                            maps = WARM_REGISTRY.snapshot_diagnostics()
                            _save_diagnostics_npz(src_dir, maps)
                        if storage_profile != "full":
                            apply_storage_profile_to_frame(
                                src_dir, storage_profile, is_keyframe=is_kf, remove_frame_csv=False
                            )
                        _rewrite_frame_index(src_dir, global_idx)
                        if dst_dir.exists():
                            shutil.rmtree(dst_dir)
                        shutil.move(str(src_dir), str(dst_dir))
                        done_now.add(local_idx)
                        fmeta, frows = _parse_frame_dir_record(job_id, global_idx, dst_dir)
                        on_frame_saved(fmeta, frows)
            overall_done = already_done + len(done_now)
            overall_pct = 100.0 * (already_done + (pct / 100.0) * len(pending_indices)) / max(total_frames, 1)
            on_progress(overall_pct, f"[续传] {msg}", overall_done, total_frames)

        stage_summary = worker_mod.run_hybrid(payload, stage_dir, _stage_progress, check_control)

        # Move any unmoved frame dirs
        for local_idx, global_idx in enumerate(pending_indices, 1):
            if local_idx not in done_now:
                stem = Path(all_images[global_idx - 1]).stem
                src_dir = stage_frames_root / f"{local_idx:05d}_{stem}"
                dst_dir = frames_root / f"{global_idx:05d}_{stem}"
                if src_dir.is_dir():
                    _rewrite_frame_index(src_dir, global_idx)
                    if dst_dir.exists():
                        shutil.rmtree(dst_dir)
                    shutil.move(str(src_dir), str(dst_dir))
                    fmeta, frows = _parse_frame_dir_record(job_id, global_idx, dst_dir)
                    on_frame_saved(fmeta, frows)

        # Preserve run_manifest.json if absent in root
        if not (output_dir / "run_manifest.json").is_file() and (stage_dir / "run_manifest.json").is_file():
            shutil.copy2(stage_dir / "run_manifest.json", output_dir / "run_manifest.json")

        stage_summary["resumed"] = True
        stage_summary["resumed_frames"] = len(pending_indices)
        stage_summary["studio_wall_seconds"] = time.perf_counter() - t_start
        return stage_summary
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


def _rewrite_frame_index(frame_dir: Path, global_idx: int) -> None:
    """Fix `frame_index` inside a staged frame's CSV & summary.json before moving to final slot."""
    csv_path = frame_dir / "focused_particle_measurements.csv"
    if csv_path.is_file():
        fields, rows = _read_csv_rows(csv_path)
        for r in rows:
            r["frame_index"] = str(global_idx)
        if fields:
            _write_csv_rows(csv_path, fields, rows)
    sum_path = frame_dir / "summary.json"
    if sum_path.is_file():
        data = json.loads(sum_path.read_text(encoding="utf-8"))
        data["frame_index"] = int(global_idx)
        sum_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
