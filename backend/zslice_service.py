"""Millisecond on-demand GPU z-slice reconstruction, explainable maps, and particle focus-curve service."""

from __future__ import annotations

import base64
from collections import OrderedDict
import io
import math
from pathlib import Path
import threading
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image

from backend.config import ZSLICE_CACHE_MAX_ITEMS, focus_status_label
from backend.inference_engine import WARM_REGISTRY


_COLORMAPS = {
    "inferno": cv2.COLORMAP_INFERNO,
    "viridis": cv2.COLORMAP_VIRIDIS,
    "turbo": cv2.COLORMAP_TURBO,
    "magma": cv2.COLORMAP_MAGMA,
    "plasma": cv2.COLORMAP_PLASMA,
    "jet": cv2.COLORMAP_JET,
}


class _CachedReconstructor:
    __slots__ = ("recon", "raw_gray", "height", "width", "pitch_um", "magnification", "created_at")

    def __init__(self, recon: Any, raw_gray: np.ndarray, pitch_um: float, magnification: float):
        self.recon = recon
        self.raw_gray = raw_gray
        self.height, self.width = raw_gray.shape[:2]
        self.pitch_um = float(pitch_um)
        self.magnification = float(magnification)
        self.created_at = time.time()


class _CachedComplexASM:
    __slots__ = (
        "asm",
        "bg_eff",
        "raw_gray",
        "height",
        "width",
        "pitch_um",
        "magnification",
        "has_bg_eff_s2",
        "created_at",
    )

    def __init__(
        self,
        asm: Any,
        bg_eff: np.ndarray,
        raw_gray: np.ndarray,
        pitch_um: float,
        magnification: float,
        *,
        has_bg_eff_s2: bool = False,
    ):
        self.asm = asm
        self.bg_eff = bg_eff
        self.raw_gray = raw_gray
        self.height, self.width = raw_gray.shape[:2]
        self.pitch_um = float(pitch_um)
        self.magnification = float(magnification)
        self.has_bg_eff_s2 = bool(has_bg_eff_s2)
        self.created_at = time.time()


class ZSliceService:
    """LRU GPU Fourier-spectrum cache powering <80 ms z-slider streaming and ALGO-004 v2 / ALGO-005 focus curves."""

    def __init__(self, max_items: int = ZSLICE_CACHE_MAX_ITEMS):
        self._max_items = max(1, int(max_items))
        self._complex_max_items = max(1, min(4, int(max_items)))
        self._lock = threading.RLock()
        self._cache: OrderedDict[tuple[str, float, int], _CachedReconstructor] = OrderedDict()
        self._complex_cache: OrderedDict[tuple[str, str, float, int], _CachedComplexASM] = OrderedDict()

    def cache_size(self) -> int:
        with self._lock:
            return len(self._cache) + len(self._complex_cache)

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()
            self._complex_cache.clear()
        try:
            import cupy as cp
            cp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _get_complex_entry(
        self,
        image_path: Path,
        magnification: float,
        *,
        frame_dir: Path | None = None,
        gpu_device: int = 0,
    ) -> _CachedComplexASM:
        WARM_REGISTRY.ensure_initialized()
        fdir_key = str(Path(frame_dir).resolve()) if frame_dir is not None else ""
        key = (str(image_path.resolve()), fdir_key, round(float(magnification), 6), int(gpu_device))
        with self._lock:
            entry = self._complex_cache.get(key)
            if entry is not None:
                self._complex_cache.move_to_end(key)
                return entry

        import torch
        from complex_physical_focus_v2p1 import FullFrameComplexASM, build_clean_transmittance_v2
        from pod_attention_inference import read_gray

        raw_gray = read_gray(image_path)
        h, w = raw_gray.shape[:2]
        pitch_um = 20.0 / float(magnification)

        bg_pod_full: np.ndarray | None = None
        alpha_ones_s2: np.ndarray | None = None
        has_bg_eff_s2 = False
        if frame_dir is not None:
            npz_path = Path(frame_dir) / "diagnostics.npz"
            if npz_path.is_file():
                try:
                    with np.load(npz_path) as data:
                        if "bg_eff_webp" in data.files:
                            dec = cv2.imdecode(np.asarray(data["bg_eff_webp"], dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
                            if dec is not None:
                                bg_pod_full = dec.astype(np.float32)
                                if bg_pod_full.shape != (h, w):
                                    bg_pod_full = cv2.resize(bg_pod_full, (w, h), interpolation=cv2.INTER_LINEAR)
                                alpha_ones_s2 = np.ones((max(1, h // 2), max(1, w // 2)), dtype=np.float32)
                                has_bg_eff_s2 = True
                        elif "bg_eff_s2" in data.files:
                            raw_bg = data["bg_eff_s2"]
                            if raw_bg.ndim == 1:
                                dec = cv2.imdecode(np.asarray(raw_bg, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
                                bg_pod_full = dec.astype(np.float32) if dec is not None else None
                            else:
                                bg_pod_full = raw_bg.astype(np.float32)
                            if bg_pod_full is not None:
                                if bg_pod_full.shape != (h, w):
                                    bg_pod_full = cv2.resize(bg_pod_full, (w, h), interpolation=cv2.INTER_LINEAR)
                                # bg_eff is already blended; pass all-ones alpha so build_clean_transmittance_v2
                                # does not blend a second time with env_raw.
                                alpha_ones_s2 = np.ones((max(1, h // 2), max(1, w // 2)), dtype=np.float32)
                                has_bg_eff_s2 = True
                except Exception:
                    bg_pod_full = None
                    alpha_ones_s2 = None
                    has_bg_eff_s2 = False

        i_clean, bg_eff = build_clean_transmittance_v2(
            raw_gray,
            bg_pod=bg_pod_full,
            alpha_pod_s2=alpha_ones_s2,
            adaptive_dark=True,
            return_bg_eff=True,
        )
        device = torch.device(f"cuda:{int(gpu_device)}" if torch.cuda.is_available() else "cpu")
        asm = FullFrameComplexASM(i_clean, pitch_um, device)
        entry = _CachedComplexASM(
            asm, bg_eff, raw_gray, pitch_um, float(magnification), has_bg_eff_s2=has_bg_eff_s2
        )

        with self._lock:
            self._complex_cache[key] = entry
            self._complex_cache.move_to_end(key)
            while len(self._complex_cache) > self._complex_max_items:
                self._complex_cache.popitem(last=False)
        return entry

    @staticmethod
    def _build_neighbors_array(frame_particles: list[dict[str, Any]] | None) -> np.ndarray | None:
        if not frame_particles:
            return None
        rows: list[tuple[float, float, float, float, float]] = []
        for p in frame_particles:
            if p.get("review_status") == "deleted":
                continue
            zc = p.get("coarse_z_mm")
            if zc is None:
                zc = p.get("reconstruction_z_mm")
            if zc is None:
                continue
            cx = (
                float(p["detection_x_px"])
                if p.get("detection_x_px") is not None
                else 0.5 * (float(p["box_left_px"]) + float(p["box_right_px"]))
            )
            cy = (
                float(p["detection_row_px_from_top"])
                if p.get("detection_row_px_from_top") is not None
                else 0.5 * (float(p["box_top_px"]) + float(p["box_bottom_px"]))
            )
            bw = max(4.0, float(p["box_right_px"]) - float(p["box_left_px"]))
            bh = max(4.0, float(p["box_bottom_px"]) - float(p["box_top_px"]))
            dp_nb = (
                float(p["prior_diameter_px"])
                if p.get("prior_diameter_px") is not None and float(p["prior_diameter_px"]) >= 3.5
                else max(bw, bh)
            )
            rows.append((cx, cy, float(zc), float(p.get("confidence") or 0.0), dp_nb))
        if not rows:
            return None
        return np.asarray(rows, dtype=np.float64)

    @staticmethod
    def _build_uniform_z_grid(z_anchor: float, lo: float, hi: float, step: float) -> np.ndarray:
        if hi <= lo + 1e-9:
            return np.array([round(float(lo), 5)], dtype=np.float64)
        k_lo = int(math.floor((lo - z_anchor) / step))
        k_hi = int(math.ceil((hi - z_anchor) / step))
        grid = z_anchor + np.arange(k_lo, k_hi + 1, dtype=np.float64) * step
        grid = grid[(grid >= lo - 1e-6) & (grid <= hi + 1e-6)]
        if grid.size < 3:
            n_pts = max(3, int(round((hi - lo) / step)) + 1)
            grid = np.linspace(lo, hi, n_pts, dtype=np.float64)
        return np.round(np.clip(grid, lo, hi), 5)

    @staticmethod
    def _load_frame_attention_map(frame_dir: Path | None, h: int, w: int) -> np.ndarray:
        if frame_dir is not None:
            npz_path = Path(frame_dir) / "diagnostics.npz"
            if npz_path.is_file():
                try:
                    with np.load(npz_path) as data:
                        if "focus_attn" in data.files:
                            arr = data["focus_attn"].astype(np.float32) / 255.0
                            if arr.shape != (h, w):
                                arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_LINEAR)
                            return np.clip(arr, 0.0, 1.0)
                except Exception:
                    pass
        return np.ones((h, w), dtype=np.float32)

    @staticmethod
    def _crop_attn_padded(attn_full: np.ndarray, cx: int, cy: int, rad: int) -> np.ndarray:
        h, w = attn_full.shape
        side = 2 * rad
        out = np.zeros((side, side), dtype=np.float32)
        y0, x0 = cy - rad, cx - rad
        sy0, sx0 = max(0, y0), max(0, x0)
        sy1, sx1 = min(h, y0 + side), min(w, x0 + side)
        if sy1 > sy0 and sx1 > sx0:
            out[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = attn_full[sy0:sy1, sx0:sx1]
        return out

    @staticmethod
    def _size_complex_particle(
        f_hw: Any,
        attn_full: np.ndarray,
        cx: float,
        cy: float,
        seed_span_px: float,
        pitch: float,
    ) -> dict[str, Any] | None:
        import core_cpp
        from morph_contour_sizing_v2 import segment_particle_complex_morph

        re_host = f_hw.real.detach().cpu().numpy()
        im_host = f_hw.imag.detach().cpu().numpy()
        int_host = (re_host * re_host + im_host * im_host).astype(np.float32)
        h, w = int_host.shape

        contour = None
        try:
            c_dict, _ = segment_particle_complex_morph(
                int_host,
                re_host,
                im_host,
                attn_full,
                float(cx),
                float(cy),
                float(max(4.0, seed_span_px)),
                float(pitch),
                [],
                include_bbox=True,
                focus_accepted=True,
                return_review_body=False,
                enable_ws_guard=True,
            )
            if c_dict is not None:
                contour = c_dict
        except Exception:
            contour = None

        if contour is None:
            half_crop = int(max(64, min(256, round(max(seed_span_px, 6.0) * 2.2))))
            x0 = max(0, int(round(cx)) - half_crop)
            y0 = max(0, int(round(cy)) - half_crop)
            x1 = min(w, int(round(cx)) + half_crop)
            y1 = min(h, int(round(cy)) + half_crop)
            patch = np.ascontiguousarray(int_host[y0:y1, x0:x1], dtype=np.float32)
            contour = core_cpp.contour_metrics(
                patch,
                (int(round(cx - x0)), int(round(cy - y0))),
                (x0, y0),
                (h, w),
                float(max(seed_span_px, 4.0)),
                float(pitch),
                adaptive=True,
                include_bbox=True,
            )
        return contour

    def _get_entry(self, image_path: Path, magnification: float, gpu_device: int = 0) -> _CachedReconstructor:
        WARM_REGISTRY.ensure_initialized()
        key = (str(image_path.resolve()), round(float(magnification), 6), int(gpu_device))
        with self._lock:
            entry = self._cache.get(key)
            if entry is not None:
                self._cache.move_to_end(key)
                return entry

        # Build outside cache lock so other reads are not blocked, then insert
        from hybrid_physical_focus import make_reconstructor
        from pod_attention_inference import read_gray

        raw_gray = read_gray(image_path)
        recon = make_reconstructor(image_path, float(magnification), int(gpu_device))
        pitch_um = 20.0 / float(magnification)
        entry = _CachedReconstructor(recon, raw_gray, pitch_um, float(magnification))

        with self._lock:
            self._cache[key] = entry
            self._cache.move_to_end(key)
            while len(self._cache) > self._max_items:
                self._cache.popitem(last=False)
        return entry

    def reconstruct_plane_f32(
        self,
        image_path: Path,
        z_mm: float,
        magnification: float,
        *,
        direction: int = 1,
        gpu_device: int = 0,
    ) -> tuple[np.ndarray, float, _CachedReconstructor]:
        """Reconstruct a single intensity plane at `z_mm` on GPU and return `(plane_f32_hw, recon_ms, entry)`."""
        t0 = time.perf_counter()
        entry = self._get_entry(image_path, magnification, gpu_device=gpu_device)
        from core_cpp.gpu_focus_scorer import fast_propagate_intensity_batches

        signed_z = float(direction) * float(z_mm)
        plane_f32 = None
        for _bd, planes_bhw in fast_propagate_intensity_batches(entry.recon, [signed_z], batch_size=1):
            if hasattr(planes_bhw, "get"):
                plane_f32 = planes_bhw[0].get()
            else:
                plane_f32 = np.asarray(planes_bhw[0], dtype=np.float32)
            del planes_bhw
        if plane_f32 is None:
            raise RuntimeError("Failed to reconstruct intensity plane")
        recon_ms = (time.perf_counter() - t0) * 1000.0
        return plane_f32, recon_ms, entry

    def render_z_slice(
        self,
        image_path: Path,
        z_mm: float,
        magnification: float,
        *,
        direction: int = 1,
        gpu_device: int = 0,
        fmt: str = "png",
        vmin: float | None = None,
        vmax: float | None = None,
        auto_contrast: bool = False,
        downsample: int = 1,
        jpeg_quality: int = 88,
    ) -> tuple[bytes, str, dict[str, str]]:
        """Render an on-demand reconstructed plane to PNG, JPEG, or raw uint8 bytes for WebGL2."""
        t_total = time.perf_counter()
        plane, recon_ms, _entry = self.reconstruct_plane_f32(
            image_path, z_mm, magnification, direction=direction, gpu_device=gpu_device
        )

        if downsample > 1:
            h, w = plane.shape
            nh = max(1, h // int(downsample))
            nw = max(1, w // int(downsample))
            plane = cv2.resize(plane, (nw, nh), interpolation=cv2.INTER_AREA)

        if auto_contrast:
            lo = float(np.percentile(plane, 0.5))
            hi = float(np.percentile(plane, 99.5))
        else:
            lo = 0.0 if vmin is None else float(vmin)
            hi = 1.8 if vmax is None else float(vmax)
        if hi <= lo + 1e-6:
            hi = lo + 1.0

        u8 = np.clip((plane - lo) * (255.0 / (hi - lo)), 0.0, 255.0).astype(np.uint8)
        h, w = u8.shape

        fmt_l = fmt.lower()
        if fmt_l in ("raw", "raw_u8", "u8"):
            body = u8.tobytes()
            media = "application/octet-stream"
        elif fmt_l in ("jpg", "jpeg"):
            ok, enc = cv2.imencode(".jpg", u8, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
            if not ok:
                raise RuntimeError("JPEG encoding failed")
            body = enc.tobytes()
            media = "image/jpeg"
        else:
            ok, enc = cv2.imencode(".png", u8, [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
            if not ok:
                raise RuntimeError("PNG encoding failed")
            body = enc.tobytes()
            media = "image/png"

        total_ms = (time.perf_counter() - t_total) * 1000.0
        headers = {
            "X-Recon-Ms": f"{recon_ms:.2f}",
            "X-Total-Ms": f"{total_ms:.2f}",
            "X-Image-Width": str(w),
            "X-Image-Height": str(h),
            "X-Z-Mm": f"{float(z_mm):.4f}",
            "X-Vmin": f"{lo:.4f}",
            "X-Vmax": f"{hi:.4f}",
            "Cache-Control": "no-store",
        }
        return body, media, headers

    def render_diagnostic_map(
        self,
        frame_dir: Path,
        map_name: str,
        *,
        target_shape: tuple[int, int] | None = None,
        fmt: str = "png",
        colormap: str = "inferno",
        alpha_min: float = 0.0,
    ) -> tuple[bytes, str, dict[str, str]]:
        """Load `alpha_pod`, `alpha_static`, or `focus_attn` from `diagnostics.npz` and encode."""
        npz_path = frame_dir / "diagnostics.npz"
        if not npz_path.is_file():
            raise FileNotFoundError(f"未找到诊断热力图缓存：{npz_path}")
        with np.load(npz_path) as data:
            if map_name not in data.files:
                raise KeyError(f"诊断图 '{map_name}' 不存在，可用项：{data.files}")
            arr = data[map_name].astype(np.uint8, copy=False)

        if target_shape is not None and arr.shape != tuple(target_shape):
            th, tw = int(target_shape[0]), int(target_shape[1])
            arr = cv2.resize(arr, (tw, th), interpolation=cv2.INTER_LINEAR)

        h, w = arr.shape
        vals_f = arr.astype(np.float32) / 255.0
        headers = {
            "X-Map-Name": map_name,
            "X-Image-Width": str(w),
            "X-Image-Height": str(h),
            "X-Mean": f"{float(vals_f.mean()):.4f}",
            "X-P50": f"{float(np.median(vals_f)):.4f}",
            "X-P90": f"{float(np.percentile(vals_f, 90)):.4f}",
            "X-Active-Frac": f"{float((vals_f >= 0.5).mean()):.4f}",
        }

        fmt_l = fmt.lower()
        if fmt_l in ("raw", "raw_u8", "u8"):
            return arr.tobytes(), "application/octet-stream", headers

        if colormap.lower() == "gray":
            ok, enc = cv2.imencode(".png", arr, [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
            if not ok:
                raise RuntimeError("PNG encoding failed")
            return enc.tobytes(), "image/png", headers

        cmap_id = _COLORMAPS.get(colormap.lower(), cv2.COLORMAP_INFERNO)
        bgr = cv2.applyColorMap(arr, cmap_id)
        bgra = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
        if alpha_min > 0.0:
            thresh = int(round(alpha_min * 255.0))
            bgra[..., 3] = np.where(arr >= thresh, arr, 0).astype(np.uint8)
        else:
            bgra[..., 3] = arr
        ok, enc = cv2.imencode(".png", bgra, [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
        if not ok:
            raise RuntimeError("PNG encoding failed")
        return enc.tobytes(), "image/png", headers

    def compute_particle_focus_curve(
        self,
        *,
        job_id: str,
        frame_index: int,
        particle: dict[str, Any],
        image_path: Path,
        magnification: float,
        direction: int = 1,
        span_mm: float = 6.0,
        step_mm: float = 0.25,
        z_min_mm: float = 0.0,
        z_max_mm: float = 100.0,
        gpu_device: int = 0,
        method: str = "complex_algo004",
        frame_dir: Path | None = None,
        frame_particles: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Compute axial focus curve (ALGO-004 v2 `score_single_particle_curve_v2` or legacy FastFocusScorer)."""
        t0 = time.perf_counter()

        z_focus = particle.get("reconstruction_z_mm")
        if z_focus is None:
            z_focus = particle.get("coarse_z_mm") or 20.0
        z_focus = float(z_focus)
        z_c = float(particle["coarse_z_mm"]) if particle.get("coarse_z_mm") is not None else z_focus

        lo = max(float(z_min_mm), z_focus - float(span_mm))
        if z_c >= 2.0:
            lo = max(1.0, lo)
        hi = min(float(z_max_mm), z_focus + float(span_mm))
        if hi <= lo + 0.2:
            hi = min(float(z_max_mm), lo + max(1.0, float(span_mm)))
        step = max(0.05, float(step_mm))

        box = np.array(
            [
                float(particle["box_left_px"]),
                float(particle["box_top_px"]),
                float(particle["box_right_px"]),
                float(particle["box_bottom_px"]),
            ],
            dtype=np.float32,
        )
        cx = (
            float(particle["detection_x_px"])
            if particle.get("detection_x_px") is not None
            else 0.5 * (box[0] + box[2])
        )
        cy = (
            float(particle["detection_row_px_from_top"])
            if particle.get("detection_row_px_from_top") is not None
            else 0.5 * (box[1] + box[3])
        )
        bw = max(4.0, box[2] - box[0])
        bh = max(4.0, box[3] - box[1])
        # Guard historical giant prior boxes (>60 px & >2x measured contour) in interactive ROI/scoring
        if (
            particle.get("measurement_valid")
            and particle.get("contour_left_px") is not None
            and particle.get("contour_right_px") is not None
            and particle.get("contour_top_px") is not None
            and particle.get("contour_bottom_px") is not None
        ):
            cw = max(4.0, float(particle["contour_right_px"]) - float(particle["contour_left_px"]))
            ch = max(4.0, float(particle["contour_bottom_px"]) - float(particle["contour_top_px"]))
            if max(bw, bh) > 60.0 and max(bw, bh) > 2.0 * max(cw, ch):
                bw, bh = cw + 3.0, ch + 3.0
        half_roi = int(max(32, min(160, round(max(bw, bh, 8.0) * 1.8))))

        def _b64_png(arr_u8: np.ndarray) -> str:
            buf = io.BytesIO()
            Image.fromarray(arr_u8).save(buf, format="PNG", compress_level=1)
            return base64.b64encode(buf.getvalue()).decode("ascii")

        if method != "legacy":
            import torch
            from complex_physical_focus_v2p1 import FocusV2Config, score_single_particle_curve_v2

            step_v2 = min(0.10, step)
            z_grid = self._build_uniform_z_grid(z_focus, lo, hi, step_v2)

            centry = self._get_complex_entry(
                image_path, magnification, frame_dir=frame_dir, gpu_device=gpu_device
            )
            H, W = centry.height, centry.width
            x0 = max(0, int(round(cx)) - half_roi)
            y0 = max(0, int(round(cy)) - half_roi)
            x1 = min(W, int(round(cx)) + half_roi)
            y1 = min(H, int(round(cy)) + half_roi)

            dp_raw = (
                float(particle["prior_diameter_px"])
                if particle.get("prior_diameter_px") is not None and float(particle["prior_diameter_px"]) >= 3.5
                else float(max(bw, bh))
            )
            dp_est = min(dp_raw, min(120.0, 500.0 / max(centry.pitch_um, 1.0)))
            if dp_est < 4.0 and particle.get("apparent_equivalent_diameter_um") and centry.pitch_um > 0:
                dp_est = max(4.0, float(particle["apparent_equivalent_diameter_um"]) / centry.pitch_um)
            attn_full = self._load_frame_attention_map(frame_dir, H, W)
            all_nb = self._build_neighbors_array(frame_particles)

            res = score_single_particle_curve_v2(
                centry.asm,
                centry.bg_eff,
                cx,
                cy,
                z_c,
                dp_est,
                centry.pitch_um,
                z_grid.tolist(),
                direction=direction,
                attention_map=attn_full,
                review_ctx=None,
                all_neighbors=all_nb,
                cfg=FocusV2Config.algo007_full(),
                batch_size=8,
            )

            dec = res.get("decision") or {}
            peak_z_final = float(res["peak_z_mm"])
            dubois_peak_z = float(dec.get("z_d", peak_z_final))
            tog_peak_z = float(dec.get("z_t", peak_z_final))
            f_status = str(res["status"])

            focused_roi_f32: np.ndarray | None = None
            with torch.inference_mode():
                for _z, f_hw in centry.asm.propagate_depths([z_focus], direction=direction, batch_size=1):
                    focused_roi_f32 = f_hw[y0:y1, x0:x1].abs().square().detach().cpu().numpy().astype(np.float32)

            raw_roi_u8 = centry.raw_gray[y0:y1, x0:x1]
            if focused_roi_f32 is None:
                focused_roi_u8 = raw_roi_u8.copy()
            else:
                lo_v = float(np.percentile(focused_roi_f32, 0.5))
                hi_v = float(np.percentile(focused_roi_f32, 99.5))
                if hi_v <= lo_v + 1e-6:
                    hi_v = lo_v + 1.0
                focused_roi_u8 = np.clip((focused_roi_f32 - lo_v) * (255.0 / (hi_v - lo_v)), 0.0, 255.0).astype(np.uint8)

            compute_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "job_id": job_id,
                "frame_index": int(frame_index),
                "particle_id": int(particle["particle_id"]),
                "z_focus_mm": z_focus,
                "coarse_z_mm": particle.get("coarse_z_mm"),
                "z_mm": [round(float(v), 4) for v in res["z_mm"]],
                "focus_score": [round(float(v), 6) for v in res["dubois_scores"]],
                "tenengrad_score": [round(float(v), 6) for v in res["tog_scores"]],
                "min_intensity": [round(max(0.0, 1.0 - float(v)), 6) for v in res["contrast"]],
                "im_energy": [round(float(v), 6) for v in res["im_energy"]],
                "contrast": [round(float(v), 6) for v in res["contrast"]],
                "peak_z_mm": round(peak_z_final, 4),
                "dubois_peak_z_mm": round(dubois_peak_z, 4),
                "tog_peak_z_mm": round(tog_peak_z, 4),
                "focus_status": f_status,
                "focus_status_label": focus_status_label(f_status),
                "phys_consistent": bool(res.get("phys_consistent", False)),
                "has_bg_eff_s2": bool(centry.has_bg_eff_s2),
                "method": "complex_algo004",
                "primary_label": "Dubois-Tenengrad (复场主峰)",
                "secondary_label": "ToG/GoG (复场稀疏度)",
                "compute_ms": round(compute_ms, 2),
                "roi_raw_base64_png": _b64_png(raw_roi_u8),
                "roi_focused_base64_png": _b64_png(focused_roi_u8),
                "roi_bbox_px": [x0, y0, x1, y1],
                "particle": particle,
            }

        # Legacy raw-intensity FastFocusScorer + ROI Tenengrad (retained for side-by-side comparison)
        z_grid = np.arange(lo, hi + 1e-6, step, dtype=np.float64)
        if z_grid.size == 0 or np.min(np.abs(z_grid - z_focus)) > 1e-4:
            z_grid = np.sort(np.unique(np.append(z_grid, z_focus)))
        focus_idx = int(np.argmin(np.abs(z_grid - z_focus)))

        entry = self._get_entry(image_path, magnification, gpu_device=gpu_device)
        H, W = entry.height, entry.width
        x0 = max(0, int(round(cx)) - half_roi)
        y0 = max(0, int(round(cy)) - half_roi)
        x1 = min(W, int(round(cx)) + half_roi)
        y1 = min(H, int(round(cy)) + half_roi)

        from core_cpp.gpu_focus_scorer import FastFocusScorer, fast_propagate_intensity_batches
        import cupy as cp

        scorer = FastFocusScorer(entry.recon, box[None, :], False, attention_map=None)
        focus_scores = np.empty(z_grid.size, dtype=np.float64)
        tenengrad_scores = np.empty(z_grid.size, dtype=np.float64)
        min_intensities = np.empty(z_grid.size, dtype=np.float64)
        focused_roi_f32 = None

        signed_grid = float(direction) * z_grid
        cursor = 0
        for _bd, planes_bhw in fast_propagate_intensity_batches(entry.recon, signed_grid, batch_size=24):
            B = int(planes_bhw.shape[0])
            if scorer.use_fast_cuda:
                plane_ids = cp.arange(B, dtype=cp.int32)
                member_ids = cp.zeros(B, dtype=cp.int32)
                sc = scorer.score_batch(planes_bhw, plane_ids, member_ids).get()
            else:
                sc = np.array([float(scorer.score(planes_bhw[b], [0])[0]) for b in range(B)], dtype=np.float32)
            focus_scores[cursor : cursor + B] = sc.astype(np.float64)

            rois_gpu = planes_bhw[:, y0:y1, x0:x1]
            rois_np = rois_gpu.get() if hasattr(rois_gpu, "get") else np.asarray(rois_gpu, dtype=np.float32)
            for b in range(B):
                roi = rois_np[b]
                gx = cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3)
                gy = cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3)
                tenengrad_scores[cursor + b] = float(np.mean(gx * gx + gy * gy))
                min_intensities[cursor + b] = float(np.min(roi))
                if cursor + b == focus_idx:
                    focused_roi_f32 = roi.copy()
            del planes_bhw
            cursor += B

        raw_roi_u8 = entry.raw_gray[y0:y1, x0:x1]
        if focused_roi_f32 is None:
            focused_roi_u8 = raw_roi_u8.copy()
        else:
            lo_v = float(np.percentile(focused_roi_f32, 0.5))
            hi_v = float(np.percentile(focused_roi_f32, 99.5))
            if hi_v <= lo_v + 1e-6:
                hi_v = lo_v + 1.0
            focused_roi_u8 = np.clip((focused_roi_f32 - lo_v) * (255.0 / (hi_v - lo_v)), 0.0, 255.0).astype(np.uint8)

        peak_idx = int(np.argmax(focus_scores))
        compute_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "job_id": job_id,
            "frame_index": int(frame_index),
            "particle_id": int(particle["particle_id"]),
            "z_focus_mm": z_focus,
            "coarse_z_mm": particle.get("coarse_z_mm"),
            "z_mm": [round(float(v), 4) for v in z_grid],
            "focus_score": [round(float(v), 6) for v in focus_scores],
            "tenengrad_score": [round(float(v), 6) for v in tenengrad_scores],
            "min_intensity": [round(float(v), 6) for v in min_intensities],
            "peak_z_mm": round(float(z_grid[peak_idx]), 4),
            "dubois_peak_z_mm": None,
            "tog_peak_z_mm": None,
            "method": "legacy",
            "primary_label": "Focus Score (旧版光强)",
            "secondary_label": "Tenengrad (旧版ROI)",
            "compute_ms": round(compute_ms, 2),
            "roi_raw_base64_png": _b64_png(raw_roi_u8),
            "roi_focused_base64_png": _b64_png(focused_roi_u8),
            "roi_bbox_px": [x0, y0, x1, y1],
            "particle": particle,
        }

    def recheck_particle_dense(
        self,
        *,
        job_id: str,
        frame_index: int,
        particle: dict[str, Any],
        image_path: Path,
        magnification: float,
        direction: int = 1,
        span_mm: float = 4.0,
        step_mm: float = 0.05,
        gpu_device: int = 0,
        method: str = "complex_algo004",
        frame_dir: Path | None = None,
        frame_particles: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Dense 0.05 mm ALGO-004 v2 `score_single_particle_curve_v2` re-scan + ALGO-005 S3 v2 contour sizing."""
        t0 = time.perf_counter()
        z_cur = float(particle.get("reconstruction_z_mm") or particle.get("coarse_z_mm") or 20.0)
        z_c = float(particle["coarse_z_mm"]) if particle.get("coarse_z_mm") is not None else z_cur
        lo = max(0.0, z_cur - float(span_mm))
        if z_c >= 2.0:
            lo = max(1.0, lo)
        hi = min(100.0, z_cur + float(span_mm))
        if hi <= lo + 0.2:
            hi = min(100.0, lo + max(1.0, float(span_mm)))
        step = max(0.02, float(step_mm))

        box = np.array(
            [
                float(particle["box_left_px"]),
                float(particle["box_top_px"]),
                float(particle["box_right_px"]),
                float(particle["box_bottom_px"]),
            ],
            dtype=np.float32,
        )
        cx = (
            float(particle["detection_x_px"])
            if particle.get("detection_x_px") is not None
            else 0.5 * (box[0] + box[2])
        )
        cy = (
            float(particle["detection_row_px_from_top"])
            if particle.get("detection_row_px_from_top") is not None
            else 0.5 * (box[1] + box[3])
        )
        bw = max(4.0, box[2] - box[0])
        bh = max(4.0, box[3] - box[1])
        seed_span = float(max(bw, bh))

        if method != "legacy":
            import torch
            from complex_physical_focus_v2p1 import FocusV2Config, score_single_particle_curve_v2

            z_grid = self._build_uniform_z_grid(z_cur, lo, hi, step)
            centry = self._get_complex_entry(
                image_path, magnification, frame_dir=frame_dir, gpu_device=gpu_device
            )
            H, W = centry.height, centry.width
            pitch = centry.pitch_um
            dp_raw = (
                float(particle["prior_diameter_px"])
                if particle.get("prior_diameter_px") is not None and float(particle["prior_diameter_px"]) >= 3.5
                else seed_span
            )
            dp_est = min(dp_raw, min(120.0, 500.0 / max(pitch, 1.0)))
            if dp_est < 4.0 and particle.get("apparent_equivalent_diameter_um") and pitch > 0:
                dp_est = max(4.0, float(particle["apparent_equivalent_diameter_um"]) / pitch)
            attn_full = self._load_frame_attention_map(frame_dir, H, W)
            all_nb = self._build_neighbors_array(frame_particles)

            res = score_single_particle_curve_v2(
                centry.asm,
                centry.bg_eff,
                cx,
                cy,
                z_c,
                dp_est,
                pitch,
                z_grid.tolist(),
                direction=direction,
                attention_map=attn_full,
                review_ctx=None,
                all_neighbors=all_nb,
                cfg=FocusV2Config.algo007_full(),
                batch_size=8,
            )

            dec = res.get("decision") or {}
            best_z = float(res["peak_z_mm"])
            z_dub = float(dec.get("z_d", best_z))
            z_tog = float(dec.get("z_t", best_z))
            f_status = str(res["status"])
            f_status_zh = focus_status_label(f_status)
            prominence = float(res.get("prominence", 0.0))
            phys_consistent = bool(res.get("phys_consistent", False))
            dub_scores = res.get("dubois_scores") or [0.0]
            tog_scores = res.get("tog_scores") or [0.0]
            peak_score = float(max(dub_scores) if "dubois" in f_status else max(tog_scores))

            # Reconstruct exact best complex plane and run ALGO-005 S3 v2 contour sizing
            contour = None
            with torch.inference_mode():
                for _z, f_best in centry.asm.propagate_depths([best_z], direction=direction, batch_size=1):
                    contour = self._size_complex_particle(f_best, attn_full, cx, cy, dp_est, pitch)

            raw_gray = centry.raw_gray
            half_crop = int(max(64, min(256, round(max(seed_span, 6.0) * 2.2))))
            x0, y0 = max(0, int(round(cx)) - half_crop), max(0, int(round(cy)) - half_crop)
            x1, y1 = min(W, int(round(cx)) + half_crop), min(H, int(round(cy)) + half_crop)
            raw_roi = raw_gray[y0:y1, x0:x1].astype(np.float32)
            bg_median_dn = float(np.median(raw_roi)) if raw_roi.size else 128.0
            dark_frac = float(np.mean(raw_roi < 45.0)) if raw_roi.size else 0.0
            circ = float(contour["circularity"]) if (contour and contour.get("circularity") is not None) else 0.0
            refined_d = float(contour["apparent_equivalent_diameter_um"]) if contour else None
            refined_long = float(contour["longest_diameter_um"]) if (contour and contour.get("longest_diameter_um") is not None) else None
            refined_short = float(contour["shortest_diameter_um"]) if (contour and contour.get("shortest_diameter_um") is not None) else None

            bg_src_tag = "POD同源bg_eff_s2" if centry.has_bg_eff_s2 else "env_raw回退"
            reasons: list[str] = [
                f"ALGO-004 v2 ({bg_src_tag})：{f_status_zh}（Dubois {z_dub:.2f} mm / ToG {z_tog:.2f} mm，物理一致={'是' if phys_consistent else '否'}）"
            ]
            soot_risk = 0.0
            if not phys_consistent:
                soot_risk += 0.20
                reasons.append("最佳焦面未同时满足吸收对比度与虚部收敛物理判据（建议目视核对）")
            if abs(z_dub - z_tog) > 1.8:
                soot_risk += 0.15
                reasons.append(f"Dubois 与 ToG 峰值偏差 {abs(z_dub - z_tog):.2f} mm（存在弱多峰或邻粒干扰）")
            if bg_median_dn < 55.0:
                soot_risk += 0.30
                reasons.append(f"局部背景极暗(中位 {bg_median_dn:.0f} DN，处于浓火焰/烟炱遮挡区)")
            if dark_frac > 0.45:
                soot_risk += 0.20
                reasons.append(f"暗像素占比高达 {dark_frac * 100:.0f}%（弥散烟炱特征）")
            if prominence < 0.12 or f_status == "flat_keep_coarse":
                soot_risk += 0.25
                reasons.append(f"复场聚焦峰平缓(显著度 {prominence:.2f}，缺乏清晰焦面)")
            if contour is None:
                soot_risk += 0.20
                reasons.append("加密最佳焦面下未能提取有效封闭颗粒轮廓")
            elif refined_d is not None and refined_d > 140.0 and circ < 0.55:
                soot_risk += 0.25
                reasons.append(f"大尺寸且极不规则(D={refined_d:.1f}μm, 圆形度={circ:.2f})")
            soot_risk = min(1.0, soot_risk)

            if soot_risk >= 0.55:
                verdict = "likely_soot_false_positive"
                verdict_label = "高风险：疑似火焰烟炱/背景误检，建议删除"
            elif soot_risk >= 0.30:
                verdict = "uncertain"
                verdict_label = "存疑：特征偏弱，请结合复场曲线与 ROI 人工复核"
            else:
                verdict = "likely_valid"
                verdict_label = "复查通过：复场焦面清晰，建议采纳精修参数"

            compute_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "job_id": job_id,
                "frame_index": int(frame_index),
                "particle_id": int(particle["particle_id"]),
                "scanned_planes": int(z_grid.size),
                "step_mm": float(step),
                "original_z_mm": z_cur,
                "refined_z_mm": round(best_z, 4),
                "dubois_peak_z_mm": round(z_dub, 4),
                "tog_peak_z_mm": round(z_tog, 4),
                "focus_status": f_status,
                "focus_status_label": f_status_zh,
                "phys_consistent": phys_consistent,
                "has_bg_eff_s2": bool(centry.has_bg_eff_s2),
                "method": "complex_algo004",
                "peak_score": round(peak_score, 6),
                "peak_prominence": round(prominence, 4),
                "bg_median_dn": round(bg_median_dn, 2),
                "dark_pixel_fraction": round(dark_frac, 4),
                "soot_risk_score": round(soot_risk, 3),
                "verdict": verdict,
                "verdict_label": verdict_label,
                "reasons": reasons,
                "refined_measurement_valid": contour is not None,
                "refined_diameter_um": round(refined_d, 2) if refined_d is not None else None,
                "refined_longest_diameter_um": round(refined_long, 2) if refined_long is not None else None,
                "refined_shortest_diameter_um": round(refined_short, 2) if refined_short is not None else None,
                "refined_circularity": round(circ, 4) if contour else None,
                "refined_contour": contour,
                "compute_ms": round(compute_ms, 2),
            }

        # Legacy raw-intensity dense recheck fallback
        z_grid = np.arange(lo, hi + 1e-6, step, dtype=np.float64)
        entry = self._get_entry(image_path, magnification, gpu_device=gpu_device)
        H, W = entry.height, entry.width
        pitch = entry.pitch_um

        from core_cpp.gpu_focus_scorer import FastFocusScorer, fast_propagate_intensity_batches
        import core_cpp
        import cupy as cp

        scorer = FastFocusScorer(entry.recon, box[None, :], False, attention_map=None)
        scores = np.empty(z_grid.size, dtype=np.float64)
        cursor = 0
        for _bd, planes_bhw in fast_propagate_intensity_batches(entry.recon, float(direction) * z_grid, batch_size=32):
            B = int(planes_bhw.shape[0])
            if scorer.use_fast_cuda:
                sc = scorer.score_batch(planes_bhw, cp.arange(B, dtype=cp.int32), cp.zeros(B, dtype=cp.int32)).get()
            else:
                sc = np.array([float(scorer.score(planes_bhw[b], [0])[0]) for b in range(B)], dtype=np.float32)
            scores[cursor : cursor + B] = sc
            del planes_bhw
            cursor += B

        best_idx = int(np.argmax(scores))
        best_z = float(z_grid[best_idx])
        peak_score = float(scores[best_idx])
        median_score = float(np.median(scores))
        prominence = float((peak_score - median_score) / max(peak_score, 1e-6)) if peak_score > 0 else 0.0

        plane_best, _, _ = self.reconstruct_plane_f32(
            image_path, best_z, magnification, direction=direction, gpu_device=gpu_device
        )
        half_crop = int(max(64, min(256, round(seed_span * 2.2))))
        x0 = max(0, int(round(cx)) - half_crop)
        y0 = max(0, int(round(cy)) - half_crop)
        x1 = min(W, int(round(cx)) + half_crop)
        y1 = min(H, int(round(cy)) + half_crop)

        patch = np.ascontiguousarray(plane_best[y0:y1, x0:x1], dtype=np.float32)
        contour = core_cpp.contour_metrics(
            patch,
            (int(round(cx - x0)), int(round(cy - y0))),
            (x0, y0),
            (H, W),
            seed_span,
            pitch,
            adaptive=True,
            include_bbox=True,
        )

        raw_roi = entry.raw_gray[y0:y1, x0:x1].astype(np.float32)
        bg_median_dn = float(np.median(raw_roi)) if raw_roi.size else 128.0
        dark_frac = float(np.mean(raw_roi < 45.0)) if raw_roi.size else 0.0
        circ = float(contour["circularity"]) if (contour and contour.get("circularity") is not None) else 0.0
        refined_d = float(contour["apparent_equivalent_diameter_um"]) if contour else None

        reasons = ["复查引擎：旧版光强 FastFocusScorer"]
        soot_risk = 0.0
        if bg_median_dn < 55.0:
            soot_risk += 0.35
            reasons.append(f"局部背景极暗(中位 {bg_median_dn:.0f} DN，处于浓火焰/烟炱遮挡区)")
        if dark_frac > 0.45:
            soot_risk += 0.25
            reasons.append(f"暗像素占比高达 {dark_frac * 100:.0f}%（弥散烟炱特征）")
        if prominence < 0.22:
            soot_risk += 0.25
            reasons.append(f"加密聚焦峰平缓(显著度 {prominence:.2f} < 0.22，缺乏清晰焦面)")
        if contour is None:
            soot_risk += 0.20
            reasons.append("加密最佳焦面下未能提取有效封闭颗粒轮廓")
        elif refined_d is not None and refined_d > 140.0 and circ < 0.55:
            soot_risk += 0.25
            reasons.append(f"大尺寸且极不规则(D={refined_d:.1f}μm, 圆形度={circ:.2f})")
        soot_risk = min(1.0, soot_risk)

        if soot_risk >= 0.55:
            verdict = "likely_soot_false_positive"
            verdict_label = "高风险：疑似火焰烟炱/背景误检，建议删除"
        elif soot_risk >= 0.30:
            verdict = "uncertain"
            verdict_label = "存疑：特征偏弱，请结合 ROI 图像人工复核"
        else:
            verdict = "likely_valid"
            verdict_label = "复查通过：聚焦峰清晰，建议保留/采纳精修参数"

        compute_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "job_id": job_id,
            "frame_index": int(frame_index),
            "particle_id": int(particle["particle_id"]),
            "scanned_planes": int(z_grid.size),
            "step_mm": float(step),
            "original_z_mm": z_cur,
            "refined_z_mm": round(best_z, 4),
            "dubois_peak_z_mm": None,
            "tog_peak_z_mm": None,
            "method": "legacy",
            "peak_score": round(peak_score, 6),
            "peak_prominence": round(prominence, 4),
            "bg_median_dn": round(bg_median_dn, 2),
            "dark_pixel_fraction": round(dark_frac, 4),
            "soot_risk_score": round(soot_risk, 3),
            "verdict": verdict,
            "verdict_label": verdict_label,
            "reasons": reasons,
            "refined_measurement_valid": contour is not None,
            "refined_diameter_um": round(refined_d, 2) if refined_d is not None else None,
            "refined_circularity": round(circ, 4) if contour else None,
            "refined_contour": contour,
            "compute_ms": round(compute_ms, 2),
        }

    def recompute_manual_roi(
        self,
        *,
        job_id: str,
        frame_index: int,
        image_path: Path,
        magnification: float,
        box_xyxy: tuple[float, float, float, float],
        z_hint_mm: float,
        direction: int = 1,
        span_mm: float = 8.0,
        step_mm: float = 0.1,
        gpu_device: int = 0,
        frame_dir: Path | None = None,
        frame_particles: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Dense GPU ALGO-004 v2 `score_single_particle_curve_v2` autofocus + ALGO-005 sizing inside a manual ROI box."""
        import torch
        from complex_physical_focus_v2p1 import FocusV2Config, score_single_particle_curve_v2

        t0 = time.perf_counter()
        centry = self._get_complex_entry(
            image_path, magnification, frame_dir=frame_dir, gpu_device=gpu_device
        )
        H, W = centry.height, centry.width
        pitch = centry.pitch_um

        x0_b = max(0.0, min(float(W - 2), float(min(box_xyxy[0], box_xyxy[2]))))
        x1_b = max(x0_b + 4.0, min(float(W - 1), float(max(box_xyxy[0], box_xyxy[2]))))
        y0_b = max(0.0, min(float(H - 2), float(min(box_xyxy[1], box_xyxy[3]))))
        y1_b = max(y0_b + 4.0, min(float(H - 1), float(max(box_xyxy[1], box_xyxy[3]))))

        cx = 0.5 * (x0_b + x1_b)
        cy = 0.5 * (y0_b + y1_b)
        bw = x1_b - x0_b
        bh = y1_b - y0_b
        seed_span = float(max(bw, bh, 6.0))

        z_hint = float(z_hint_mm)
        lo = max(0.0, z_hint - float(span_mm))
        if z_hint >= 2.0:
            lo = max(1.0, lo)
        hi = min(100.0, z_hint + float(span_mm))
        if hi <= lo + 0.2:
            hi = min(100.0, lo + max(1.0, float(span_mm)))
        step = max(0.05, min(0.25, float(step_mm)))
        z_grid = self._build_uniform_z_grid(z_hint, lo, hi, step)

        attn_full = np.ones((H, W), dtype=np.float32)  # Manual ROI may target missed particles where model attn is low
        all_nb = self._build_neighbors_array(frame_particles)

        res = score_single_particle_curve_v2(
            centry.asm,
            centry.bg_eff,
            cx,
            cy,
            z_hint,
            seed_span,
            pitch,
            z_grid.tolist(),
            direction=direction,
            attention_map=attn_full,
            review_ctx=None,
            all_neighbors=all_nb,
            cfg=FocusV2Config.algo007_full(),
            batch_size=8,
        )
        best_z = float(res["peak_z_mm"])
        dub_scores = res.get("dubois_scores") or [0.0]
        peak_score = float(max(dub_scores))
        prominence = float(res.get("prominence", 0.0))

        contour = None
        with torch.inference_mode():
            for _z, f_best in centry.asm.propagate_depths([best_z], direction=direction, batch_size=1):
                contour = self._size_complex_particle(f_best, attn_full, cx, cy, seed_span, pitch)

        record: dict[str, Any] = {
            "source_image": str(image_path),
            "confidence": 1.0,
            "box_left_px": x0_b,
            "box_top_px": y0_b,
            "box_right_px": x1_b,
            "box_bottom_px": y1_b,
            "detection_x_px": cx,
            "detection_row_px_from_top": cy,
            "coarse_z_mm": float(z_hint_mm),
            "focus_peak_z_mm": best_z,
            "reconstruction_z_mm": best_z,
            "refinement_applied": True,
            "measurement_valid": contour is not None,
            "size_reason": "" if contour else "no_valid_contour",
            "candidate_source": "manual_roi_refined",
            "focus_status": "manual_refined",
            "focus_score": peak_score,
            "focus_prominence": prominence,
            "review_status": "confirmed",
        }
        if contour:
            record["image_area_px"] = contour.get("apparent_area_px")
            record["image_area_um2"] = contour.get("apparent_area_um2")
            record["apparent_equivalent_diameter_um"] = contour.get("apparent_equivalent_diameter_um")
            record["longest_diameter_um"] = contour.get("longest_diameter_um")
            record["shortest_diameter_um"] = contour.get("shortest_diameter_um")
            record["circularity"] = contour.get("circularity")
            record["centroid_x_px"] = contour.get("centroid_x_px")
            record["centroid_row_px_from_top"] = contour.get("centroid_row_px_from_top")
            record["centroid_y_px"] = float(H) - float(contour["centroid_row_px_from_top"])
            record["centroid_x_um"] = float(contour["centroid_x_px"]) * pitch
            record["centroid_y_um"] = record["centroid_y_px"] * pitch
            if "contour_left_px" in contour:
                record["contour_left_px"] = contour["contour_left_px"]
                record["contour_top_px"] = contour["contour_top_px"]
                record["contour_right_px"] = contour["contour_right_px"]
                record["contour_bottom_px"] = contour["contour_bottom_px"]
        else:
            record["centroid_x_px"] = cx
            record["centroid_row_px_from_top"] = cy
            record["centroid_y_px"] = float(H) - cy
            record["centroid_x_um"] = cx * pitch
            record["centroid_y_um"] = (float(H) - cy) * pitch

        compute_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "record": record,
            "scanned_planes": int(z_grid.size),
            "compute_ms": round(compute_ms, 2),
        }
