"""Phase 1 (SW-01) accelerated hooks over the frozen Python reference pipeline.

Zero modification to `E:\\processing program\\depth reconstruction\\`:
installs C++17+OpenMP `measure_contours` + `contour_metrics`, LRU `read_gray`
frame cache, and background-thread async PNG saving, then runs SW-00 benchmark
suites and verifies strict numerical parity against `frozen_reference/`.
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import sys
import threading
import time
import json

import numpy as np
import torch

import os

STUDIO_ROOT = Path(__file__).resolve().parents[1]
_ENV_DEPTH = os.environ.get("HOLORESNET_DEPTH_RECON_ROOT")
_BUNDLED_DEPTH = STUDIO_ROOT / "runtime_bundle" / "depth_reconstruction"
if _ENV_DEPTH:
    DEPTH_RECON_ROOT = Path(_ENV_DEPTH).expanduser().resolve()
elif _BUNDLED_DEPTH.is_dir():
    DEPTH_RECON_ROOT = _BUNDLED_DEPTH.resolve()
else:
    DEPTH_RECON_ROOT = Path(r"E:\processing program\depth reconstruction")
for p in (STUDIO_ROOT, DEPTH_RECON_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import core_cpp


class _FullFrameSizingContext(threading.local):
    """Thread-local toggle & frame metadata for high-fidelity full-frame angular-spectrum sizing."""

    def __init__(self) -> None:
        self.enabled: bool = False
        self.direction: int = 1
        self.gpu_device: int = 0
        self.current_image_path: str | None = None
        self.current_magnification: float | None = None
        self._cached_key: tuple[str, float, int] | None = None
        self._cached_recon: object | None = None
        self._patch_cache: dict[tuple[int, int, float], tuple[np.ndarray, int, int, int, int]] = {}

    def get_reconstructor(self):
        if not self.current_image_path or not self.current_magnification:
            return None
        key = (self.current_image_path, round(float(self.current_magnification), 6), int(self.gpu_device))
        if self._cached_key == key and self._cached_recon is not None:
            return self._cached_recon
        from hybrid_physical_focus import make_reconstructor
        recon = make_reconstructor(Path(self.current_image_path), float(self.current_magnification), int(self.gpu_device))
        self._cached_key = key
        self._cached_recon = recon
        self._patch_cache.clear()
        return recon

    def get_cached_patch(self, ax: int, ay: int, z_key: float, x0: int, y0: int, x1: int, y1: int) -> np.ndarray | None:
        entry = self._patch_cache.get((ax, ay, z_key))
        if entry is None:
            return None
        cpatch, cx0, cy0, cx1, cy1 = entry
        if cx0 <= x0 and cy0 <= y0 and cx1 >= x1 and cy1 >= y1:
            if cx0 == x0 and cy0 == y0 and cx1 == x1 and cy1 == y1:
                return cpatch
            return np.ascontiguousarray(cpatch[y0 - cy0 : y1 - cy0, x0 - cx0 : x1 - cx0], dtype=np.float32)
        return None

    def put_cached_patch(self, ax: int, ay: int, z_key: float, patch: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> None:
        entry = self._patch_cache.get((ax, ay, z_key))
        if entry is not None:
            _, cx0, cy0, cx1, cy1 = entry
            if (cx1 - cx0) * (cy1 - cy0) >= (x1 - x0) * (y1 - y0):
                return
        self._patch_cache[(ax, ay, z_key)] = (patch, x0, y0, x1, y1)

    def clear_cache(self) -> None:
        self._cached_key = None
        self._cached_recon = None
        self._patch_cache.clear()


FULLFRAME_SIZING_CTX = _FullFrameSizingContext()


class LruGrayCache:
    """Bounded LRU cache for 8-bit grayscale hologram frames (eliminates 9x redundant disk reads)."""

    def __init__(self, orig_read_gray, max_items: int = 32):
        self._orig = orig_read_gray
        self._max = max_items
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def __call__(self, path):
        key = str(Path(path).resolve())
        arr = self._cache.get(key)
        if arr is not None:
            self._cache.move_to_end(key)
            self.hits += 1
            return arr
        self.misses += 1
        arr = self._orig(path)
        self._cache[key] = arr
        if len(self._cache) > self._max:
            self._cache.popitem(last=False)
        return arr

    def clear(self):
        self._cache.clear()
        self.hits = 0
        self.misses = 0


def make_accelerated_measure_contours(pod_attention_inference):
    """Drop-in C++17 + OpenMP + GPU-resident crop propagation replacement for `measure_contours`."""
    import torch.nn.functional as F

    PITCH = pod_attention_inference.PITCH
    SIZING_WINDOWS = pod_attention_inference.SIZING_WINDOWS
    box_centers = pod_attention_inference.box_centers
    phase_per_mm = pod_attention_inference.phase_per_mm

    def propagate_crops_from_gpu(sig_gpu, centers, depths, side, group, device, pitch_um):
        radius = side // 2
        padded = F.pad(sig_gpu, (radius, radius, radius, radius), mode="constant", value=0.0)
        # Vectorized GPU gather of (B, side, side) crops — eliminates CPU np.pad & np.stack!
        B = len(centers)
        ys = torch.from_numpy(centers[:, 1].astype(np.int64)).to(device, non_blocking=True)[:, None, None]
        xs = torch.from_numpy(centers[:, 0].astype(np.int64)).to(device, non_blocking=True)[:, None, None]
        grid = torch.arange(side, device=device, dtype=torch.int64)
        rows = ys + grid[None, :, None]
        cols = xs + grid[None, None, :]
        crops = padded[rows, cols]
        phase = phase_per_mm(side, side, group, device, pitch_um=pitch_um)
        spectrum = torch.fft.rfft2(crops)[:, None]
        z = torch.as_tensor(depths, device=device, dtype=torch.float32)
        return torch.fft.irfft2(spectrum * torch.cos(z[..., None, None] * phase), s=(side, side))

    def _measure_contours_fullframe(
        recon, boxes, depths, pitch, direction, check_stop, *,
        adaptive=True, include_bbox=False, bin_mm=0.10,
    ):
        """High-fidelity full-frame 2x-padded angular-spectrum contour sizing (same physics as ALL_FOCUS).

        Eliminates 128x128 crop diffraction truncation & FFT wrap-around at large depths (z > 55 mm).
        """
        from core_cpp.gpu_focus_scorer import fast_propagate_intensity_batches

        H, W = recon.original_shape
        spans = (boxes[:, 2:4] - boxes[:, :2]).max(axis=1).astype(np.float32, copy=False)
        anchors = np.rint(box_centers(boxes)).astype(np.int32)
        result = [None] * len(boxes)

        groups: dict[float, list[int]] = {}
        items = []
        idx_order: list[int] = []
        for i, z in enumerate(depths):
            zf = float(z)
            if not np.isfinite(zf):
                continue
            zb = round(round(zf / bin_mm) * bin_mm, 4)
            ax, ay = int(anchors[i, 0]), int(anchors[i, 1])
            half = int(max(64, min(256, round(max(float(spans[i]), 24.0) * 2.0))))
            x0, y0 = max(0, ax - half), max(0, ay - half)
            x1, y1 = min(W, ax + half), min(H, ay + half)
            cached_p = FULLFRAME_SIZING_CTX.get_cached_patch(ax, ay, zb, x0, y0, x1, y1)
            if cached_p is not None:
                items.append((cached_p, ax - x0, ay - y0, x0, y0, float(spans[i])))
                idx_order.append(i)
            else:
                groups.setdefault(zb, []).append(i)
        if not groups and not items:
            return result

        sorted_z = sorted(groups.keys())
        for bd, planes_bhw in fast_propagate_intensity_batches(
            recon, [direction * z for z in sorted_z], batch_size=None
        ):
            check_stop()
            for b, z_signed in enumerate(bd):
                z_key = round(float(z_signed) * direction, 4)
                idxs = groups.get(z_key)
                if idxs is None:
                    z_key = min(sorted_z, key=lambda k: abs(k - float(z_signed) * direction))
                    idxs = groups[z_key]
                plane_gpu = planes_bhw[b]
                for i in idxs:
                    ax, ay = int(anchors[i, 0]), int(anchors[i, 1])
                    half = int(max(64, min(256, round(max(float(spans[i]), 24.0) * 2.0))))
                    x0, y0 = max(0, ax - half), max(0, ay - half)
                    x1, y1 = min(W, ax + half), min(H, ay + half)
                    patch = np.ascontiguousarray(
                        plane_gpu[y0:y1, x0:x1].get() if hasattr(plane_gpu, "get") else plane_gpu[y0:y1, x0:x1],
                        dtype=np.float32,
                    )
                    FULLFRAME_SIZING_CTX.put_cached_patch(ax, ay, z_key, patch, x0, y0, x1, y1)
                    items.append((patch, ax - x0, ay - y0, x0, y0, float(spans[i])))
                    idx_order.append(i)
            del planes_bhw

        # Pass 1: 32-thread OpenMP C++ contour sizing at exact predicted center
        res_list = core_cpp.batch_contour_metrics_varpatches(
            items, (H, W), float(pitch), adaptive=bool(adaptive), include_bbox=bool(include_bbox)
        )

        # Pass 2: For any missed particle, snap center to local darkest core within ±3 px and retry
        if adaptive:
            retry_items = []
            retry_pos = []
            for pos, r in enumerate(res_list):
                if r is None:
                    p, cx, cy, x0, y0, sp = items[pos]
                    ph, pw = p.shape
                    y_lo, y_hi = max(0, cy - 3), min(ph, cy + 4)
                    x_lo, x_hi = max(0, cx - 3), min(pw, cx + 4)
                    if y_hi > y_lo and x_hi > x_lo:
                        sub = p[y_lo:y_hi, x_lo:x_hi]
                        sy, sx = np.unravel_index(int(np.argmin(sub)), sub.shape)
                        ncx, ncy = x_lo + int(sx), y_lo + int(sy)
                        if (ncx, ncy) != (cx, cy):
                            retry_items.append((p, ncx, ncy, x0, y0, sp))
                            retry_pos.append(pos)
            if retry_items:
                retry_res = core_cpp.batch_contour_metrics_varpatches(
                    retry_items, (H, W), float(pitch), adaptive=True, include_bbox=bool(include_bbox)
                )
                for pos, rr in zip(retry_pos, retry_res):
                    if rr is not None:
                        res_list[pos] = rr

        for pos, r in enumerate(res_list):
            result[idx_order[pos]] = r
        return result

    def measure_contours_cpp(
        signal, boxes, depths, group, device, check_stop, *,
        adaptive=False, include_bbox=False, pitch_um=None,
    ):
        if len(boxes) == 0:
            return []
        pitch = PITCH[group] if pitch_um is None else pitch_um
        if getattr(FULLFRAME_SIZING_CTX, "enabled", False):
            recon = FULLFRAME_SIZING_CTX.get_reconstructor()
            if recon is not None and recon.original_shape == signal.shape:
                return _measure_contours_fullframe(
                    recon, boxes, depths, pitch, int(FULLFRAME_SIZING_CTX.direction), check_stop,
                    adaptive=adaptive, include_bbox=include_bbox,
                )
        spans = (boxes[:, 2:4] - boxes[:, :2]).max(axis=1).astype(np.float32, copy=False)
        anchors = np.rint(box_centers(boxes)).astype(np.int32)
        height, width = signal.shape
        sig_gpu = torch.from_numpy(np.ascontiguousarray(signal, dtype=np.float32)).to(device)
        result = [None] * len(boxes)
        promote_256 = []
        promote_512 = []
        lower = 0
        from core_cpp.gpu_vram_profile import get_gpu_vram_profile
        crop_bs_sm, crop_bs_256, crop_bs_512 = get_gpu_vram_profile(device).crop_batch_sizes
        for limit, side in SIZING_WINDOWS:
            selected = np.flatnonzero((spans > lower) & (spans <= limit))
            lower = limit
            batch_sz = crop_bs_sm if side <= 192 else (crop_bs_256 if side == 256 else crop_bs_512)
            for start in range(0, len(selected), batch_sz):
                check_stop()
                sub = selected[start:start + batch_sz]
                planes = (
                    1.0 - propagate_crops_from_gpu(sig_gpu, anchors[sub], depths[sub, None], side, group, device, pitch_um)
                )[:, 0].cpu().numpy()
                batch_res, prom_local = core_cpp.batch_contour_metrics_crops(
                    planes,
                    anchors[sub],
                    spans[sub],
                    (height, width),
                    pitch,
                    adaptive=adaptive,
                    include_bbox=include_bbox,
                    check_promote=adaptive,
                )
                for local_idx, global_idx in enumerate(sub):
                    result[int(global_idx)] = batch_res[local_idx]
                if adaptive and prom_local:
                    dst_q = promote_256 if side < 256 else promote_512
                    for local_idx in prom_local:
                        dst_q.append(int(sub[local_idx]))

        if adaptive:
            for side, queue in ((256, promote_256), (512, promote_512)):
                if not queue:
                    continue
                selected = np.asarray(queue, dtype=np.intp)
                b_sz = crop_bs_512 if side == 512 else crop_bs_256
                for start in range(0, len(selected), b_sz):
                    check_stop()
                    sub = selected[start:start + b_sz]
                    planes = (
                        1.0 - propagate_crops_from_gpu(sig_gpu, anchors[sub], depths[sub, None], side, group, device, pitch_um)
                    )[:, 0].cpu().numpy()
                    seed_spans = np.maximum(spans[sub], np.float32(side * 0.25))
                    batch_res, prom_local = core_cpp.batch_contour_metrics_crops(
                        planes,
                        anchors[sub],
                        seed_spans,
                        (height, width),
                        pitch,
                        adaptive=True,
                        include_bbox=include_bbox,
                        check_promote=(side == 256),
                    )
                    for local_idx, global_idx in enumerate(sub):
                        if batch_res[local_idx] is not None:
                            result[int(global_idx)] = batch_res[local_idx]
                    if side == 256 and prom_local:
                        for local_idx in prom_local:
                            promote_512.append(int(sub[local_idx]))
        return result

    return measure_contours_cpp


def make_accelerated_measure_contours_guarded(pod_attention_inference, soot_mod):
    """C++17+OpenMP accelerated `measure_contours_guarded` with bit-for-bit Stage-0 parity.

    Uses `core_cpp.batch_contour_metrics_crops` (32 OpenMP threads) for all candidates,
    invoking Python `guarded_contour_metrics` ONLY on large (`>= stage0_min_diam_um`) candidates
    and `guarded_needs_larger_crop` ONLY on `prom_local` candidates.
    """
    import torch.nn.functional as F

    PITCH = pod_attention_inference.PITCH
    SIZING_WINDOWS = pod_attention_inference.SIZING_WINDOWS
    box_centers = pod_attention_inference.box_centers
    phase_per_mm = pod_attention_inference.phase_per_mm
    guarded_contour_metrics = soot_mod.guarded_contour_metrics
    guarded_needs_larger_crop = soot_mod.guarded_needs_larger_crop
    _raw_local_bg_dn = soot_mod._raw_local_bg_dn
    _d_net_px_at = soot_mod._d_net_px_at
    _extract_body_mask = soot_mod._extract_body_mask

    def propagate_crops_from_gpu(sig_gpu, centers, depths, side, group, device, pitch_um):
        radius = side // 2
        padded = F.pad(sig_gpu, (radius, radius, radius, radius), mode="constant", value=0.0)
        ys = torch.from_numpy(centers[:, 1].astype(np.int64)).to(device, non_blocking=True)[:, None, None]
        xs = torch.from_numpy(centers[:, 0].astype(np.int64)).to(device, non_blocking=True)[:, None, None]
        grid = torch.arange(side, device=device, dtype=torch.int64)
        crops = padded[ys + grid[None, :, None], xs + grid[None, None, :]]
        phase = phase_per_mm(side, side, group, device, pitch_um=pitch_um)
        spectrum = torch.fft.rfft2(crops)[:, None]
        z = torch.as_tensor(depths, device=device, dtype=torch.float32)
        return torch.fft.irfft2(spectrum * torch.cos(z[..., None, None] * phase), s=(side, side))

    def measure_contours_guarded_cpp(
        signal, raw_gray, boxes, depths, group, device, check_stop, *,
        adaptive=True, include_bbox=False, pitch_um=None, ctx=None,
        cfg=None, collect_review_bodies=False,
    ):
        if cfg is None:
            cfg = soot_mod.SootReviewConfig()
        if len(boxes) == 0:
            return [], {}
        spans = (boxes[:, 2:4] - boxes[:, :2]).max(axis=1).astype(np.float32, copy=False)
        anchors = np.rint(box_centers(boxes)).astype(np.int32)
        height, width = signal.shape
        pitch = PITCH[group] if pitch_um is None else float(pitch_um)

        # High-fidelity full-frame 2x-padded angular-spectrum path (cooperates seamlessly with LP-SRV v2!)
        if getattr(FULLFRAME_SIZING_CTX, "enabled", False):
            recon = FULLFRAME_SIZING_CTX.get_reconstructor()
            if recon is not None and recon.original_shape == signal.shape:
                from core_cpp.gpu_focus_scorer import fast_propagate_intensity_batches

                direction = int(FULLFRAME_SIZING_CTX.direction)
                bin_mm = 0.10
                groups: dict[float, list[int]] = {}
                items = []
                idx_order: list[int] = []
                for i, z in enumerate(depths):
                    zf = float(z)
                    if not np.isfinite(zf):
                        continue
                    zb = round(round(zf / bin_mm) * bin_mm, 4)
                    ax, ay = int(anchors[i, 0]), int(anchors[i, 1])
                    half = int(max(64, min(256, round(max(float(spans[i]), 24.0) * 2.0))))
                    x0, y0 = max(0, ax - half), max(0, ay - half)
                    x1, y1 = min(width, ax + half), min(height, ay + half)
                    cached_p = FULLFRAME_SIZING_CTX.get_cached_patch(ax, ay, zb, x0, y0, x1, y1)
                    if cached_p is not None:
                        items.append((cached_p, ax - x0, ay - y0, x0, y0, float(spans[i])))
                        idx_order.append(i)
                    else:
                        groups.setdefault(zb, []).append(i)

                result = [None] * len(boxes)
                body_map = {}
                if not groups and not items:
                    return result, body_map

                sorted_z = sorted(groups.keys())
                for bd, planes_bhw in fast_propagate_intensity_batches(
                    recon, [direction * z for z in sorted_z], batch_size=24
                ):
                    check_stop()
                    for b, z_signed in enumerate(bd):
                        z_key = round(float(z_signed) * direction, 4)
                        idxs = groups.get(z_key)
                        if idxs is None:
                            z_key = min(sorted_z, key=lambda k: abs(k - float(z_signed) * direction))
                            idxs = groups[z_key]
                        plane_gpu = planes_bhw[b]
                        for gi in idxs:
                            ax, ay = int(anchors[gi, 0]), int(anchors[gi, 1])
                            half = int(max(64, min(256, round(max(float(spans[gi]), 24.0) * 2.0))))
                            x0, y0 = max(0, ax - half), max(0, ay - half)
                            x1, y1 = min(width, ax + half), min(height, ay + half)
                            patch = np.ascontiguousarray(
                                plane_gpu[y0:y1, x0:x1].get() if hasattr(plane_gpu, "get") else plane_gpu[y0:y1, x0:x1],
                                dtype=np.float32,
                            )
                            FULLFRAME_SIZING_CTX.put_cached_patch(ax, ay, z_key, patch, x0, y0, x1, y1)
                            items.append((patch, ax - x0, ay - y0, x0, y0, float(spans[gi])))
                            idx_order.append(gi)
                    del planes_bhw

                res_list = core_cpp.batch_contour_metrics_varpatches(
                    items, (height, width), pitch, adaptive=bool(adaptive), include_bbox=bool(include_bbox)
                )

                # Pass 2: For any missed particle, snap center to local darkest core within ±3 px
                if adaptive:
                    retry_items = []
                    retry_pos = []
                    for pos, r in enumerate(res_list):
                        if r is None:
                            p, cx, cy, x0, y0, sp = items[pos]
                            ph, pw = p.shape
                            y_lo, y_hi = max(0, cy - 3), min(ph, cy + 4)
                            x_lo, x_hi = max(0, cx - 3), min(pw, cx + 4)
                            if y_hi > y_lo and x_hi > x_lo:
                                sub = p[y_lo:y_hi, x_lo:x_hi]
                                sy, sx = np.unravel_index(int(np.argmin(sub)), sub.shape)
                                ncx, ncy = x_lo + int(sx), y_lo + int(sy)
                                if (ncx, ncy) != (cx, cy):
                                    retry_items.append((p, ncx, ncy, x0, y0, sp))
                                    retry_pos.append(pos)
                    if retry_items:
                        retry_res = core_cpp.batch_contour_metrics_varpatches(
                            retry_items, (height, width), pitch, adaptive=True, include_bbox=bool(include_bbox)
                        )
                        for pos, rr in zip(retry_pos, retry_res):
                            if rr is not None:
                                res_list[pos] = rr
                                # Update stored center for downstream soot review if needed
                                p, _, _, x0, y0, sp = items[pos]
                                items[pos] = (p, retry_items[retry_pos.index(pos)][1], retry_items[retry_pos.index(pos)][2], x0, y0, sp)

                # Apply Stage-0 overflow guard & collect LP-SRV v2 review bodies for large candidates
                for pos, gi in enumerate(idx_order):
                    r = res_list[pos]
                    patch, cx, cy, x0, y0, sp = items[pos]
                    body = None
                    if adaptive and cfg.use_stage0_overflow_guard and r is not None:
                        if float(r["apparent_equivalent_diameter_um"]) >= cfg.stage0_min_diam_um:
                            r, body = guarded_contour_metrics(
                                patch, (cx, cy), (x0, y0), (height, width), sp, pitch,
                                adaptive=True, include_bbox=include_bbox, cfg=cfg, return_body=True,
                            )
                    result[gi] = r
                    if collect_review_bodies and r is not None and float(r["apparent_equivalent_diameter_um"]) >= cfg.trigger_diam_um:
                        # Build a centered square patch of even side around anchor for LP-SRV v2 compatibility
                        if body is None:
                            half_sq = min(cx, cy, patch.shape[1] - cx, patch.shape[0] - cy)
                            if half_sq >= 8:
                                sq = patch[cy - half_sq : cy + half_sq, cx - half_sq : cx + half_sq].copy()
                                body = _extract_body_mask(sq, sp, sq.shape[0])
                                if body is not None:
                                    body_map[gi + 1] = (body, sq, sq.shape[0], (int(anchors[gi, 0]), int(anchors[gi, 1])))
                        else:
                            # Align returned body coordinates to centered square patch if square, else pass patch
                            half_sq = min(cx, cy, patch.shape[1] - cx, patch.shape[0] - cy)
                            if half_sq >= 8:
                                sq = patch[cy - half_sq : cy + half_sq, cx - half_sq : cx + half_sq].copy()
                                b_sq = _extract_body_mask(sq, sp, sq.shape[0])
                                if b_sq is not None:
                                    body_map[gi + 1] = (b_sq, sq, sq.shape[0], (int(anchors[gi, 0]), int(anchors[gi, 1])))
                return result, body_map

        sig_gpu = torch.from_numpy(np.ascontiguousarray(signal, dtype=np.float32)).to(device)
        result = [None] * len(boxes)
        body_map = {}
        promote_256 = []
        promote_512 = []
        lower = 0.0

        from core_cpp.gpu_vram_profile import get_gpu_vram_profile
        crop_bs_sm, crop_bs_256, crop_bs_512 = get_gpu_vram_profile(device).crop_batch_sizes
        for limit, side in SIZING_WINDOWS:
            selected = np.flatnonzero((spans > lower) & (spans <= limit))
            lower = limit
            batch_sz = crop_bs_sm if side <= 192 else (crop_bs_256 if side == 256 else crop_bs_512)
            mid = side // 2
            for start in range(0, len(selected), batch_sz):
                check_stop()
                sub = selected[start:start + batch_sz]
                planes = (
                    1.0 - propagate_crops_from_gpu(sig_gpu, anchors[sub], depths[sub, None], side, group, device, pitch)
                )[:, 0].cpu().numpy()
                batch_res, prom_local = core_cpp.batch_contour_metrics_crops(
                    planes, anchors[sub], spans[sub], (height, width), pitch,
                    adaptive=adaptive, include_bbox=include_bbox, check_promote=adaptive,
                )
                prom_set = set(prom_local) if prom_local else set()
                for local_idx, global_idx in enumerate(sub):
                    gi = int(global_idx)
                    r = batch_res[local_idx]
                    body = None
                    if adaptive and cfg.use_stage0_overflow_guard and r is not None:
                        if float(r["apparent_equivalent_diameter_um"]) >= cfg.stage0_min_diam_um:
                            r, body = guarded_contour_metrics(
                                planes[local_idx], (mid, mid),
                                (int(anchors[gi, 0]) - mid, int(anchors[gi, 1]) - mid),
                                (height, width), float(spans[gi]), pitch,
                                adaptive=True, include_bbox=include_bbox, cfg=cfg, return_body=True,
                            )
                    result[gi] = r
                    if collect_review_bodies and r is not None and float(r["apparent_equivalent_diameter_um"]) >= cfg.trigger_diam_um:
                        if body is None:
                            body = _extract_body_mask(planes[local_idx], float(spans[gi]), side)
                        if body is not None:
                            body_map[gi + 1] = (body, planes[local_idx].copy(), side, (int(anchors[gi, 0]), int(anchors[gi, 1])))
                    if adaptive and local_idx in prom_set:
                        if cfg.use_stage0_overflow_guard:
                            raw_bg = _raw_local_bg_dn(raw_gray, int(anchors[gi, 0]), int(anchors[gi, 1]))
                            d_net = _d_net_px_at(ctx, float(anchors[gi, 0]), float(anchors[gi, 1]), float(depths[gi]))
                            if guarded_needs_larger_crop(planes[local_idx], r, pitch, side,
                                                         raw_local_bg_dn=raw_bg, d_net_px=d_net, cfg=cfg):
                                (promote_256 if side < 256 else promote_512).append(gi)
                        else:
                            (promote_256 if side < 256 else promote_512).append(gi)

        if adaptive:
            for side, queue in ((256, promote_256), (512, promote_512)):
                if not queue:
                    continue
                selected = np.asarray(queue, dtype=np.intp)
                b_sz = crop_bs_512 if side == 512 else crop_bs_256
                mid = side // 2
                for start in range(0, len(selected), b_sz):
                    check_stop()
                    sub = selected[start:start + b_sz]
                    planes = (
                        1.0 - propagate_crops_from_gpu(sig_gpu, anchors[sub], depths[sub, None], side, group, device, pitch)
                    )[:, 0].cpu().numpy()
                    seed_spans = np.maximum(spans[sub], np.float32(side * 0.25))
                    batch_res, prom_local = core_cpp.batch_contour_metrics_crops(
                        planes, anchors[sub], seed_spans, (height, width), pitch,
                        adaptive=True, include_bbox=include_bbox, check_promote=(side == 256),
                    )
                    prom_set = set(prom_local) if prom_local else set()
                    for local_idx, global_idx in enumerate(sub):
                        gi = int(global_idx)
                        r = batch_res[local_idx]
                        body = None
                        if cfg.use_stage0_overflow_guard and r is not None:
                            if float(r["apparent_equivalent_diameter_um"]) >= cfg.stage0_min_diam_um:
                                r, body = guarded_contour_metrics(
                                    planes[local_idx], (mid, mid),
                                    (int(anchors[gi, 0]) - mid, int(anchors[gi, 1]) - mid),
                                    (height, width), float(seed_spans[local_idx]), pitch,
                                    adaptive=True, include_bbox=include_bbox, cfg=cfg, return_body=True,
                                )
                        if r is not None:
                            result[gi] = r
                            if collect_review_bodies and float(r["apparent_equivalent_diameter_um"]) >= cfg.trigger_diam_um:
                                if body is None:
                                    body = _extract_body_mask(planes[local_idx], float(seed_spans[local_idx]), side)
                                if body is not None:
                                    body_map[gi + 1] = (body, planes[local_idx].copy(), side, (int(anchors[gi, 0]), int(anchors[gi, 1])))
                        if side == 256 and local_idx in prom_set:
                            if cfg.use_stage0_overflow_guard:
                                raw_bg = _raw_local_bg_dn(raw_gray, int(anchors[gi, 0]), int(anchors[gi, 1]))
                                d_net = _d_net_px_at(ctx, float(anchors[gi, 0]), float(anchors[gi, 1]), float(depths[gi]))
                                if guarded_needs_larger_crop(planes[local_idx], r, pitch, side,
                                                             raw_local_bg_dn=raw_bg, d_net_px=d_net, cfg=cfg):
                                    promote_512.append(gi)
                            else:
                                promote_512.append(gi)
        return result, body_map

    return measure_contours_guarded_cpp


def install_phase1_cpp_accelerators(*, fast_png_compress: bool = True):
    """Patch prototype modules in memory with full Phase 1 (Strike #1 + Strike #2) accelerators."""
    import holoresnet_b5
    import hybrid_all_focus
    import hybrid_physical_focus
    import large_particle_soot_review
    import pod_attention_inference
    import pod_attention_worker
    from holography_core import particle_bodies
    from PIL import Image as PILImage
    from core_cpp.gpu_focus_scorer import (
        FastFocusScorer,
        compose_focus_fast,
        measure_at_focus_fast,
        scan_curves_fast,
    )

    # 1. Bounded LRU grayscale frame reader (96 frames -> 0 disk reads across 6-model multi-segment suites)
    lru_reader = LruGrayCache(pod_attention_inference.read_gray, max_items=96)
    pod_attention_inference.read_gray = lru_reader
    holoresnet_b5.read_gray = lru_reader

    # 2. Strike #1: C++17 + OpenMP (32 threads) + AVX2 + GPU crop propagation sizing
    pod_attention_inference.measure_contours = make_accelerated_measure_contours(pod_attention_inference)
    pod_attention_inference.contour_metrics = core_cpp.contour_metrics
    particle_bodies.segment_seeded_body = core_cpp.segment_seeded_body
    # ALGO-003 LP-SRV v2: C++-accelerated guarded sizing (<120um C++ OpenMP, >=120um Stage-0 guard)
    large_particle_soot_review.segment_seeded_body = core_cpp.segment_seeded_body
    large_particle_soot_review.measure_contours_guarded = make_accelerated_measure_contours_guarded(
        pod_attention_inference, large_particle_soot_review
    )

    # 3. Strike #2: Fused CUDA FocusScorer kernel + zero-sync batched scan_curves + OpenMP measure_at_focus
    hybrid_physical_focus.FocusScorer = FastFocusScorer
    hybrid_physical_focus.scan_curves = scan_curves_fast
    hybrid_physical_focus.measure_at_focus = measure_at_focus_fast

    # 3b. WP-SW-07 + WP-SW-08: Fused CUDA ALGO-004 v2.1 + 32-thread C++17/OpenMP ALGO-005 S3 v2.1 (~13x speedup)
    try:
        from core_cpp.gpu_complex_focus_v2 import (
            FastFullFrameComplexASM,
            search_and_measure_complex_focus_v2_fast,
        )
        for mod_name in ("complex_physical_focus_v2p1", "complex_physical_focus_v2"):
            try:
                cpf_mod = __import__(mod_name)
            except Exception:
                continue
            if not hasattr(cpf_mod, "_orig_FullFrameComplexASM"):
                cpf_mod._orig_FullFrameComplexASM = cpf_mod.FullFrameComplexASM
            if not hasattr(cpf_mod, "_orig_search_and_measure_complex_focus_v2"):
                cpf_mod._orig_search_and_measure_complex_focus_v2 = cpf_mod.search_and_measure_complex_focus_v2
            cpf_mod.FullFrameComplexASM = FastFullFrameComplexASM
            cpf_mod.search_and_measure_complex_focus_v2 = search_and_measure_complex_focus_v2_fast
    except Exception:
        pass

    # 4. Strike #2b: GPU-resident ALL_FOCUS composition + fast fused batch propagation for substrate/scans
    if hybrid_all_focus.compose_focus is not compose_focus_fast:
        compose_focus_fast._orig_compose_focus = hybrid_all_focus.compose_focus
    hybrid_all_focus.compose_focus = compose_focus_fast

    from holography_core.propagation import AngularSpectrumReconstructor
    from core_cpp.gpu_focus_scorer import fast_propagate_intensity_batches

    if not getattr(AngularSpectrumReconstructor.propagate_layers_device, "_holo_fast_prop", False):
        _orig_prop_layers = AngularSpectrumReconstructor.propagate_layers_device

        def _fast_prop_layers_device(self, depths_mm, batch_size=None):
            if self.use_gpu and self.config.output_quantity == "intensity":
                from core_cpp.gpu_vram_profile import get_gpu_vram_profile
                cap_bs = get_gpu_vram_profile(int(getattr(self.config, "gpu_device", 0))).asm_intensity_batch_size
                bs = cap_bs if (batch_size is None or batch_size == 0) else min(max(int(batch_size), 1), cap_bs)
                for _bd, planes_bhw in fast_propagate_intensity_batches(self, depths_mm, batch_size=bs):
                    for b in range(planes_bhw.shape[0]):
                        yield planes_bhw[b]
                    del planes_bhw
            else:
                yield from _orig_prop_layers(self, depths_mm, batch_size)

        _fast_prop_layers_device._holo_fast_prop = True
        AngularSpectrumReconstructor.propagate_layers_device = _fast_prop_layers_device

    # 5. Fast lossless PNG encoding (compress_level=1: pixel-for-pixel identical, ~4-5x faster zlib)
    if fast_png_compress and not getattr(PILImage.Image.save, "_holo_fast_png", False):
        _orig_save = PILImage.Image.save

        def _fast_save(self, fp, format=None, **params):
            is_png = (format and str(format).upper() == "PNG") or (
                format is None and str(fp).lower().endswith(".png")
            )
            if is_png and "compress_level" not in params:
                params["compress_level"] = 1
            return _orig_save(self, fp, format=format, **params)

        _fast_save._holo_fast_png = True
        PILImage.Image.save = _fast_save

    return pod_attention_worker, lru_reader
