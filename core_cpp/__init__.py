"""Python wrapper around the C++17 + OpenMP `_holoresnet_core` extension."""

from __future__ import annotations

import math
import cv2
import numpy as np

from . import _holoresnet_core as _core


def _attach_circularity(rec: dict | None) -> dict | None:
    if rec is None:
        return None
    mask = rec.pop("_mask", None)
    is_sub = rec.pop("_is_subpixel", False)
    scale_factor = rec.pop("_scale_factor", None)
    if mask is not None:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if contours:
            perimeter = cv2.arcLength(max(contours, key=cv2.contourArea), True)
            if scale_factor is not None:
                perimeter /= float(scale_factor)
            elif is_sub:
                perimeter /= 4.0
            area_px = rec["apparent_area_px"]
            rec["circularity"] = min(1.0, 4.0 * math.pi * area_px / (perimeter ** 2)) if perimeter > 0 else None
        else:
            rec["circularity"] = None
    return rec


def get_omp_max_threads() -> int:
    return int(_core.get_omp_max_threads())


def segment_seeded_body(image, center, diameter, polarity=-1, *, contrast_scale=1.0):
    arr = np.ascontiguousarray(image, dtype=np.float32)
    return _core.segment_seeded_body(arr, int(center[0]), int(center[1]), float(diameter), int(polarity), float(contrast_scale))


def contour_metrics(plane, center, offset, shape, nominal, pitch, *, adaptive=False, include_bbox=False):
    arr = np.ascontiguousarray(plane, dtype=np.float32)
    rec = _core.contour_metrics_single(
        arr,
        int(center[0]),
        int(center[1]),
        int(offset[0]),
        int(offset[1]),
        int(shape[0]),
        int(shape[1]),
        float(nominal),
        float(pitch),
        bool(adaptive),
        bool(include_bbox),
    )
    return _attach_circularity(rec) if include_bbox else rec


def batch_contour_metrics_crops(
    planes_nhw: np.ndarray,
    anchors_n2: np.ndarray,
    spans_n: np.ndarray,
    shape: tuple[int, int],
    pitch: float,
    *,
    adaptive: bool = True,
    include_bbox: bool = False,
    check_promote: bool = True,
):
    planes_c = np.ascontiguousarray(planes_nhw, dtype=np.float32)
    anchors_c = np.ascontiguousarray(anchors_n2, dtype=np.int32)
    spans_c = np.ascontiguousarray(spans_n, dtype=np.float32)
    results, promote_local = _core.batch_contour_metrics_crops(
        planes_c,
        anchors_c,
        spans_c,
        int(shape[0]),
        int(shape[1]),
        float(pitch),
        bool(adaptive),
        bool(include_bbox),
        bool(check_promote),
    )
    if include_bbox:
        results = [_attach_circularity(r) for r in results]
    return results, list(promote_local)


def batch_contour_metrics_frame(
    full_plane_hw: np.ndarray,
    centers_n2: np.ndarray,
    spans_n: np.ndarray,
    pitch: float,
    *,
    adaptive: bool = True,
    include_bbox: bool = False,
):
    plane_c = np.ascontiguousarray(full_plane_hw, dtype=np.float32)
    centers_c = np.ascontiguousarray(centers_n2, dtype=np.int32)
    spans_c = np.ascontiguousarray(spans_n, dtype=np.float32)
    results = _core.batch_contour_metrics_frame(
        plane_c,
        centers_c,
        spans_c,
        float(pitch),
        bool(adaptive),
        bool(include_bbox),
    )
    if include_bbox:
        results = [_attach_circularity(r) for r in results]
    return results


def batch_contour_metrics_varpatches(
    items: list[tuple[np.ndarray, int, int, int, int, float]],
    shape: tuple[int, int],
    pitch: float,
    *,
    adaptive: bool = True,
    include_bbox: bool = False,
):
    if not items:
        return []
    results = _core.batch_contour_metrics_varpatches(
        items,
        int(shape[0]),
        int(shape[1]),
        float(pitch),
        bool(adaptive),
        bool(include_bbox),
    )
    if include_bbox:
        results = [_attach_circularity(r) for r in results]
    return results


def batch_complex_morph_sizing(
    items: list,
    shape: tuple[int, int],
    pitch: float,
    *,
    include_bbox: bool = True,
    review_trigger_um: float = 100.0,
    enable_ws_guard: bool = True,
    valley_ratio: float = 0.88,
    return_ws_stats: bool = False,
):
    """32-thread C++17+OpenMP batch ALGO-005 S3 v2.1 complex morphological sizing (with D1-D4 WS guards)."""
    if not items:
        if return_ws_stats:
            return [], [], {"blocked_d1_outside": 0, "blocked_d3_bisector": 0, "blocked_d4_no_valley": 0}
        return [], []
    out = _core.batch_complex_morph_sizing(
        items,
        int(shape[0]),
        int(shape[1]),
        float(pitch),
        bool(include_bbox),
        float(review_trigger_um),
        bool(enable_ws_guard),
        float(valley_ratio),
        bool(return_ws_stats),
    )
    if return_ws_stats:
        results, fallback_idx, ws_stats = out
    else:
        results, fallback_idx = out
        ws_stats = None
    if include_bbox:
        results = [_attach_circularity(r) for r in results]
    if return_ws_stats:
        return results, list(fallback_idx), dict(ws_stats)
    return results, list(fallback_idx)
