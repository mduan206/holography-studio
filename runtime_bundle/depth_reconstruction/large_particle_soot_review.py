"""ALGO-003: Large-Particle Soot-Rejection Verifier (`LP-SRV`) & Guarded Dark-Shadow Overflow Breaker.

Physics-interpretable, zero-weight-modification post-processing module for HoloResNet v4 Dual-PGA
(compatible with both `learned` and `particles` focus modes).

Four orthogonal physical pillars:
  0. Stage 0 — Guarded Dark-Shadow Overflow Breaker (inside adaptive contour promotion & scale selection):
     Prevents weak candidates in dark soot belts from blindly escalating to 256/512 crops and
     swallowing continuous dark backgrounds (`outer_dark_frac` + local-ring background anchoring +
     compact-core preference against diffuse gray soot skirts).
  1. Pillar 1 — Local Optical Opacity & Unblurred Boundary Normal Sharpness (`E_edge`):
     Morphology-agnostic (preserves irregular `agglomerate` and `twisted_ligament` real particles).
  2. Pillar 2 — Dark-Sea Connected Exterior Overflow (`E_ovf`):
     Detects contours carved out of a continuous dark soot cloud vs isolated dark particles.
  3. Pillar 3 — GPU-Vectorized Contour-Band Axial Focus Prominence & Single-Frame 20-Slab Entropy (`E_axial`):
     Adapts to giant-particle DOF physics via contour-rim Tenengrad over `z ± Δz_scan`.
  4. Pillar 4 — PGA Physical Context & Frozen Network Head Discrepancy (`E_pga_net`):
     Uses zero-cost outputs already computed by `v4_dual_pga` (`alpha_pod`, `bg_dn`, `scale_20`,
     `vote_20`, `3d_20`) as a risk-stratified modulator (never rejects purely on dark background).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy import ndimage
import torch
import torch.nn.functional as F

from holography_core.particle_bodies import segment_seeded_body
from holography_core.particles import _feret_diameters_px
from pod_attention_inference import (
    ADAPTIVE_SCALES_PX,
    PITCH,
    SIZING_WINDOWS,
    _fourier_4x_subpixel_metrics,
    _needs_larger_crop,
    _score_seeded_body,
    box_centers,
    contour_metrics,
    phase_per_mm,
    propagate_crops,
)

SOOT_REVIEW_VERSION = "algo003_lpsrv_v2"
SOOT_REVIEW_FIELDS = (
    "large_review_triggered",
    "large_review_status",
    "soot_score",
    "local_contrast_norm",
    "outer_dark_frac_global",
    "scale_inflation_ratio",
    "axial_tenengrad_prominence",
)


def _ramp(x: float, lo: float, hi: float) -> float:
    if hi <= lo:
        return 1.0 if x >= hi else 0.0
    return float(min(1.0, max(0.0, (x - lo) / (hi - lo))))


@dataclass(frozen=True)
class SootReviewConfig:
    """Configurable parameters for LP-SRV (locked v2 calibration from ALGO-003)."""
    enabled: bool = True
    # Trigger strictly on physical diameter >= 100 um (magnification-invariant: never touches 45-99 um at CF4/8x)
    trigger_diam_um: float = 100.0
    # Module switches
    use_stage0_overflow_guard: bool = True
    use_edge_sharpness: bool = True
    use_axial_focus: bool = True
    use_pga_net_coupling: bool = True
    # Stage 0 dark-shadow promotion & scale overflow thresholds
    promote_border_dark_thr: float = 0.82
    promote_center_core_max: float = 0.68
    stage0_min_diam_um: float = 120.0
    stage0_ovf_global_max: float = 0.72
    stage0_ovf_local_max: float = 0.27
    stage0_ovf_contrast_floor: float = 0.46
    # Stage 1 fast-pass criteria (skip EDT + GPU axial scan for unambiguously clean sharp particles)
    fast_pass_conf: float = 0.50
    fast_pass_contrast: float = 0.52
    fast_pass_ovf_global: float = 0.55
    fast_pass_ovf_local: float = 0.16
    fast_pass_soot_hazard: float = 0.40
    fast_pass_scale_infl: float = 3.5
    # Stage 2 physical rejection thresholds
    hard_ghost_contrast_max: float = 0.24
    hard_ghost_edge_step_max: float = 0.24
    combined_reject_threshold: float = 0.47
    high_conf_reject_threshold: float = 0.58


def parse_soot_review_options(option, *, default_enabled: bool = True) -> SootReviewConfig:
    """Parse boolean or dict option from Hybrid job config into a `SootReviewConfig`."""
    if option is None:
        return SootReviewConfig(enabled=default_enabled, use_stage0_overflow_guard=default_enabled)
    if isinstance(option, bool):
        return SootReviewConfig(enabled=option, use_stage0_overflow_guard=option)
    if isinstance(option, dict):
        enabled = bool(option.get("enabled", default_enabled))
        kwargs = {k: v for k, v in option.items() if k in SootReviewConfig.__dataclass_fields__}
        kwargs["enabled"] = enabled
        if "use_stage0_overflow_guard" not in kwargs:
            kwargs["use_stage0_overflow_guard"] = enabled
        return SootReviewConfig(**kwargs)
    raise ValueError("large_particle_soot_review 配置必须为布尔值或字典。")


# ---------------------------------------------------------------------------
# Stage 0: Guarded Dark-Shadow Overflow Breaker for Adaptive Contour Sizing
# ---------------------------------------------------------------------------

def _body_overflow_metrics(plane: np.ndarray, body, plane_bg: float) -> Tuple[float, float, float, float]:
    """Fast local contrast, local outer dark fraction, global outer dark fraction, and local-anchored score."""
    (x0, y0, x1, y1), mask = body
    area = int(mask.sum())
    eq_d = 2.0 * math.sqrt(area / math.pi)
    outer_r = max(2, min(28, int(round(0.30 * eq_d))))
    h, w = plane.shape
    rx0, ry0 = max(0, x0 - outer_r), max(0, y0 - outer_r)
    rx1, ry1 = min(w, x1 + outer_r), min(h, y1 + outer_r)
    roi = plane[ry0:ry1, rx0:rx1]
    m_loc = np.zeros(roi.shape, dtype=np.uint8)
    m_loc[y0 - ry0:y1 - ry0, x0 - rx0:x1 - rx0] = mask.astype(np.uint8)

    k_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * outer_r + 1, 2 * outer_r + 1))
    k_3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ring_out = (cv2.dilate(m_loc, k_out) > 0) & (m_loc == 0)
    rim_out = (cv2.dilate(m_loc, k_3) > 0) & (m_loc == 0)
    eroded = cv2.erode(m_loc, k_3) > 0
    rim_in = (m_loc > 0) & (~eroded)
    if not rim_in.any():
        rim_in = m_loc > 0

    g_denom = max(float(plane_bg), 1e-6)
    bg_val = float(np.median(roi[ring_out])) if ring_out.any() else g_denom
    core_mean = float(np.mean(roi[m_loc > 0]))
    l_denom = max(bg_val, 0.25 * g_denom, 1e-6)
    local_contrast = max(0.0, (bg_val - core_mean) / l_denom)
    edge_step = max(0.0, (float(np.mean(roi[rim_out])) - float(np.mean(roi[rim_in]))) / l_denom) if rim_out.any() else 0.0

    if ring_out.any():
        ring_px = roi[ring_out]
        thr_loc = bg_val - 0.35 * max(bg_val - core_mean, 0.05 * g_denom)
        thr_glob = g_denom - 0.35 * max(g_denom - core_mean, 0.05 * g_denom)
        ovf_loc = float((ring_px <= thr_loc).mean())
        ovf_glob = float((ring_px <= thr_glob).mean())
    else:
        ovf_loc, ovf_glob = 1.0, 1.0

    score = local_contrast * (0.5 + edge_step) * max(0.15, 1.0 - 0.85 * ovf_loc)
    return local_contrast, ovf_loc, ovf_glob, score


def guarded_needs_larger_crop(
    plane: np.ndarray,
    res: Optional[dict],
    pitch: float,
    side: int,
    *,
    raw_local_bg_dn: Optional[float] = None,
    d_net_px: Optional[float] = None,
    cfg: SootReviewConfig = SootReviewConfig(),
) -> bool:
    """Guarded replacement for `_needs_larger_crop` preventing blind 256/512 soot promotion."""
    if not cfg.use_stage0_overflow_guard:
        return _needs_larger_crop(plane, res, pitch, side)
    if side >= 512:
        return False

    if res is not None and res["longest_diameter_um"] / pitch > 0.38 * side:
        return True

    mid = side // 2
    p90 = float(np.percentile(plane, 90))
    p50 = float(np.percentile(plane, 50))
    center_val = float(np.median(plane[max(0, mid - 2):mid + 3, max(0, mid - 2):mid + 3]))
    if center_val >= 0.82 * p90:
        return False

    in_dark_belt = (raw_local_bg_dn is not None and raw_local_bg_dn < 90.0) or (p50 < 0.78 * p90)
    net_wants_large = (d_net_px is not None and d_net_px >= 0.25 * side)

    b = min(10, max(3, side // 12))
    border = np.ones((side, side), dtype=bool)
    border[b:-b, b:-b] = False
    border_dark = float((plane[border] < cfg.promote_border_dark_thr * p90).mean()) > 0.12

    if res is not None:
        cur_span_px = float(res["longest_diameter_um"]) / pitch
        if border_dark:
            if not in_dark_belt:
                return True
            if center_val < 0.55 * p90:
                return True
            if net_wants_large and center_val < cfg.promote_center_core_max * p90:
                return True
            if cur_span_px > 0.28 * side and center_val < 0.65 * p90:
                return True
        return False

    r_mid = max(6, side // 5)
    mid_disk = plane[max(0, mid - r_mid):mid + r_mid + 1, max(0, mid - r_mid):mid + r_mid + 1]
    mid_med = float(np.median(mid_disk))
    if not in_dark_belt:
        return mid_med < 0.84 * p90
    return (mid_med < 0.74 * p90) and (net_wants_large or (p90 - mid_med) > 0.20 * max(p90, 1e-4))


def guarded_contour_metrics(
    plane: np.ndarray,
    center: Tuple[int, int],
    offset: Tuple[int, int],
    shape: Tuple[int, int],
    nominal: float,
    pitch: float,
    *,
    adaptive: bool = True,
    include_bbox: bool = True,
    cfg: SootReviewConfig = SootReviewConfig(),
    return_body: bool = False,
):
    """Contour sizing with Stage 0 dark-shadow overflow breaker on oversized adaptive scales."""
    if not (adaptive and cfg.use_stage0_overflow_guard):
        res = contour_metrics(plane, center, offset, shape, nominal, pitch, adaptive=adaptive, include_bbox=include_bbox)
        return (res, None) if return_body else res

    height, width = shape
    mid = min(*center, plane.shape[1] - center[0], plane.shape[0] - center[1])
    if mid <= 2:
        return (None, None) if return_body else None
    limit = (mid - 2) / 0.9
    candidates = sorted(
        {*(s for s in ADAPTIVE_SCALES_PX if s <= limit), *([float(nominal)] if float(nominal) <= limit else [])}
    )
    plane_bg = float(np.percentile(plane, 85))
    cx, cy = int(center[0]), int(center[1])
    core_min = float(plane[max(0, cy - 2):cy + 3, max(0, cx - 2):cx + 3].min())
    if core_min >= 0.96 * plane_bg:
        candidates = [s for s in candidates if s <= 18.0]

    body, best_score = None, -1.0
    compact_body, compact_score, compact_loc_c = None, -1.0, 0.0
    overflow_clipped = False

    for span in candidates:
        cand = segment_seeded_body(plane, center, span, polarity=-1)
        if cand is None:
            continue
        loc_c, ovf_loc, ovf_glob, sc = _body_overflow_metrics(plane, cand, plane_bg)
        (_, _, _, _), bmask = cand
        cand_eq_px = 2.0 * math.sqrt(int(bmask.sum()) / math.pi)
        cand_eq_um = cand_eq_px * pitch

        is_large_scale = (cand_eq_um >= cfg.stage0_min_diam_um)
        if is_large_scale:
            severe_glob_overflow = (ovf_glob > cfg.stage0_ovf_global_max and loc_c < cfg.stage0_ovf_contrast_floor)
            severe_loc_overflow = (ovf_loc > cfg.stage0_ovf_local_max and loc_c < cfg.stage0_ovf_contrast_floor + 0.02)
            severe_ghost = (loc_c < cfg.hard_ghost_contrast_max)
            skirt_swallow = (
                cand_eq_um >= 150.0 and loc_c < 0.43
                and compact_body is not None and compact_loc_c >= loc_c + 0.10
            )
            if severe_glob_overflow or severe_loc_overflow or severe_ghost or skirt_swallow:
                overflow_clipped = True
                continue
        else:
            if compact_body is None or sc > compact_score + 1e-5:
                compact_body, compact_score, compact_loc_c = cand, sc, loc_c

        if body is None or sc > best_score + 1e-5:
            body, best_score = cand, sc

    if body is None and compact_body is not None:
        body = compact_body

    if body is None:
        if not overflow_clipped and (plane_bg - core_min) / max(abs(plane_bg), 1e-6) >= 0.08:
            sub = _fourier_4x_subpixel_metrics(plane, center, offset, shape, pitch, include_bbox=include_bbox)
            return (sub, None) if return_body else sub
        return (None, None) if return_body else None

    eq_px_1x = 2.0 * float(np.sqrt(int(body[1].sum()) / np.pi))
    if eq_px_1x < 5.2:
        sub_res = _fourier_4x_subpixel_metrics(plane, center, offset, shape, pitch, include_bbox=include_bbox)
        if sub_res is not None:
            return (sub_res, body) if return_body else sub_res

    (x0, y0, x1, y1), mask = body
    offset_x, offset_y = offset
    if x0 + offset_x < 0 or y0 + offset_y < 0 or x1 + offset_x > width or y1 + offset_y > height:
        return (None, None) if return_body else None
    rows, columns = np.nonzero(mask)
    area = len(rows)
    long_px, short_px = _feret_diameters_px(mask)
    result = dict(
        centroid_x_px=float(columns.mean() + x0 + offset_x + 0.5),
        centroid_row_px_from_top=float(rows.mean() + y0 + offset_y + 0.5),
        apparent_area_px=area,
        apparent_area_um2=area * pitch ** 2,
        apparent_equivalent_diameter_um=2.0 * math.sqrt(area / math.pi) * pitch,
        longest_diameter_um=long_px * pitch,
        shortest_diameter_um=short_px * pitch,
    )
    if include_bbox:
        contour, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        perimeter = cv2.arcLength(max(contour, key=cv2.contourArea), True)
        result.update(
            contour_left_px=int(x0 + offset_x),
            contour_top_px=int(y0 + offset_y),
            contour_right_px=int(x1 + offset_x),
            contour_bottom_px=int(y1 + offset_y),
            circularity=min(1.0, 4.0 * math.pi * area / perimeter ** 2) if perimeter > 0 else None,
        )
    return (result, body) if return_body else result


def _raw_local_bg_dn(gray: np.ndarray, x: int, y: int, half: int = 32) -> float:
    h, w = gray.shape
    patch = gray[max(0, y - half):min(h, y + half), max(0, x - half):min(w, x + half)]
    return float(np.median(patch)) if patch.size else 128.0


def _d_net_px_at(ctx: Optional[dict], x: float, y: float, z_mm: float) -> Optional[float]:
    if not ctx or ctx.get("scale_20") is None:
        return None
    sc20 = ctx["scale_20"]
    k_dim, h2, w2 = sc20.shape
    xs2 = int(np.clip(round(x / 2.0 - 0.5), 0, w2 - 1))
    ys2 = int(np.clip(round(y / 2.0 - 0.5), 0, h2 - 1))
    z_min = float(ctx.get("z_min_mm", 0.0))
    z_max = float(ctx.get("z_max_mm", 100.0))
    slab_mm = max((z_max - z_min) / max(k_dim, 1), 1e-3)
    k_idx = int(np.clip(int((z_mm - z_min) / slab_mm), 0, k_dim - 1))
    return float(10.0 * math.exp(float(np.clip(sc20[k_idx, ys2, xs2], -1.8, 3.0))))


def _extract_body_mask(plane: np.ndarray, nominal_span: float, side: int):
    mid = side // 2
    limit = (mid - 2) / 0.9
    candidates = sorted(
        {*(s for s in ADAPTIVE_SCALES_PX if s <= limit), *([float(nominal_span)] if float(nominal_span) <= limit else [])}
    )
    plane_bg = float(np.percentile(plane, 85))
    core_min = float(plane[max(0, mid - 2):mid + 3, max(0, mid - 2):mid + 3].min())
    if core_min >= 0.96 * plane_bg:
        candidates = [s for s in candidates if s <= 18.0]
    body, best_score = None, -1.0
    for sp in candidates:
        cand = segment_seeded_body(plane, (mid, mid), sp, polarity=-1)
        if cand is None:
            continue
        sc = _score_seeded_body(plane, cand, plane_bg)
        if body is None or sc > best_score + 1e-5:
            body, best_score = cand, sc
    return body


def measure_contours_guarded(
    signal: np.ndarray,
    raw_gray: np.ndarray,
    boxes: np.ndarray,
    depths: np.ndarray,
    group: str,
    device: torch.device,
    check_stop: Callable[[], None],
    *,
    adaptive: bool = True,
    include_bbox: bool = False,
    pitch_um: Optional[float] = None,
    ctx: Optional[dict] = None,
    cfg: SootReviewConfig = SootReviewConfig(),
    collect_review_bodies: bool = False,
) -> Tuple[List[Optional[dict]], Dict[int, Tuple[object, np.ndarray, int, Tuple[int, int]]]]:
    """Drop-in guarded contour sizing wrapper (Stage 0 overflow breaker + large-body collector)."""
    spans = (boxes[:, 2:4] - boxes[:, :2]).max(axis=1)
    anchors = np.rint(box_centers(boxes)).astype(int)
    height, width = signal.shape
    pitch = PITCH[group] if pitch_um is None else float(pitch_um)
    result: List[Optional[dict]] = [None] * len(boxes)
    body_map: Dict[int, Tuple[object, np.ndarray, int, Tuple[int, int]]] = {}
    promote_256: List[int] = []
    promote_512: List[int] = []
    lower = 0.0

    for limit, side in SIZING_WINDOWS:
        selected = np.flatnonzero((spans > lower) & (spans <= limit))
        lower = limit
        for start in range(0, len(selected), 24):
            check_stop()
            sub = selected[start:start + 24]
            planes = (1.0 - propagate_crops(signal, anchors[sub], depths[sub, None], side, group, device, pitch_um=pitch))
            for i_idx, plane in zip(sub, planes[:, 0].cpu().numpy(), strict=True):
                i = int(i_idx)
                mid = side // 2
                res, body = guarded_contour_metrics(
                    plane, (mid, mid), (int(anchors[i, 0]) - mid, int(anchors[i, 1]) - mid),
                    (height, width), float(spans[i]), pitch,
                    adaptive=adaptive, include_bbox=include_bbox, cfg=cfg, return_body=True,
                )
                result[i] = res
                if collect_review_bodies and res is not None and float(res["apparent_equivalent_diameter_um"]) >= cfg.trigger_diam_um:
                    if body is None:
                        body = _extract_body_mask(plane, float(spans[i]), side)
                    if body is not None:
                        body_map[i + 1] = (body, plane.copy(), side, (int(anchors[i, 0]), int(anchors[i, 1])))
                if adaptive:
                    raw_bg = _raw_local_bg_dn(raw_gray, int(anchors[i, 0]), int(anchors[i, 1]))
                    d_net = _d_net_px_at(ctx, float(anchors[i, 0]), float(anchors[i, 1]), float(depths[i]))
                    if guarded_needs_larger_crop(plane, res, pitch, side, raw_local_bg_dn=raw_bg, d_net_px=d_net, cfg=cfg):
                        (promote_256 if side < 256 else promote_512).append(i)

    if adaptive:
        for side, queue in ((256, promote_256), (512, promote_512)):
            if not queue:
                continue
            selected = np.asarray(queue, dtype=np.intp)
            for start in range(0, len(selected), 24):
                check_stop()
                sub = selected[start:start + 24]
                planes = (1.0 - propagate_crops(signal, anchors[sub], depths[sub, None], side, group, device, pitch_um=pitch))
                for i_idx, plane in zip(sub, planes[:, 0].cpu().numpy(), strict=True):
                    i = int(i_idx)
                    mid = side // 2
                    seed_span = max(float(spans[i]), side * 0.25)
                    res, body = guarded_contour_metrics(
                        plane, (mid, mid), (int(anchors[i, 0]) - mid, int(anchors[i, 1]) - mid),
                        (height, width), seed_span, pitch,
                        adaptive=True, include_bbox=include_bbox, cfg=cfg, return_body=True,
                    )
                    if res is not None:
                        result[i] = res
                        if collect_review_bodies and float(res["apparent_equivalent_diameter_um"]) >= cfg.trigger_diam_um:
                            if body is None:
                                body = _extract_body_mask(plane, seed_span, side)
                            if body is not None:
                                body_map[i + 1] = (body, plane.copy(), side, (int(anchors[i, 0]), int(anchors[i, 1])))
                    if side == 256:
                        raw_bg = _raw_local_bg_dn(raw_gray, int(anchors[i, 0]), int(anchors[i, 1]))
                        d_net = _d_net_px_at(ctx, float(anchors[i, 0]), float(anchors[i, 1]), float(depths[i]))
                        if guarded_needs_larger_crop(plane, res, pitch, side, raw_local_bg_dn=raw_bg, d_net_px=d_net, cfg=cfg):
                            promote_512.append(i)
    return result, body_map


def build_review_bodies_at_depths(
    signal: np.ndarray,
    records: Sequence[dict],
    group: str,
    pitch: float,
    device: torch.device,
    cfg: SootReviewConfig = SootReviewConfig(),
) -> Dict[int, Tuple[object, np.ndarray, int, Tuple[int, int]]]:
    """Build local reconstructed planes & masks for large particles sized by `measure_at_focus` (`particles` mode)."""
    body_map: Dict[int, Tuple[object, np.ndarray, int, Tuple[int, int]]] = {}
    by_side = defaultdict(list)
    for rec in records:
        if not rec.get("measurement_valid"):
            continue
        d_um = float(rec.get("apparent_equivalent_diameter_um") or 0.0)
        z_mm = rec.get("reconstruction_z_mm")
        if d_um < cfg.trigger_diam_um or z_mm is None:
            continue
        sp_px = float(rec.get("longest_diameter_um") or d_um) / max(pitch, 1e-6)
        side = 128 if sp_px <= 56 else (192 if sp_px <= 95 else (256 if sp_px <= 130 else 512))
        by_side[side].append((rec, sp_px))

    if not by_side:
        return body_map

    for side, items in by_side.items():
        anchors = np.array(
            [[int(round(r["detection_x_px"])), int(round(r["detection_row_px_from_top"]))] for r, _ in items],
            dtype=np.int64,
        )
        depths = np.array([[float(r["reconstruction_z_mm"])] for r, _ in items], dtype=np.float32)
        planes = (1.0 - propagate_crops(signal, anchors, depths, side, group, device, pitch_um=pitch))[:, 0].cpu().numpy()
        for (rec, sp_px), pl, anc in zip(items, planes, anchors, strict=True):
            body = _extract_body_mask(pl, sp_px, side)
            if body is not None:
                body_map[rec["particle_id"]] = (body, pl, side, (int(anc[0]), int(anc[1])))
    return body_map


# ---------------------------------------------------------------------------
# Stage 1 + Stage 2: Physical Large-Particle Soot-Rejection Verifier (LP-SRV)
# ---------------------------------------------------------------------------

def _compute_boundary_features(plane: np.ndarray, body, raw_gray: np.ndarray,
                               anchor: Tuple[int, int], side: int) -> dict:
    """Compute unblurred outward-normal edge step, rim gradient concentration, and overflow ratios."""
    (x0, y0, x1, y1), mask = body
    area = int(mask.sum())
    bw, bh = x1 - x0, y1 - y0
    eq_d_px = 2.0 * math.sqrt(area / math.pi)
    eq_r_px = 0.5 * eq_d_px

    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(cnt)
    hull_area = float(cv2.contourArea(hull))
    solidity = float(area / max(hull_area, 1.0))
    perim = float(cv2.arcLength(cnt, True))
    circ = min(1.0, 4.0 * math.pi * area / (perim * perim)) if perim > 0 else 0.0

    pad = max(12, int(round(0.60 * eq_r_px)) + 4)
    h, w = plane.shape
    rx0, ry0 = max(0, x0 - pad), max(0, y0 - pad)
    rx1, ry1 = min(w, x1 + pad), min(h, y1 + pad)
    roi = plane[ry0:ry1, rx0:rx1].astype(np.float32)
    m_full = np.zeros(roi.shape, dtype=bool)
    m_full[y0 - ry0:y1 - ry0, x0 - rx0:x1 - rx0] = mask

    d_out = ndimage.distance_transform_edt(~m_full)
    d_in = ndimage.distance_transform_edt(m_full)
    sdf = d_out - d_in

    r_lo = max(2.0, min(6.0, 0.08 * eq_r_px))
    r_hi = max(8.0, min(36.0, 0.55 * eq_r_px))
    ring_out = (d_out >= r_lo) & (d_out <= r_hi)
    plane_p85 = float(np.percentile(plane, 85))
    ring_med = float(np.median(roi[ring_out])) if ring_out.any() else plane_p85
    core_med = float(np.median(roi[m_full]))
    local_contrast = max(0.0, ring_med - core_med)
    local_contrast_norm = local_contrast / max(abs(ring_med), 0.25 * abs(plane_p85), 1e-4)
    local_vs_global_bg = ring_med / max(abs(plane_p85), 1e-4)

    thr_loc = ring_med - 0.35 * max(local_contrast, 0.05 * abs(plane_p85))
    thr_glob = plane_p85 - 0.35 * max(plane_p85 - core_med, 0.05 * abs(plane_p85))
    outer_dark_frac_local = float((roi[ring_out] <= thr_loc).mean()) if ring_out.any() else 1.0
    outer_dark_frac_global = float((roi[ring_out] <= thr_glob).mean()) if ring_out.any() else 1.0

    gx = cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3) * 0.125
    gy = cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3) * 0.125
    g2 = gx * gx + gy * gy
    rim_band = (d_out <= 2.5) & (d_in <= 2.5)
    non_rim = (d_in > 2.5) | ((d_out > 2.5) & (d_out <= r_hi))
    rim_g2 = float(g2[rim_band].mean()) if rim_band.any() else 0.0
    non_rim_g2 = float(g2[non_rim].mean()) if non_rim.any() else 1e-8
    rim_grad_ratio = rim_g2 / max(non_rim_g2, 1e-8)

    gy_sdf, gx_sdf = np.gradient(ndimage.gaussian_filter(sdf.astype(np.float32), 1.0))
    pts = cnt[:, 0, :]
    n_samp = min(48, len(pts))
    idx_samp = np.linspace(0, len(pts) - 1, n_samp, dtype=int)
    px_s = pts[idx_samp, 0] + (x0 - rx0)
    py_s = pts[idx_samp, 1] + (y0 - ry0)
    nx = gx_sdf[py_s, px_s]
    ny = gy_sdf[py_s, px_s]
    n_norm = np.hypot(nx, ny).clip(1e-6)
    nx /= n_norm
    ny /= n_norm

    s_grid = np.linspace(-5.0, 8.0, 27, dtype=np.float32)
    profiles = ndimage.map_coordinates(
        roi, [py_s[:, None] + ny[:, None] * s_grid[None, :], px_s[:, None] + nx[:, None] * s_grid[None, :]],
        order=1, mode="nearest",
    )
    i_in = np.median(profiles[:, :7], axis=1)
    i_out = np.median(profiles[:, 18:], axis=1)
    step = i_out - i_in
    denom_out = np.maximum(np.abs(i_out), 0.2)
    edge_step_med = float(np.median(step / denom_out))
    edge_pos_frac = float((step > 0.03 * denom_out).mean())

    mid = side // 2
    ox, oy = int(anchor[0]) - mid, int(anchor[1]) - mid
    gx0, gy0 = max(0, x0 + ox - 8), max(0, y0 + oy - 8)
    gx1, gy1 = min(raw_gray.shape[1], x1 + ox + 8), min(raw_gray.shape[0], y1 + oy + 8)
    raw_patch = raw_gray[gy0:gy1, gx0:gx1]
    raw_bg_med = float(np.median(raw_patch)) if raw_patch.size else 0.0
    dark_frac_50 = float((raw_patch < 50).mean()) if raw_patch.size else 1.0

    return {
        "eq_d_px": eq_d_px,
        "solidity": solidity,
        "circularity": circ,
        "fill_ratio": float(area / max(bw * bh, 1)),
        "local_contrast_norm": local_contrast_norm,
        "local_vs_global_bg": local_vs_global_bg,
        "outer_dark_frac_local": outer_dark_frac_local,
        "outer_dark_frac_global": outer_dark_frac_global,
        "rim_grad_ratio": rim_grad_ratio,
        "edge_step_med": edge_step_med,
        "edge_pos_frac": edge_pos_frac,
        "raw_bg_med": raw_bg_med,
        "dark_frac_50": dark_frac_50,
    }


def _sample_pga_net_context(ctx: Optional[dict], x: float, y: float, z_mm: float,
                            bbox_full: Tuple[int, int, int, int], d_eq_px: float) -> dict:
    """Sample zero-cost network head & PGA context features for a large candidate."""
    if not ctx or ctx.get("cls_logits_20") is None:
        return {
            "d_net_px": d_eq_px, "scale_inflation": 1.0,
            "vote_fg_seed": 0.5, "vote_fg_body_mean_k": 0.25,
            "axial_entropy_20": 0.35, "axial_p2_ratio_20": 0.05,
            "bg_dn_med": 120.0, "alpha_pod": 0.5,
        }
    cls20 = ctx["cls_logits_20"]
    sc20 = ctx["scale_20"]
    vfg20 = ctx["vote_fg_20"]
    k_dim, h2, w2 = cls20.shape
    xs2 = int(np.clip(round(x / 2.0 - 0.5), 0, w2 - 1))
    ys2 = int(np.clip(round(y / 2.0 - 0.5), 0, h2 - 1))
    z_min = float(ctx.get("z_min_mm", 0.0))
    z_max = float(ctx.get("z_max_mm", 100.0))
    slab_mm = max((z_max - z_min) / max(k_dim, 1), 1e-3)
    k_idx = int(np.clip(int((z_mm - z_min) / slab_mm), 0, k_dim - 1))

    col = cls20[:, ys2, xs2].astype(np.float64)
    probs = np.exp(col - col.max())
    probs /= max(probs.sum(), 1e-12)
    axial_entropy = float(-(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum() / math.log(k_dim))
    pk_k = int(np.argmax(col))
    non_adj = [i for i in range(k_dim) if abs(i - pk_k) >= 2]
    p2_ratio = float(probs[non_adj].max() / max(probs[pk_k], 1e-12)) if non_adj else 0.0

    log_s = float(np.clip(sc20[k_idx, ys2, xs2], -1.8, 3.0))
    d_net_px = float(10.0 * math.exp(log_s))
    scale_inflation = float(d_eq_px / max(d_net_px, 6.0))

    y0s, y1s = max(0, ys2 - 1), min(h2, ys2 + 2)
    x0s, x1s = max(0, xs2 - 1), min(w2, xs2 + 2)
    vote_fg_seed = float(vfg20[k_idx, y0s:y1s, x0s:x1s].max())

    bx0, by0, bx1, by1 = bbox_full
    sx0, sy0 = max(0, bx0 // 2), max(0, by0 // 2)
    sx1, sy1 = min(w2, max(sx0 + 1, (bx1 + 1) // 2)), min(h2, max(sy0 + 1, (by1 + 1) // 2))
    fg_patch = vfg20[k_idx, sy0:sy1, sx0:sx1]
    vote_fg_body_mean_k = float(fg_patch.mean()) if fg_patch.size else 0.0

    alpha_pod = (float(ctx["alpha_pod_s2"][sy0:sy1, sx0:sx1].mean())
                 if ctx.get("alpha_pod_s2") is not None else 0.5)
    bg_arr = ctx.get("bg_dn")
    if bg_arr is not None:
        bp = bg_arr[max(0, by0):min(bg_arr.shape[0], by1), max(0, bx0):min(bg_arr.shape[1], bx1)]
        bg_dn_med = float(np.median(bp)) if bp.size else 120.0
    else:
        bg_dn_med = 120.0

    return {
        "d_net_px": d_net_px,
        "scale_inflation": scale_inflation,
        "vote_fg_seed": vote_fg_seed,
        "vote_fg_body_mean_k": vote_fg_body_mean_k,
        "axial_entropy_20": axial_entropy,
        "axial_p2_ratio_20": p2_ratio,
        "bg_dn_med": bg_dn_med,
        "alpha_pod": alpha_pod,
    }


_SOBEL_CACHE: Dict[torch.device, Tuple[torch.Tensor, torch.Tensor]] = {}


def _sobel_kernels(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    if device not in _SOBEL_CACHE:
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=device, dtype=torch.float32) * 0.125
        ky = kx.t().contiguous()
        _SOBEL_CACHE[device] = (kx.view(1, 1, 3, 3), ky.view(1, 1, 3, 3))
    return _SOBEL_CACHE[device]


@torch.inference_mode()
def _batch_axial_rim_focus(
    sig_gpu: torch.Tensor,
    items: Sequence[dict],
    group: str,
    pitch: float,
    device: torch.device,
) -> List[dict]:
    """GPU-vectorized contour-band Tenengrad axial focus verification."""
    if not items:
        return []
    dz_half = float(np.clip(10.0 * math.sqrt(pitch / 6.35), 6.0, 12.0))
    offsets = np.arange(-round(dz_half), round(dz_half) + 1, 1.0, dtype=np.float32)
    n_z = len(offsets)
    kx, ky = _sobel_kernels(device)

    out = [None] * len(items)
    by_side = defaultdict(list)
    for idx, it in enumerate(items):
        bx0, by0, bx1, by1 = it["bbox_full"]
        span = max(bx1 - bx0, by1 - by0)
        s_ax = 128 if span <= 64 else (192 if span <= 110 else 256)
        by_side[s_ax].append(idx)

    for s_ax, indices in by_side.items():
        half = s_ax // 2
        padded = F.pad(sig_gpu, (half, half, half, half), mode="constant", value=0.0)
        phase = phase_per_mm(s_ax, s_ax, group, device, pitch_um=pitch)
        grid = torch.arange(s_ax, device=device, dtype=torch.int64)
        for start in range(0, len(indices), 32):
            sub_idx = indices[start:start + 32]
            B = len(sub_idx)
            centers = np.array([items[k]["center_full"] for k in sub_idx], dtype=np.int64)
            z0s = np.array([items[k]["z_mm"] for k in sub_idx], dtype=np.float32)
            z_lo = np.clip(z0s - dz_half, 0.0, max(0.0, 100.0 - 2.0 * dz_half))
            z_grid = z_lo[:, None] + (offsets - offsets[0])[None, :]

            rim_masks = np.zeros((B, s_ax, s_ax), dtype=np.float32)
            bg_masks = np.zeros((B, s_ax, s_ax), dtype=np.float32)
            valid_b = np.zeros(B, dtype=bool)
            for b_i, k in enumerate(sub_idx):
                it = items[k]
                mask = it["mask"]
                bx0, by0, bx1, by1 = it["bbox_full"]
                cx, cy = centers[b_i]
                ox, oy = int(cx) - half, int(cy) - half
                lx0, ly0, lx1, ly1 = bx0 - ox, by0 - oy, bx1 - ox, by1 - oy
                cx0, cy0, cx1, cy1 = max(0, lx0), max(0, ly0), min(s_ax, lx1), min(s_ax, ly1)
                if cx1 <= cx0 or cy1 <= cy0:
                    continue
                m_u8 = np.zeros((s_ax, s_ax), dtype=np.uint8)
                m_u8[cy0:cy1, cx0:cx1] = mask[cy0 - ly0:cy1 - ly0, cx0 - lx0:cx1 - lx0].astype(np.uint8)
                k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
                k11 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
                k23 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
                rim = (cv2.dilate(m_u8, k7) > 0) ^ (cv2.erode(m_u8, k7) > 0)
                bg = (cv2.dilate(m_u8, k23) > 0) & ~(cv2.dilate(m_u8, k11) > 0)
                if rim.any():
                    rim_masks[b_i] = rim.astype(np.float32) / float(rim.sum())
                    if bg.any():
                        bg_masks[b_i] = bg.astype(np.float32) / float(bg.sum())
                    valid_b[b_i] = True

            ys = torch.from_numpy(centers[:, 1]).to(device, non_blocking=True)[:, None, None]
            xs = torch.from_numpy(centers[:, 0]).to(device, non_blocking=True)[:, None, None]
            crops = padded[ys + grid[None, :, None], xs + grid[None, None, :]]
            spec = torch.fft.rfft2(crops)[:, None]
            zt = torch.from_numpy(z_grid).to(device)
            planes = 1.0 - torch.fft.irfft2(spec * torch.cos(zt[..., None, None] * phase), s=(s_ax, s_ax))
            pl_4d = planes.reshape(B * n_z, 1, s_ax, s_ax)
            gx = F.conv2d(pl_4d, kx, padding=1)
            gy = F.conv2d(pl_4d, ky, padding=1)
            g2 = (gx * gx + gy * gy).view(B, n_z, s_ax, s_ax)

            rim_t = torch.from_numpy(rim_masks).to(device, non_blocking=True)[:, None]
            bg_t = torch.from_numpy(bg_masks).to(device, non_blocking=True)[:, None]
            ten_curves = ((g2 * rim_t).sum(dim=(-2, -1)) - 0.5 * (g2 * bg_t).sum(dim=(-2, -1))).clamp_min(0.0).cpu().numpy()

            for b_i, k in enumerate(sub_idx):
                if not valid_b[b_i]:
                    out[k] = {"ax_ten_prom": 0.0, "ax_ten_flank_ratio": 1.0, "ax_ten_second_ratio": 1.0,
                              "ax_ten_is_boundary": 1, "ax_ten_peak_offset_mm": 99.0}
                    continue
                ten_curve = ten_curves[b_i]
                zs = z_grid[b_i]
                zp = float(z0s[b_i])
                pk = int(np.argmax(ten_curve))
                pk_v = float(ten_curve[pk])
                med_v = float(np.median(ten_curve))
                prom = (pk_v - med_v) / max(pk_v, 1e-12)
                flank = np.abs(zs - zs[pk]) >= 4.5
                flank_ratio = float(np.mean(ten_curve[flank]) / max(pk_v, 1e-12)) if flank.any() else 1.0
                sec_r = 0.0
                for j in range(1, n_z - 1):
                    if abs(zs[j] - zs[pk]) >= 3.0 and ten_curve[j] >= ten_curve[j - 1] and ten_curve[j] >= ten_curve[j + 1]:
                        sec_r = max(sec_r, float(ten_curve[j] / max(pk_v, 1e-12)))
                out[k] = {
                    "ax_ten_prom": prom,
                    "ax_ten_flank_ratio": flank_ratio,
                    "ax_ten_second_ratio": sec_r,
                    "ax_ten_is_boundary": int(pk == 0 or pk == n_z - 1),
                    "ax_ten_peak_offset_mm": abs(float(zs[pk]) - zp),
                }
    return out


def score_large_candidate(bf: dict, nf: dict, af: Optional[dict], conf: float,
                          cfg: SootReviewConfig) -> Tuple[bool, str, dict]:
    """Combine the 4 physical pillars into a transparent, auditable accept/reject decision."""
    loc_c = bf["local_contrast_norm"]
    edge_st = bf["edge_step_med"]
    rim_g = bf["rim_grad_ratio"]
    ovf_g = bf["outer_dark_frac_global"]
    ovf_l = bf["outer_dark_frac_local"]
    bg_ratio = bf["local_vs_global_bg"]
    eq_d_px = bf["eq_d_px"]

    e_edge = (
        0.58 * _ramp(0.56 - loc_c, 0.0, 0.22)
        + 0.28 * _ramp(0.52 - edge_st, 0.0, 0.24)
        + 0.14 * _ramp(1.45 - rim_g, 0.0, 0.55)
    ) if cfg.use_edge_sharpness else 0.0

    e_ovf = (
        0.50 * _ramp(ovf_g, 0.55, 0.88)
        + 0.35 * _ramp(ovf_l, 0.15, 0.28)
        + 0.15 * _ramp(0.76 - bg_ratio, 0.0, 0.22)
    )

    if cfg.use_axial_focus and af is not None:
        p_ref = max(0.24, 0.36 - 0.002 * eq_d_px)
        e_ax_opt = (
            0.45 * _ramp(p_ref - af["ax_ten_prom"], 0.0, 0.16)
            + 0.35 * _ramp(af["ax_ten_flank_ratio"], 0.60, 0.84)
            + 0.20 * _ramp(af["ax_ten_second_ratio"], 0.78, 0.96)
        )
        e_axial = (0.68 * e_ax_opt + 0.32 * _ramp(nf["axial_entropy_20"], 0.48, 0.75)
                   if cfg.use_pga_net_coupling else e_ax_opt)
    else:
        e_axial = 0.0

    if cfg.use_pga_net_coupling:
        raw_dark_haz = 0.60 * _ramp(95.0 - bf["raw_bg_med"], 0.0, 50.0) + 0.40 * _ramp(bf["dark_frac_50"], 0.08, 0.42)
        pod_atten = max(0.0, (nf["bg_dn_med"] - bf["raw_bg_med"]) / max(nf["bg_dn_med"], 24.0))
        soot_hazard = min(1.0, 0.65 * raw_dark_haz + 0.35 * _ramp(pod_atten, 0.15, 0.55))
        e_conf = _ramp(0.40 - conf, 0.0, 0.18)
        e_vfg = 0.60 * _ramp(0.28 - nf["vote_fg_seed"], 0.0, 0.14) + 0.40 * _ramp(0.14 - nf["vote_fg_body_mean_k"], 0.0, 0.06)
        e_scale = _ramp(nf["scale_inflation"], 2.8, 5.5)
        e_net = 0.42 * e_conf + 0.33 * e_vfg + 0.25 * e_scale
    else:
        soot_hazard = 0.0
        e_net = 0.0

    if cfg.use_edge_sharpness and loc_c < cfg.hard_ghost_contrast_max and edge_st < cfg.hard_ghost_edge_step_max:
        diag = dict(e_edge=e_edge, e_ovf=e_ovf, e_axial=e_axial, e_net=e_net, soot_hazard=soot_hazard, soot_score=1.0)
        return False, "soot_rejected_diffuse_ghost", diag

    if cfg.use_edge_sharpness and cfg.use_axial_focus and cfg.use_pga_net_coupling:
        phys_deficit = max(e_edge, 0.85 * e_ovf, 0.85 * e_axial)
        e_net_eff = e_net * _ramp(phys_deficit, 0.16, 0.52)
        base_score = 0.34 * e_edge + 0.22 * e_ovf + 0.22 * e_axial + 0.22 * e_net_eff
        risk_boost = 0.14 * soot_hazard * e_edge
        opaque_protect = 0.30 * _ramp(loc_c, 0.50, 0.64) * _ramp(edge_st, 0.42, 0.58)
        soot_score = float(np.clip(base_score + risk_boost - opaque_protect, 0.0, 1.0))
    elif cfg.use_edge_sharpness and not cfg.use_axial_focus:
        soot_score = float(np.clip(0.60 * e_edge + 0.40 * e_ovf, 0.0, 1.0))
    elif cfg.use_axial_focus and not cfg.use_edge_sharpness:
        soot_score = float(np.clip(0.55 * e_axial + 0.45 * e_ovf, 0.0, 1.0))
    else:
        soot_score = float(e_ovf)

    thr = cfg.high_conf_reject_threshold if (cfg.use_pga_net_coupling and conf >= 0.45) else cfg.combined_reject_threshold
    stationary_soot = (
        cfg.use_edge_sharpness and cfg.use_axial_focus and af is not None
        and loc_c < 0.44 and edge_st < 0.42 and ovf_g >= 0.80 and af["ax_ten_prom"] < 0.24
    )

    accepted = not (soot_score >= thr or stationary_soot)
    reason = ""
    if not accepted:
        if stationary_soot and soot_score < thr:
            reason = "soot_rejected_stationary_plume"
        else:
            causes = [("diffuse_boundary", e_edge), ("dark_overflow", e_ovf),
                      ("flat_axial_focus", e_axial), ("pga_scale_mismatch", e_net)]
            top_cause = max(causes, key=lambda kv: kv[1])[0]
            reason = f"soot_rejected_{top_cause}"

    diag = dict(
        e_edge=round(e_edge, 4),
        e_ovf=round(e_ovf, 4),
        e_axial=round(e_axial, 4),
        e_net=round(e_net, 4),
        soot_hazard=round(soot_hazard, 4),
        soot_score=round(soot_score, 4),
    )
    return accepted, reason, diag


def review_large_particles_frame(
    signal: np.ndarray,
    raw_gray: np.ndarray,
    records: List[dict],
    body_map: Dict[int, Tuple[object, np.ndarray, int, Tuple[int, int]]],
    ctx: Optional[dict],
    group: str,
    pitch: float,
    device: torch.device,
    cfg: SootReviewConfig = SootReviewConfig(),
) -> Tuple[List[dict], dict]:
    """Run Stage 1 + Stage 2 LP-SRV on all large candidates (`D_eq >= 100 um`) in a single frame."""
    summary = {
        "version": SOOT_REVIEW_VERSION,
        "enabled": cfg.enabled,
        "triggered": 0,
        "fast_passed": 0,
        "stage2_checked": 0,
        "accepted": 0,
        "rejected": 0,
        "reject_reasons": defaultdict(int),
    }
    if not cfg.enabled or not records:
        summary["reject_reasons"] = {}
        return records, summary

    stage2_queue = []
    for rec in records:
        if not rec.get("measurement_valid"):
            continue
        d_um = float(rec.get("apparent_equivalent_diameter_um") or 0.0)
        if d_um < cfg.trigger_diam_um:
            continue

        pid = rec["particle_id"]
        binfo = body_map.get(pid)
        if binfo is None:
            continue
        body, plane, side, anchor = binfo
        if body is None or plane is None:
            continue

        summary["triggered"] += 1
        rec["large_review_triggered"] = True

        (bx0p, by0p, bx1p, by1p), bmask = body
        ox, oy = int(anchor[0]) - side // 2, int(anchor[1]) - side // 2
        bbox_full = (bx0p + ox, by0p + oy, bx1p + ox, by1p + oy)
        x_px = float(rec.get("detection_x_px", anchor[0]))
        y_px = float(rec.get("detection_row_px_from_top", anchor[1]))
        z_mm = float(rec.get("reconstruction_z_mm") or 0.0)
        conf = float(rec.get("confidence") or 0.0)
        eq_d_px = 2.0 * math.sqrt(int(bmask.sum()) / math.pi)
        nf = _sample_pga_net_context(ctx, x_px, y_px, z_mm, bbox_full, eq_d_px)

        if cfg.use_pga_net_coupling and conf >= cfg.fast_pass_conf and nf["scale_inflation"] <= cfg.fast_pass_scale_infl:
            gx0, gy0 = max(0, bbox_full[0] - 8), max(0, bbox_full[1] - 8)
            gx1, gy1 = min(raw_gray.shape[1], bbox_full[2] + 8), min(raw_gray.shape[0], bbox_full[3] + 8)
            raw_patch = raw_gray[gy0:gy1, gx0:gx1]
            raw_bg_med = float(np.median(raw_patch)) if raw_patch.size else 0.0
            dk50 = float((raw_patch < 50).mean()) if raw_patch.size else 1.0
            raw_dark_haz = 0.60 * _ramp(95.0 - raw_bg_med, 0.0, 50.0) + 0.40 * _ramp(dk50, 0.08, 0.42)
            if raw_dark_haz <= cfg.fast_pass_soot_hazard:
                plane_p85 = float(np.percentile(plane, 85))
                f_loc_c, f_ovf_l, f_ovf_g, _ = _body_overflow_metrics(plane, body, plane_p85)
                if (f_loc_c >= cfg.fast_pass_contrast and f_ovf_g <= cfg.fast_pass_ovf_global
                        and f_ovf_l <= cfg.fast_pass_ovf_local):
                    summary["fast_passed"] += 1
                    summary["accepted"] += 1
                    rec.update(
                        large_review_status="pass_fast",
                        soot_score=0.0,
                        local_contrast_norm=round(f_loc_c, 4),
                        outer_dark_frac_global=round(f_ovf_g, 4),
                        scale_inflation_ratio=round(nf["scale_inflation"], 3),
                        axial_tenengrad_prominence=None,
                    )
                    continue

        bf = _compute_boundary_features(plane, body, raw_gray, anchor, side)

        if cfg.use_edge_sharpness and bf["local_contrast_norm"] < cfg.hard_ghost_contrast_max and bf["edge_step_med"] < cfg.hard_ghost_edge_step_max:
            summary["rejected"] += 1
            summary["reject_reasons"]["soot_rejected_diffuse_ghost"] += 1
            rec.update(
                measurement_valid=False,
                size_reason="soot_rejected_diffuse_ghost",
                large_review_status="rejected",
                soot_score=1.0,
                local_contrast_norm=round(bf["local_contrast_norm"], 4),
                outer_dark_frac_global=round(bf["outer_dark_frac_global"], 4),
                scale_inflation_ratio=round(nf["scale_inflation"], 3),
                axial_tenengrad_prominence=None,
            )
            continue

        stage2_queue.append((rec, bf, nf, {
            "bbox_full": bbox_full,
            "mask": bmask,
            "center_full": (int(round(0.5 * (bbox_full[0] + bbox_full[2]))),
                            int(round(0.5 * (bbox_full[1] + bbox_full[3])))),
            "z_mm": z_mm,
        }))

    if stage2_queue:
        summary["stage2_checked"] = len(stage2_queue)
        if cfg.use_axial_focus:
            sig_gpu = torch.from_numpy(np.ascontiguousarray(signal, dtype=np.float32)).to(device)
            ax_list = _batch_axial_rim_focus(sig_gpu, [q[3] for q in stage2_queue], group, pitch, device)
        else:
            ax_list = [None] * len(stage2_queue)

        for (rec, bf, nf, _), af in zip(stage2_queue, ax_list, strict=True):
            conf = float(rec.get("confidence") or 0.0)
            accepted, reason, diag = score_large_candidate(bf, nf, af, conf, cfg)
            rec.update(
                large_review_status="accepted" if accepted else "rejected",
                soot_score=diag["soot_score"],
                local_contrast_norm=round(bf["local_contrast_norm"], 4),
                outer_dark_frac_global=round(bf["outer_dark_frac_global"], 4),
                scale_inflation_ratio=round(nf["scale_inflation"], 3),
                axial_tenengrad_prominence=round(af["ax_ten_prom"], 4) if af is not None else None,
            )
            if accepted:
                summary["accepted"] += 1
            else:
                summary["rejected"] += 1
                summary["reject_reasons"][reason] += 1
                rec["measurement_valid"] = False
                rec["size_reason"] = reason

    summary["reject_reasons"] = dict(summary["reject_reasons"])
    return records, summary


def config_to_manifest(cfg: SootReviewConfig) -> dict:
    return dict(version=SOOT_REVIEW_VERSION, **asdict(cfg))
