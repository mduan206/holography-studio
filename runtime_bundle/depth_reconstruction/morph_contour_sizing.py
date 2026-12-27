"""ALGO-005: Morphology-general complex-field particle segmentation & sub-pixel FWHM sizing (`S3 v2`).

Replaces circle-biased thresholding (`segment_seeded_body` aspect/extent/centroid rejections) inside
`complex_physical_focus.py` Pass 3 while keeping the exact 12-field output contract of
`pod_attention_inference.contour_metrics(..., include_bbox=True)` so downstream `LP-SRV v2`
(`ALGO-003`), `merge_particles`, CSV export, and Track C consumers remain 100% compatible.
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import cv2
import numpy as np
from scipy import ndimage

from pod_attention_inference import _fourier_4x_subpixel_metrics


def _crop_with_bounds(arr: np.ndarray, cx: int, cy: int, rad: int):
    h, w = arr.shape
    left, top = max(0, cx - rad), max(0, cy - rad)
    right, bot = min(w, cx + rad), min(h, cy + rad)
    return arr[top:bot, left:right], left, top


def _fit_2d_bg_plane(patch: np.ndarray, exclude_mask: np.ndarray) -> np.ndarray:
    ph, pw = patch.shape
    bg_cand = ~exclude_mask
    if int(bg_cand.sum()) < 24:
        return np.full((ph, pw), max(float(np.percentile(patch, 80)), 0.20), dtype=np.float32)
    vals = patch[bg_cand]
    thr_lo = float(np.percentile(vals, 45))
    thr_hi = float(np.percentile(vals, 92))
    sel = bg_cand & (patch >= thr_lo) & (patch <= thr_hi)
    if int(sel.sum()) < 24:
        sel = bg_cand
    ys, xs = np.nonzero(sel)
    if len(ys) > 1200:
        idx = np.linspace(0, len(ys) - 1, 1200).astype(np.intp)
        ys, xs = ys[idx], xs[idx]
    z = patch[ys, xs].astype(np.float64)
    xc = xs.astype(np.float64) - pw * 0.5
    yc = ys.astype(np.float64) - ph * 0.5
    A = np.column_stack((xc, yc, np.ones_like(xc)))
    try:
        coef, *_ = np.linalg.lstsq(A, z, rcond=None)
        resid = np.abs(z - A @ coef)
        mad = float(np.median(resid)) + 1e-4
        keep = resid <= 2.5 * mad
        if int(keep.sum()) >= 20:
            coef, *_ = np.linalg.lstsq(A[keep], z[keep], rcond=None)
        yy, xx = np.mgrid[:ph, :pw]
        plane = coef[0] * (xx - pw * 0.5) + coef[1] * (yy - ph * 0.5) + coef[2]
        med_v = float(np.median(z))
        return np.clip(plane, max(0.20, 0.65 * med_v), min(2.5, 1.40 * med_v)).astype(np.float32)
    except np.linalg.LinAlgError:
        return np.full((ph, pw), max(float(np.median(z)), 0.20), dtype=np.float32)


def _snap_dark_seed(abs_map: np.ndarray, attn_patch: np.ndarray, pcx: int, pcy: int, pred_d_px: float) -> Tuple[int, int]:
    ph, pw = abs_map.shape
    r_snap = max(3.5, min(min(ph, pw) * 0.32, 0.48 * max(pred_d_px, 5.0)))
    yy, xx = np.ogrid[:ph, :pw]
    r2 = (xx - pcx) ** 2 + (yy - pcy) ** 2
    in_r = r2 <= r_snap * r_snap
    if not in_r.any():
        return pcx, pcy
    sig2 = max(3.0, 0.40 * max(pred_d_px, 5.0)) ** 2
    prox = np.exp(-0.5 * r2 / sig2)
    a_w = 0.35 + 0.65 * np.clip(attn_patch, 0.0, 1.0)
    score = np.where(in_r, np.maximum(abs_map, 0.0) * prox * a_w, -1.0)
    sy, sx = np.unravel_index(int(np.argmax(score)), abs_map.shape)
    return int(sx), int(sy)


def _hysteresis_component(abs_smooth: np.ndarray, sx: int, sy: int, core_thr: float, arm_thr: float) -> Optional[np.ndarray]:
    if abs_smooth[sy, sx] < arm_thr:
        return None
    st8 = np.ones((3, 3), dtype=bool)
    weak = abs_smooth >= arm_thr
    lbl_w, _ = ndimage.label(weak, structure=st8)
    lw = int(lbl_w[sy, sx])
    if lw == 0:
        return None
    return ndimage.binary_fill_holes(lbl_w == lw)


def _touches_border(mask: np.ndarray) -> bool:
    return bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())


def _mask_to_contour_dict(
    mask: np.ndarray,
    ox: int,
    oy: int,
    full_h: int,
    full_w: int,
    pitch: float,
    *,
    scale_factor: float = 1.0,
    sub_origin: Tuple[float, float] = (0.0, 0.0),
    include_bbox: bool = True,
) -> Optional[dict]:
    """Convert binary mask into the exact 12-field dictionary returned by `contour_metrics`."""
    ys, xs = np.nonzero(mask)
    if len(ys) < 1:
        return None
    sf = float(scale_factor)
    area_px = float(len(ys)) / (sf * sf)
    eq_px = 2.0 * math.sqrt(area_px / math.pi)
    bx0, bx1 = int(xs.min()), int(xs.max()) + 1
    by0, by1 = int(ys.min()), int(ys.max()) + 1
    lx0 = ox + sub_origin[0] + bx0 / sf
    ly0 = oy + sub_origin[1] + by0 / sf
    lx1 = ox + sub_origin[0] + bx1 / sf
    ly1 = oy + sub_origin[1] + by1 / sf
    if lx0 < 0 or ly0 < 0 or lx1 > full_w or ly1 > full_h:
        return None

    sub = mask[by0:by1, bx0:bx1].astype(np.uint8)
    cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(cnts, key=cv2.contourArea) if cnts else None
    perim = float(cv2.arcLength(cnt, True)) / sf if cnt is not None else 0.0
    if cnt is not None and len(cnt) >= 2:
        pts = cv2.convexHull(cnt).reshape(-1, 2).astype(np.float64) / sf
        ang = np.linspace(0.0, np.pi, 36, endpoint=False)
        proj = pts[:, 0:1] * np.cos(ang)[None, :] + pts[:, 1:2] * np.sin(ang)[None, :]
        spans = proj.max(axis=0) - proj.min(axis=0) + 1.0 / sf
        f_long, f_short = float(spans.max()), float(max(1.0 / sf, spans.min()))
    else:
        f_long = f_short = eq_px

    out = dict(
        centroid_x_px=float(ox + sub_origin[0] + xs.mean() / sf + 0.5),
        centroid_row_px_from_top=float(oy + sub_origin[1] + ys.mean() / sf + 0.5),
        apparent_area_px=float(area_px),
        apparent_area_um2=float(area_px * pitch * pitch),
        apparent_equivalent_diameter_um=float(eq_px * pitch),
        longest_diameter_um=float(f_long * pitch),
        shortest_diameter_um=float(f_short * pitch),
    )
    if include_bbox:
        out.update(
            contour_left_px=int(np.floor(lx0)),
            contour_top_px=int(np.floor(ly0)),
            contour_right_px=int(np.ceil(lx1)),
            contour_bottom_px=int(np.ceil(ly1)),
            circularity=min(1.0, 4.0 * math.pi * area_px / (perim * perim)) if perim > 0 else None,
        )
    return out


def _check_boundary_step(i_flat: np.ndarray, mask_1x: np.ndarray, *, focus_accepted: bool) -> bool:
    """Morphology-agnostic diffuse-soot boundary sharpness guard on unblurred `i_flat`."""
    m = mask_1x.astype(bool)
    if not m.any():
        return False
    st_1 = np.ones((3, 3), dtype=bool)
    eroded = ndimage.binary_erosion(m, structure=st_1)
    rim_in = m & (~eroded)
    if not rim_in.any():
        rim_in = m
    rim_out = ndimage.binary_dilation(m, structure=st_1, iterations=2) & (~m)
    if int(rim_out.sum()) < 3:
        return False
    bg_med = float(np.median(i_flat[rim_out]))
    core_contrast = bg_med - float(np.median(i_flat[m]))
    edge_step = bg_med - float(np.median(i_flat[rim_in]))
    if focus_accepted:
        return (core_contrast >= 0.08) and (edge_step >= 0.035)
    return (core_contrast >= 0.14) and (edge_step >= 0.065)


def _build_lpsrv_review_body(
    int_full: np.ndarray,
    mask_1x: np.ndarray,
    ox: int,
    oy: int,
    cx: int,
    cy: int,
    longest_px: float,
):
    """Build exact `(body, plane_side, side, (cx, cy))` tuple expected by `ALGO-003 LP-SRV v2`."""
    side = 128 if longest_px <= 56.0 else (192 if longest_px <= 95.0 else (256 if longest_px <= 130.0 else 512))
    rad = side // 2
    h, w = int_full.shape
    y0, x0 = cy - rad, cx - rad
    plane_side = np.ones((side, side), dtype=np.float32)
    sy0, sx0 = max(0, y0), max(0, x0)
    sy1, sx1 = min(h, y0 + side), min(w, x0 + side)
    if sy1 > sy0 and sx1 > sx0:
        plane_side[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = int_full[sy0:sy1, sx0:sx1]

    ys, xs = np.nonzero(mask_1x)
    if ys.size == 0:
        return None
    # Map 1x mask coordinates into `plane_side` coordinates
    gy = ys + oy - y0
    gx = xs + ox - x0
    keep = (gy >= 0) & (gy < side) & (gx >= 0) & (gx < side)
    if not keep.any():
        return None
    gy, gx = gy[keep], gx[keep]
    by0, by1 = int(gy.min()), int(gy.max()) + 1
    bx0, bx1 = int(gx.min()), int(gx.max()) + 1
    loc_m = np.zeros((by1 - by0, bx1 - bx0), dtype=bool)
    loc_m[gy - by0, gx - bx0] = True
    body = ((bx0, by0, bx1, by1), loc_m)
    return (body, plane_side, side, (int(cx), int(cy)))


def segment_particle_complex_morph(
    int_full: np.ndarray,
    re_full: np.ndarray,
    im_full: np.ndarray,
    attn_full: np.ndarray,
    x: float,
    y: float,
    pred_d_px: float,
    pitch: float,
    coplanar_pts: List[Tuple[float, float]] = (),
    *,
    include_bbox: bool = True,
    focus_accepted: bool = True,
    return_review_body: bool = False,
    review_trigger_um: float = 100.0,
):
    """Segment any particle morphology (sphere/procedural/agglomerate/ligament) on a complex focal plane."""
    def _ret(res_dict, rev_body=None):
        if return_review_body:
            return res_dict, rev_body
        return res_dict

    h, w = int_full.shape
    cx, cy = int(round(x)), int(round(y))
    dp = max(3.5, float(pred_d_px))
    rad = int(max(24, min(192, math.ceil(max(2.0 * dp + 8.0, 1.5 * dp + 14.0)))))
    int_p, ox, oy = _crop_with_bounds(int_full, cx, cy, rad)
    re_p, _, _ = _crop_with_bounds(re_full, cx, cy, rad)
    im_p, _, _ = _crop_with_bounds(im_full, cx, cy, rad)
    att_p, _, _ = _crop_with_bounds(attn_full, cx, cy, rad)

    ph, pw = int_p.shape
    pcx, pcy = cx - ox, cy - oy
    if min(ph, pw) < 7 or not (0 <= pcx < pw and 0 <= pcy < ph):
        return _ret(None)

    yy, xx = np.ogrid[:ph, :pw]
    r_exc = max(6.0, min(min(ph, pw) * 0.32, 0.95 * dp))
    exc_mask = (xx - pcx) ** 2 + (yy - pcy) ** 2 <= r_exc * r_exc

    bg_re = _fit_2d_bg_plane(re_p, exc_mask)
    re_drop = np.clip((bg_re - re_p) / np.maximum(bg_re, 0.25), -0.5, 1.5)
    abs_raw = np.maximum(re_drop, 0.0) / (1.0 + 1.8 * np.abs(im_p))
    bg_int = _fit_2d_bg_plane(int_p, exc_mask)
    i_flat = np.clip(int_p / np.maximum(bg_int, 0.20), 0.0, 2.5)

    sigma = float(np.clip(dp * 0.032, 0.35, 0.95))
    abs_sm = ndimage.gaussian_filter(abs_raw.astype(np.float32), sigma)
    sx, sy = _snap_dark_seed(abs_sm, att_p, pcx, pcy, dp)
    core_peak = float(abs_sm[max(0, sy - 1):sy + 2, max(0, sx - 1):sx + 2].max())
    if core_peak < 0.055:
        return _ret(None)

    # Anti-engulf physical ceiling (relaxed slightly for irregular large agglomerates >= 25 px)
    d_max_px = float(np.clip(2.45 * dp + 3.5 if dp >= 25.0 else max(2.1 * dp + 3.0, 14.0), 14.0, 240.0))
    area_max = math.pi * (0.5 * d_max_px) ** 2

    best_mask = None
    for dc in (0.0, 0.08, 0.16, 0.24, 0.32):
        cf = min(0.82, 0.50 + dc)
        af = min(0.74, 0.34 + dc * 0.95)
        comp = _hysteresis_component(abs_sm, sx, sy, cf * core_peak, af * core_peak)
        if comp is None or int(comp.sum()) < 2:
            continue
        if (not _touches_border(comp)) and float(comp.sum()) <= area_max:
            best_mask = comp
            break
        if best_mask is None or comp.sum() < best_mask.sum():
            best_mask = comp

    if best_mask is None:
        return _ret(None)

    # Dark-neck breaker ONLY when component actually touches crop boundary OR exceeds physical area_max
    if _touches_border(best_mask) or float(best_mask.sum()) > area_max:
        st8 = np.ones((3, 3), dtype=bool)
        hi_comp = _hysteresis_component(abs_sm, sx, sy, 0.62 * core_peak, 0.52 * core_peak)
        if hi_comp is not None and int(hi_comp.sum()) >= 2 and float(hi_comp.sum()) < float(best_mask.sum()):
            best_mask = hi_comp
        if _touches_border(best_mask) or float(best_mask.sum()) > area_max:
            eroded = ndimage.binary_erosion(best_mask, structure=st8)
            if eroded[sy, sx]:
                lbl_e, _ = ndimage.label(eroded, structure=st8)
                if lbl_e[sy, sx] > 0:
                    core_e = (lbl_e == lbl_e[sy, sx])
                    regrown = ndimage.binary_fill_holes(ndimage.binary_dilation(core_e, structure=st8) & best_mask)
                    if int(regrown.sum()) >= 2 and float(regrown.sum()) < float(best_mask.sum()):
                        best_mask = regrown

    if _touches_border(best_mask) and float(best_mask.sum()) > 1.15 * area_max:
        return _ret(None)
    if float(best_mask.sum()) > 1.35 * area_max:
        return _ret(None)

    # Co-planar marker-controlled watershed ONLY when a confirmed neighbor shares this component
    if coplanar_pts:
        active_neigh = []
        for nx, ny in coplanar_pts:
            lx, ly = int(round(nx)) - ox, int(round(ny)) - oy
            if 0 <= lx < pw and 0 <= ly < ph and math.hypot(lx - sx, ly - sy) >= 4.0:
                nsx, nsy = _snap_dark_seed(abs_sm, np.ones_like(att_p), lx, ly, dp * 0.8)
                if best_mask[nsy, nsx] and math.hypot(nsx - sx, nsy - sy) >= 4.0:
                    active_neigh.append((nsx, nsy))
        if active_neigh:
            markers = np.zeros((ph, pw), dtype=np.int32)
            markers[sy, sx] = 1
            for mid_i, (nsx, nsy) in enumerate(active_neigh, start=2):
                markers[nsy, nsx] = mid_i
            gx = cv2.Sobel(re_p.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(re_p.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
            grad = np.hypot(gx, gy)
            inv_abs = (core_peak - abs_sm).clip(min=0.0)
            cost_map = (0.35 * inv_abs + 0.65 * (grad / (float(grad.max()) + 1e-6)) * core_peak).astype(np.float32)
            elev = np.clip((cost_map / (float(cost_map.max()) + 1e-6)) * 255.0, 0, 255).astype(np.uint8)
            ws_m = markers.copy()
            ws_m[~ndimage.binary_dilation(best_mask, iterations=2)] = 100
            cv2.watershed(cv2.cvtColor(elev, cv2.COLOR_GRAY2BGR), ws_m)
            split_c = (ws_m == 1) & best_mask
            if int(split_c.sum()) >= 3:
                best_mask = ndimage.binary_fill_holes(split_c)

    def _finalize(res_dict: Optional[dict], m1x: np.ndarray):
        if res_dict is None:
            return _ret(None)
        if not _check_boundary_step(i_flat, m1x, focus_accepted=focus_accepted):
            return _ret(None)
        rev = None
        if return_review_body and float(res_dict["apparent_equivalent_diameter_um"]) >= float(review_trigger_um):
            longest_px = float(res_dict["longest_diameter_um"]) / max(float(pitch), 1e-6)
            rev = _build_lpsrv_review_body(int_full, m1x, ox, oy, cx, cy, longest_px)
        return _ret(res_dict, rev)

    # Tiny-particle 4x Fourier sub-pixel FWHM on flattened intensity
    eq_1x = 2.0 * math.sqrt(float(best_mask.sum()) / math.pi)
    if eq_1x < 6.0 or dp < 5.5:
        sub_res = _fourier_4x_subpixel_metrics(
            i_flat, (sx, sy), (ox, oy), (h, w), pitch, include_bbox=include_bbox, thr_frac=0.54
        )
        if sub_res is not None:
            return _finalize(sub_res, best_mask)

    # 2x bicubic sub-pixel FWHM contour with smooth small-particle threshold transition (0.53 -> 0.50)
    ys, xs = np.nonzero(best_mask)
    pad_b = 4
    by0, by1 = max(0, int(ys.min()) - pad_b), min(ph, int(ys.max()) + pad_b + 1)
    bx0, bx1 = max(0, int(xs.min()) - pad_b), min(pw, int(xs.max()) + pad_b + 1)
    sub_abs = abs_raw[by0:by1, bx0:bx1].astype(np.float32)
    sub_m = best_mask[by0:by1, bx0:bx1]
    support = ndimage.binary_dilation(sub_m, iterations=2)
    core_vals = sub_abs[sub_m]
    if core_vals.size < 4:
        return _finalize(_mask_to_contour_dict(best_mask, ox, oy, h, w, pitch, include_bbox=include_bbox), best_mask)
    peak_d = float(np.percentile(core_vals, 90))
    if peak_d < 0.05:
        return _finalize(_mask_to_contour_dict(best_mask, ox, oy, h, w, pitch, include_bbox=include_bbox), best_mask)

    sh, sw = sub_abs.shape
    abs_2x = cv2.resize(sub_abs, (sw * 2, sh * 2), interpolation=cv2.INTER_CUBIC)
    sup_2x = cv2.resize(support.astype(np.uint8), (sw * 2, sh * 2), interpolation=cv2.INTER_NEAREST) > 0
    abs_2x = cv2.GaussianBlur(abs_2x, (3, 3), 0.45)
    t_frac = 0.50 + 0.03 * float(np.clip((10.0 - eq_1x) / 4.0, 0.0, 1.0))
    fg_2x = (abs_2x >= t_frac * peak_d) & sup_2x
    lbl, _ = ndimage.label(fg_2x, structure=np.ones((3, 3), dtype=bool))
    s2x = int(np.clip((sx - bx0) * 2, 0, sw * 2 - 1))
    s2y = int(np.clip((sy - by0) * 2, 0, sh * 2 - 1))
    if lbl[s2y, s2x] == 0:
        orig_2x = cv2.resize(sub_m.astype(np.uint8), (sw * 2, sh * 2), interpolation=cv2.INTER_NEAREST) > 0
        ids = lbl[orig_2x]
        ids = ids[ids > 0]
        if ids.size == 0:
            return _finalize(_mask_to_contour_dict(best_mask, ox, oy, h, w, pitch, include_bbox=include_bbox), best_mask)
        keep_id = int(np.bincount(ids).argmax())
    else:
        keep_id = int(lbl[s2y, s2x])
    mask_2x = ndimage.binary_fill_holes(lbl == keep_id)
    if int(mask_2x.sum()) < 8:
        return _finalize(_mask_to_contour_dict(best_mask, ox, oy, h, w, pitch, include_bbox=include_bbox), best_mask)
    if float(mask_2x.sum()) / 4.0 > 1.35 * area_max:
        return _ret(None)
    # Build matching 1x mask from refined 2x contour for edge-step guard & LP-SRV review
    m1x_ref = np.zeros_like(best_mask, dtype=bool)
    m1x_sub = cv2.resize(mask_2x.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_AREA) > 0
    m1x_ref[by0:by1, bx0:bx1] = m1x_sub
    if not m1x_ref.any():
        m1x_ref = best_mask
    res_dict = _mask_to_contour_dict(
        mask_2x, ox, oy, h, w, pitch,
        scale_factor=2.0, sub_origin=(float(bx0), float(by0)), include_bbox=include_bbox,
    )
    return _finalize(res_dict, m1x_ref)
