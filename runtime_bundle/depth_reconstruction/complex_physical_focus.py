"""ALGO-004: Truncation-free full-frame complex wavefield cascade autofocusing (`A3a ToG/GoG -> A3b Dubois-Tenengrad`).

Replaces the legacy raw-intensity circular-annulus scan (`hybrid_physical_focus.py::search_point_focus`)
for `HoloResNet v4 Dual-PGA` and `v4 Raw-Only` pipelines while keeping `FocusResult`, `boxes`,
`physical_summary`, and `contours` output contracts 100% compatible with downstream `LP-SRV v2`
(`ALGO-003`), `merge_particles`, CSV export, and Track C consumers.
"""
from __future__ import annotations

from collections import defaultdict
import math
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from hybrid_physical_focus import FocusResult, point_depth_windows
from overlap3d_v2.features import SLAB_MM_V2
from pod_attention_inference import contour_metrics

_ASM_GRID_CACHE: Dict[Tuple[int, int, float, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _tukey_2d(h: int, w: int, alpha: float, device: torch.device) -> torch.Tensor:
    def _t1d(n: int) -> np.ndarray:
        if alpha <= 0.0:
            return np.ones(n, dtype=np.float32)
        x = np.linspace(0.0, 1.0, n, endpoint=True, dtype=np.float32)
        win = np.ones(n, dtype=np.float32)
        p = alpha / 2.0
        lo = x < p
        hi = x > (1.0 - p)
        win[lo] = 0.5 * (1.0 + np.cos(np.pi * (2.0 * x[lo] / alpha - 1.0)))
        win[hi] = 0.5 * (1.0 + np.cos(np.pi * (2.0 * x[hi] / alpha - 2.0 / alpha + 1.0)))
        return win

    return torch.from_numpy(_t1d(h)[:, None] * _t1d(w)[None, :]).to(device=device)


def _get_asm_grids(h: int, w: int, pitch_um: float, wavelength_nm: float, device: torch.device):
    dev_key = f"{device.type}:{device.index if device.index is not None else 0}"
    key = (h, w, round(float(pitch_um), 5), dev_key)
    if key in _ASM_GRID_CACHE:
        return _ASM_GRID_CACHE[key]
    if len(_ASM_GRID_CACHE) >= 4:
        _ASM_GRID_CACHE.clear()
    ph, pw = h * 2, w * 2
    pitch_m = float(pitch_um) * 1e-6
    wl_m = float(wavelength_nm) * 1e-9
    fy = torch.fft.fftfreq(ph, d=pitch_m, device=device, dtype=torch.float64)
    fx = torch.fft.fftfreq(pw, d=pitch_m, device=device, dtype=torch.float64)
    inv_wl = 1.0 / wl_m
    radial = inv_wl ** 2 - fy[:, None] ** 2 - fx[None, :] ** 2
    propagating = radial >= 0.0
    kz_offset = (2.0 * math.pi * torch.sqrt(torch.clamp(radial, min=0.0)) - 2.0 * math.pi * inv_wl).to(torch.float32)
    root = torch.sqrt(torch.clamp(radial, min=1.0))
    sampling_rate = (2.0 * torch.maximum(
        torch.abs(fx)[None, :] / (pw * pitch_m),
        torch.abs(fy)[:, None] / (ph * pitch_m),
    ) / root).to(torch.float32)
    win = _tukey_2d(h, w, 0.15, device)
    _ASM_GRID_CACHE[key] = (kz_offset, propagating, sampling_rate, win)
    return _ASM_GRID_CACHE[key]


def build_clean_transmittance(
    gray: np.ndarray,
    bg_pod: Optional[np.ndarray] = None,
    alpha_pod_s2: Optional[np.ndarray] = None,
    *,
    floor_dn: float = 6.0,
) -> np.ndarray:
    """Build regularized clean relative transmittance `I_clean` from gray + optional PGA-gated POD bg."""
    raw = np.asarray(gray, dtype=np.float32)
    env_raw = cv2.GaussianBlur(raw, (0, 0), sigmaX=32.0, sigmaY=32.0, borderType=cv2.BORDER_REFLECT101)
    if bg_pod is not None and bg_pod.shape == raw.shape:
        bg_f = np.asarray(bg_pod, dtype=np.float32)
        if alpha_pod_s2 is not None:
            a = cv2.resize(np.asarray(alpha_pod_s2, dtype=np.float32), (raw.shape[1], raw.shape[0]),
                           interpolation=cv2.INTER_LINEAR)
            a = np.clip(a, 0.0, 1.0)
        else:
            a = np.full(raw.shape, 0.85, dtype=np.float32)
        bg_eff = a * bg_f + (1.0 - a) * env_raw
    else:
        bg_eff = env_raw
    fd = float(floor_dn)
    return np.clip((raw + fd) / (np.maximum(bg_eff, fd) + fd), 0.05, 2.5).astype(np.float32)


def decode_scale_priors(
    centers: np.ndarray,
    depths: np.ndarray,
    review_ctx: Optional[dict],
    *,
    fallback_px: float = 12.0,
) -> np.ndarray:
    """Decode `pred_d_px` from `v4` `scale_20` head at `(floor(z / 5), round(y/2), round(x/2))`."""
    n = len(centers)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    scale_20 = review_ctx.get("scale_20") if isinstance(review_ctx, dict) else None
    if scale_20 is None or np.ndim(scale_20) != 3:
        return np.full(n, float(fallback_px), dtype=np.float64)
    ns, sh, sw = scale_20.shape
    z_min = float(review_ctx.get("z_min_mm", 0.0)) if isinstance(review_ctx, dict) else 0.0
    z_max = float(review_ctx.get("z_max_mm", ns * SLAB_MM_V2)) if isinstance(review_ctx, dict) else float(ns * SLAB_MM_V2)
    slab_mm = max((z_max - z_min) / max(ns, 1), 1e-3)
    pred_d = np.empty(n, dtype=np.float64)
    for i in range(n):
        x, y, z = float(centers[i, 0]), float(centers[i, 1]), float(depths[i])
        k = int(np.clip(np.floor((z - z_min) / slab_mm), 0, ns - 1))
        ix = int(np.clip(round(x / 2.0), 0, sw - 1))
        iy = int(np.clip(round(y / 2.0), 0, sh - 1))
        log_s = float(np.clip(scale_20[k, iy, ix], -1.8, 3.0))
        pred_d[i] = 10.0 * math.exp(log_s)
    return pred_d


def _dof_mm(d_um: float, wavelength_nm: float = 532.0) -> float:
    return max(0.15, (float(d_um) ** 2) / (float(wavelength_nm) * 1e-3) * 1e-3)


def _parabolic_substep(scores: np.ndarray, idx: int, step: float) -> float:
    if idx <= 0 or idx >= len(scores) - 1:
        return 0.0
    yl, yc, yr = float(scores[idx - 1]), float(scores[idx]), float(scores[idx + 1])
    denom = yl - 2.0 * yc + yr
    if denom >= -1e-12:
        return 0.0
    return max(-0.5, min(0.5, 0.5 * (yl - yr) / denom)) * step


class FullFrameComplexASM:
    """Single-FFT full-frame complex angular spectrum propagator (0% diffraction-cone truncation)."""

    def __init__(self, i_clean: np.ndarray, pitch_um: float, device: torch.device, *, wavelength_nm: float = 532.0):
        self.h, self.w = i_clean.shape
        self.ph, self.pw = self.h * 2, self.w * 2
        self.y0, self.x0 = (self.ph - self.h) // 2, (self.pw - self.w) // 2
        self.device = torch.device(device)
        self.kz, self.prop, self.sr, win = _get_asm_grids(self.h, self.w, pitch_um, wavelength_nm, self.device)
        amp0 = torch.sqrt(torch.clamp(torch.from_numpy(np.asarray(i_clean, dtype=np.float32)).to(self.device), min=0.0))
        field_in = (1.0 + (amp0 - 1.0) * win).to(torch.complex64)
        padded = torch.ones((self.ph, self.pw), dtype=torch.complex64, device=self.device)
        padded[self.y0:self.y0 + self.h, self.x0:self.x0 + self.w] = field_in
        self.spec = torch.fft.fft2(padded).unsqueeze(0)

    def propagate_depths(
        self,
        depths: List[float],
        *,
        direction: int = 1,
        batch_size: int = 4,
        check_stop: Optional[Callable[[], None]] = None,
    ):
        """Yield `(z_mm, field_hw_complex64)` for each unique depth in sorted order."""
        ds = sorted(depths)
        bs = max(1, int(batch_size))
        sign = 1.0 if int(direction) >= 0 else -1.0
        for i in range(0, len(ds), bs):
            if check_stop is not None:
                check_stop()
            chunk = ds[i:i + bs]
            z_t = torch.tensor([sign * float(z) for z in chunk], dtype=torch.float32, device=self.device)
            z_m = z_t.reshape(-1, 1, 1) * 1e-3
            phase = self.kz[None] * z_m
            transfer = torch.complex(torch.cos(phase), torch.sin(phase)) * self.prop[None]
            mask = self.prop[None] & (self.sr[None] * torch.abs(z_m) <= 1.0)
            transfer = transfer * mask
            fields = torch.fft.ifft2(self.spec * transfer)
            cropped = fields[:, self.y0:self.y0 + self.h, self.x0:self.x0 + self.w]
            for z_val, f_hw in zip(chunk, cropped, strict=True):
                yield float(z_val), f_hw
            del fields, cropped, transfer, mask, phase


def _extract_roi_pad_complex(field_hw: torch.Tensor, cx: int, cy: int, rad: int) -> torch.Tensor:
    h, w = field_hw.shape
    side = 2 * rad
    y0, x0 = cy - rad, cx - rad
    y1, x1 = y0 + side, x0 + side
    if y0 >= 0 and x0 >= 0 and y1 <= h and x1 <= w:
        return field_hw[y0:y1, x0:x1]
    out = torch.ones((side, side), dtype=field_hw.dtype, device=field_hw.device)
    sy0, sx0 = max(0, y0), max(0, x0)
    sy1, sx1 = min(h, y1), min(w, x1)
    if sy1 > sy0 and sx1 > sx0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = field_hw[sy0:sy1, sx0:sx1]
    return out


def _build_local_weights(side: int, dp: float, attn_crop: np.ndarray, device: torch.device):
    yy, xx = torch.meshgrid(
        torch.arange(side, device=device, dtype=torch.float32) - side / 2.0,
        torch.arange(side, device=device, dtype=torch.float32) - side / 2.0,
        indexing="ij",
    )
    r_px = torch.hypot(xx, yy)
    r_roi = max(6.0, min(side * 0.35, 1.4 * dp))
    radial_soft = torch.exp(-0.5 * (r_px / max(r_roi * 0.72, 3.0)).square())
    attn_t = torch.from_numpy(attn_crop.astype(np.float32)).to(device)
    inner = r_px <= r_roi
    a_max = attn_t[inner].max().clamp_min(1e-5) if inner.any() else attn_t.max().clamp_min(1e-5)
    a_norm = torch.clamp(attn_t / a_max, 0.15, 1.0)
    w_roi = inner.float() * a_norm * radial_soft
    w_g = w_roi[:-1, :-1]
    w_g_sum = w_g.sum().clamp_min(1e-6)
    w_sum = w_roi.sum().clamp_min(1e-6)
    idx_g = (w_g > 0.05)
    if int(idx_g.sum().item()) < 16:
        idx_g = r_px[:-1, :-1] <= max(8.0, min(side * 0.35, 1.5 * dp))
    alpha_gog = float(np.clip((dp - 8.0) / 20.0, 0.0, 0.65))
    bg_mask = (r_px >= r_roi * 1.05) & (r_px <= min(side * 0.45, r_roi * 1.55))
    core_mask = r_px <= max(2.5, min(side * 0.28, 0.85 * dp))
    return w_roi, w_sum, w_g, w_g_sum, idx_g, alpha_gog, bg_mask, core_mask


def _score_both_complex(roi_c: torch.Tensor, wpack, z_val: float, z_coarse: float, half_w: float) -> Tuple[float, float]:
    """Compute BOTH `A3a` (ToG/GoG) and `A3b` (Dubois-Tenengrad) in one pass on a complex ROI."""
    w_roi, w_sum, w_g, w_g_sum, idx_g, alpha_gog, bg_mask, core_mask = wpack
    re_f = roi_c.real
    im_f = roi_c.imag

    gx_r = re_f[:-1, 1:] - re_f[:-1, :-1]
    gy_r = re_f[1:, :-1] - re_f[:-1, :-1]
    grad2_r = gx_r.square() + gy_r.square()
    grad_r = torch.sqrt(grad2_r.clamp_min(1e-12))

    # A3a: Weighted ToG + Gini-of-Gradient
    mu_g = (grad_r * w_g).sum() / w_g_sum
    var_g = ((grad_r - mu_g).square() * w_g).sum() / w_g_sum
    tog_v = float(torch.sqrt(torch.sqrt(var_g.clamp_min(1e-12)) / mu_g.clamp_min(1e-6)).item())
    s_vals, _ = torch.sort(grad_r[idx_g])
    n_g = s_vals.numel()
    idx_ar = torch.arange(1, n_g + 1, device=roi_c.device, dtype=s_vals.dtype)
    gog_v = float((1.0 - 2.0 * ((s_vals * (n_g - idx_ar + 0.5) / n_g).sum() / s_vals.sum().clamp_min(1e-8))).item())
    sc_tog = (1.0 - alpha_gog) * tog_v + alpha_gog * gog_v

    # A3b: Dubois-Tenengrad (Ten_Re / (Im_Energy + 0.015) * (0.25 + Contrast_Re) * prior_tie)
    ten_re = (grad2_r * w_g).sum() / w_g_sum
    gx_i = im_f[:-1, 1:] - im_f[:-1, :-1]
    gy_i = im_f[1:, :-1] - im_f[:-1, :-1]
    im_grad_e = ((gx_i.square() + gy_i.square()) * w_g).sum() / w_g_sum
    im_mu = (im_f * w_roi).sum() / w_sum
    im_var = ((im_f - im_mu).square() * w_roi).sum() / w_sum
    im_energy = torch.sqrt((im_var + 0.25 * im_grad_e).clamp_min(1e-12))
    bg_med = re_f[bg_mask].median() if bg_mask.any() else torch.tensor(1.0, device=roi_c.device)
    core_vals = re_f[core_mask]
    k_q = max(1, int(round(0.10 * core_vals.numel())))
    core_q10 = torch.topk(core_vals, k=k_q, largest=False).values.mean()
    contrast = torch.clamp(bg_med - core_q10, min=0.0)
    sigma_p = max(1.2, 0.7 * half_w)
    prior_tie = math.exp(-0.5 * ((z_val - z_coarse) / sigma_p) ** 2) ** 0.25
    sc_dubois = float((ten_re / (im_energy + 0.015)) * (0.25 + contrast)) * prior_tie
    return sc_tog, sc_dubois


def _size_on_plane(plane_host: np.ndarray, x: float, y: float, span_px: float, pitch: float):
    h, w = plane_host.shape
    cx, cy = int(round(x)), int(round(y))
    span = max(3.5, float(span_px))
    radius = max(24, int(math.ceil(1.6 * span)))
    left, top = max(0, cx - radius), max(0, cy - radius)
    patch = plane_host[top:min(h, cy + radius), left:min(w, cx + radius)]
    if patch.size == 0:
        return None
    res = contour_metrics(patch, (cx - left, cy - top), (left, top), (h, w), span, pitch,
                          adaptive=True, include_bbox=True)
    if (res is None or res["longest_diameter_um"] / pitch > 0.38 * (2 * radius)) and radius < 256:
        r2 = min(256, max(radius * 2, 160))
        left2, top2 = max(0, cx - r2), max(0, cy - r2)
        patch2 = plane_host[top2:min(h, cy + r2), left2:min(w, cx + r2)]
        if patch2.size > 0:
            res2 = contour_metrics(patch2, (cx - left2, cy - top2), (left2, top2), (h, w),
                                   max(span, r2 * 0.5), pitch, adaptive=True, include_bbox=True)
            if res2 is not None:
                res = res2
    return res


def _finalize_metric_curve(
    pts: List[Tuple[float, float]],
    med_c: float,
    at_cb: bool,
    lo: float,
    hi: float,
    fine_step: float,
) -> Tuple[bool, float, float]:
    if len(pts) < 3:
        return False, 0.5 * (lo + hi), 0.0
    pts_s = sorted(pts)
    zs_a = np.array([p[0] for p in pts_s], dtype=np.float64)
    sc_a = np.array([p[1] for p in pts_s], dtype=np.float64)
    bi_f = int(np.argmax(sc_a))
    at_fb = bi_f in (0, len(zs_a) - 1)
    prom = float((sc_a[bi_f] - med_c) / max(abs(float(sc_a[bi_f])), 1e-6))
    step_f = float(zs_a[1] - zs_a[0]) if len(zs_a) > 1 else fine_step
    z_fine = float(np.clip(zs_a[bi_f] + _parabolic_substep(sc_a, bi_f, step_f), lo, hi))
    ok = (not at_cb) and (not at_fb) and (prom >= 0.12)
    return ok, z_fine, prom


@torch.inference_mode()
def search_and_measure_complex_focus(
    gray: np.ndarray,
    centers: np.ndarray,
    confidence: np.ndarray,
    depth_priors: np.ndarray,
    pitch: float,
    options: dict,
    direction: int,
    device: torch.device,
    check_stop: Callable[[], None],
    *,
    review_ctx: Optional[dict] = None,
    attention_map: Optional[np.ndarray] = None,
    batch_size: int = 4,
    use_morph_segmenter: bool = True,
    review_trigger_um: float = 100.0,
    return_review_bodies: bool = False,
    return_diagnostics: bool = False,
):
    """Single-pass full-frame complex wavefield cascade autofocusing (`A3a -> A3b -> z_coarse`) + sizing."""
    centers = np.asarray(centers, dtype=np.float64)
    depths = np.asarray(depth_priors, dtype=np.float64)
    n = len(centers)
    start_mm = float(options.get("start_mm", 0.0))
    stop_mm = float(options.get("stop_mm", 100.0))
    pred_d = decode_scale_priors(centers, depths, review_ctx)
    boxes = np.column_stack((
        centers[:, 0] - pred_d / 2.0, centers[:, 1] - pred_d / 2.0,
        centers[:, 0] + pred_d / 2.0, centers[:, 1] + pred_d / 2.0,
    )).astype(np.float32) if n else np.empty((0, 4), dtype=np.float32)

    summary = dict(
        mode="particles",
        method="complex_cascade_tog_dubois",
        clean_wavefield=True,
        eligible_candidates=n,
        coarse_layers=0,
        fine_layers=0,
        sizing_layers=0,
        tog_accepted=0,
        dubois_accepted=0,
        coarse_fallback=0,
        board_z_mm=None,
        board_status=None,
        flow_damping=0.0,
        attention_guided_focus=attention_map is not None,
        contour_segmenter="complex_morph_s3v2" if use_morph_segmenter else "legacy_contour_s0",
    )
    if n == 0:
        out = [boxes, [], summary, []]
        if return_review_bodies:
            out.append({})
        if return_diagnostics:
            out.append([])
        return tuple(out)

    bg_pod = review_ctx.get("bg_dn") if isinstance(review_ctx, dict) else None
    alpha_s2 = review_ctx.get("alpha_pod_s2") if isinstance(review_ctx, dict) else None
    i_clean = build_clean_transmittance(gray, bg_pod=bg_pod, alpha_pod_s2=alpha_s2, floor_dn=6.0)
    asm = FullFrameComplexASM(i_clean, float(pitch), device)
    h, w = asm.h, asm.w
    attn_src = np.asarray(attention_map, dtype=np.float32) if attention_map is not None else np.ones((h, w), dtype=np.float32)

    all_win = point_depth_windows(centers, depths)
    coarse_step = 0.25
    fine_step = 0.06
    meta = []
    coarse_req: Dict[float, List[int]] = defaultdict(list)

    for i in range(n):
        x, y, z_c = float(centers[i, 0]), float(centers[i, 1]), float(np.clip(depths[i], start_mm, stop_mm))
        cx, cy = int(round(x)), int(round(y))
        dp = float(pred_d[i])
        dof_mm = _dof_mm(dp * float(pitch))
        half_w = float(np.clip(max(1.0, 1.5 * dof_mm), 1.0, 2.2))
        lo = max(start_mm, max(float(all_win[i, 0]), z_c - half_w))
        hi = min(stop_mm, min(float(all_win[i, 1]), z_c + half_w))
        if hi - lo < 0.6:
            lo, hi = max(start_mm, z_c - 0.5), min(stop_mm, z_c + 0.5)
        rad = max(24, min(96, int(math.ceil(2.4 * max(dp, 6.0)))))
        side = 2 * rad
        attn_c = np.zeros((side, side), dtype=np.float32)
        y0, x0 = cy - rad, cx - rad
        sy0, sx0 = max(0, y0), max(0, x0)
        sy1, sx1 = min(h, y0 + side), min(w, x0 + side)
        if sy1 > sy0 and sx1 > sx0:
            attn_c[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = attn_src[sy0:sy1, sx0:sx1]
        wpack = _build_local_weights(side, dp, attn_c, asm.device)
        meta.append((i, cx, cy, z_c, dp, half_w, lo, hi, rad, wpack))

        z0 = round(math.ceil(lo / coarse_step) * coarse_step, 4)
        zs = np.arange(z0, hi + 1e-8, coarse_step)
        if len(zs) < 5:
            zs = np.linspace(lo, hi, 7)
        for z in zs:
            coarse_req[round(float(z), 4)].append(i)

    # Pass 1: Shared coarse layers computing BOTH ToG/GoG and Dubois-Tenengrad
    c_tog: Dict[int, List[Tuple[float, float]]] = defaultdict(list)
    c_dub: Dict[int, List[Tuple[float, float]]] = defaultdict(list)
    summary["coarse_layers"] = len(coarse_req)
    for z, f_hw in asm.propagate_depths(list(coarse_req.keys()), direction=direction, batch_size=batch_size, check_stop=check_stop):
        for i in coarse_req[round(z, 4)]:
            _, cx, cy, z_c, _dp, half_w, _lo, _hi, rad, wpack = meta[i]
            roi_c = _extract_roi_pad_complex(f_hw, cx, cy, rad)
            st, sd = _score_both_complex(roi_c, wpack, z, z_c, half_w)
            c_tog[i].append((z, st))
            c_dub[i].append((z, sd))

    # Schedule fine scan around BOTH A3a and A3b coarse peaks on one shared 0.06 mm grid
    fine_req: Dict[float, List[int]] = defaultdict(list)
    c_best_tog = {}
    c_best_dub = {}
    for item in meta:
        i, _, _, z_c, _, _, lo, hi, _, _ = item
        sched = set()
        for store, out_map in ((c_tog, c_best_tog), (c_dub, c_best_dub)):
            pts = sorted(store.get(i, []))
            if len(pts) < 3:
                out_map[i] = (z_c, 0.0, True)
                continue
            arr_s = np.array([v for _, v in pts], dtype=np.float64)
            bi_c = int(np.argmax(arr_s))
            z_pk_c = pts[bi_c][0]
            out_map[i] = (z_pk_c, float(np.median(arr_s)), bi_c in (0, len(arr_s) - 1))
            fl = max(lo, z_pk_c - 0.30)
            fh = min(hi, z_pk_c + 0.30)
            zf0 = round(math.ceil(fl / fine_step) * fine_step, 4)
            zsf = np.arange(zf0, fh + 1e-8, fine_step)
            if len(zsf) < 3:
                zsf = np.linspace(fl, fh, 5)
            for z in zsf:
                sched.add(round(float(z), 4))
        for zq in sched:
            fine_req[zq].append(i)

    # Pass 2: Shared fine layers computing BOTH ToG/GoG and Dubois-Tenengrad
    f_tog: Dict[int, List[Tuple[float, float]]] = defaultdict(list)
    f_dub: Dict[int, List[Tuple[float, float]]] = defaultdict(list)
    summary["fine_layers"] = len(fine_req)
    for z, f_hw in asm.propagate_depths(list(fine_req.keys()), direction=direction, batch_size=batch_size, check_stop=check_stop):
        for i in fine_req[round(z, 4)]:
            _, cx, cy, z_c, _dp, half_w, _lo, _hi, rad, wpack = meta[i]
            roi_c = _extract_roi_pad_complex(f_hw, cx, cy, rad)
            st, sd = _score_both_complex(roi_c, wpack, z, z_c, half_w)
            f_tog[i].append((z, st))
            f_dub[i].append((z, sd))

    # Cascade decision: A3a (ToG/GoG) -> A3b (Dubois-Tenengrad) -> z_coarse fallback
    results: List[FocusResult] = []
    size_req: Dict[float, List[int]] = defaultdict(list)
    diagnostics = []
    for item in meta:
        i, _, _, z_c, dp, _, lo, hi, _, _ = item
        zpk_t, med_t, cb_t = c_best_tog[i]
        zpk_d, med_d, cb_d = c_best_dub[i]
        pts_t = [p for p in f_tog.get(i, []) if abs(p[0] - zpk_t) <= 0.30 + 1e-6]
        pts_d = [p for p in f_dub.get(i, []) if abs(p[0] - zpk_d) <= 0.30 + 1e-6]
        ok_t, z_t, prom_t = _finalize_metric_curve(pts_t, med_t, cb_t, lo, hi, fine_step)
        ok_d, z_d, prom_d = _finalize_metric_curve(pts_d, med_d, cb_d, lo, hi, fine_step)

        if ok_t:
            z_use = z_t
            status = "accepted_complex_tog"
            prom_use = prom_t
            alt = z_d if (ok_d and abs(z_d - z_t) >= 0.5) else None
            summary["tog_accepted"] += 1
        elif ok_d:
            z_use = z_d
            status = "accepted_complex_dubois"
            prom_use = prom_d
            alt = None
            summary["dubois_accepted"] += 1
        else:
            z_use = z_c
            status = "flat_keep_coarse"
            prom_use = max(prom_t, prom_d)
            alt = None
            summary["coarse_fallback"] += 1

        results.append(FocusResult(coarse=z_c, depth=z_use, status=status,
                                   score=float(confidence[i]), prominence=prom_use, alternative=alt))
        size_req[round(round(z_use / 0.02) * 0.02, 4)].append(i)
        if return_diagnostics:
            diagnostics.append(dict(
                i=i, ok_t=ok_t, z_t=z_t, prom_t=prom_t,
                ok_d=ok_d, z_d=z_d, prom_d=prom_d,
                z_use=z_use, status=status, pred_d_px=dp,
            ))

    # Pass 3: Shared 0.02 mm full-frame clean complex sizing planes
    contours = [None] * n
    review_bodies = {}
    summary["sizing_layers"] = len(size_req)
    z_all_arr = np.array([float(r.depth) for r in results], dtype=np.float64)
    if use_morph_segmenter:
        from morph_contour_sizing import segment_particle_complex_morph

        for z, f_hw in asm.propagate_depths(list(size_req.keys()), direction=direction, batch_size=batch_size, check_stop=check_stop):
            re_host = f_hw.real.detach().cpu().numpy()
            im_host = f_hw.imag.detach().cpu().numpy()
            int_host = (re_host * re_host + im_host * im_host).astype(np.float32)
            for i in size_req[round(z, 4)]:
                zi = z_all_arr[i]
                coplanar = [
                    (float(centers[j, 0]), float(centers[j, 1]))
                    for j in range(n) if j != i and abs(z_all_arr[j] - zi) <= 3.0
                ]
                c_dict, rev_body = segment_particle_complex_morph(
                    int_host, re_host, im_host, attn_src,
                    float(centers[i, 0]), float(centers[i, 1]), float(pred_d[i]), float(pitch),
                    coplanar,
                    include_bbox=True,
                    focus_accepted=(results[i].status != "flat_keep_coarse"),
                    return_review_body=True,
                    review_trigger_um=float(review_trigger_um),
                )
                contours[i] = c_dict
                if rev_body is not None:
                    review_bodies[i + 1] = rev_body
    else:
        for z, f_hw in asm.propagate_depths(list(size_req.keys()), direction=direction, batch_size=batch_size, check_stop=check_stop):
            int_host = f_hw.abs().square().detach().cpu().numpy()
            for i in size_req[round(z, 4)]:
                contours[i] = _size_on_plane(int_host, float(centers[i, 0]), float(centers[i, 1]), float(pred_d[i]), float(pitch))

    del asm
    out = [boxes, results, summary, contours]
    if return_review_bodies:
        out.append(review_bodies)
    if return_diagnostics:
        out.append(diagnostics)
    return tuple(out)
