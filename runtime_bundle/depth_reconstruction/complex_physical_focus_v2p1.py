"""ALGO-004 v2 (ALGO-006, v2b): Physics-Verified Consensus Complex Wavefield Autofocusing.

Isolated implementation for the 6-arm dual-domain ablation (`V0`-`V5`) + `DATA-006` frontend probe.
Maintains 100% output contract compatibility with `complex_physical_focus.py`:
returns `(boxes, results, summary, contours[, review_bodies][, diagnostics])`.

Design locked after Gate 0 root-cause physics discovery (v2a negative result archived):
  - Why v2a failed: `field_in = sqrt(I_clean) + 0j` is purely real at `z=0`, so `Im(U)=0` at `z=0`
    and `Im_Energy` drops gently toward `z=0` on large particles (`d>=24 px`). Making `1/(Im+0.015)`
    unconditional primary with `flattop_prior` and widening downward toward `z=0` caused `-2.3 to -4.6 mm`
    near-plane pull. Furthermore, Laplacian-based `im_floor` inflated clean bright regions `2.6x-4.7x`.
  - v2b verified fixes:
    1. FF-04 (priority & consistency): Physics-verified consensus (`ToG/GoG` <-> `Dubois-Tenengrad`).
       Both require absorption contrast (`con>=0.04` & relative to `con_max`); on disagreement, `ToG`
       is overridden by `Dubois` unless supported by `Dubois` (`>=0.55`) & contrast (`>=0.85`), OR
       `Dubois` shows near-plane `Im=0` downward bias on large/shallow particles (`dp>=16` or `lo<5`).
    2. FF-03 (dark flame noise): Adaptive `fd_eff` from `bg_eff < 40 DN` + dark-only `im_floor`
       (`0.015 + 0.015 * (1 - min(local_bg / 30, 1))^2`, bright `>=30 DN` stays strictly `0.015`).
    3. FF-02 (window & wing): Depth-aware `[1.2, 3.0] mm` base + `z>=5 mm` & contrast-rising guarded
       one-shot `+1.5 mm` wing expansion (cap `4.5 mm`), never expanding downward on flat large-particle slopes.
    4. FF-04 (neighbor hijacking): 3D depth-local slab attention `[k-1, k+1]` + edge-safe out-of-plane
       neighbor exclusion mask protecting target core `r <= max(2.5, 0.70*dp)`.
    5. FF-05 (context parity): Multi-band `review_ctx["bands"]` routing for `stitch_2band` + shared
       single-particle curve API `score_single_particle_curve_v2`.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

from hybrid_physical_focus import FocusResult, point_depth_windows
from overlap3d_v2.features import SLAB_MM_V2
from pod_attention_inference import contour_metrics

_ASM_GRID_CACHE: Dict[Tuple[int, int, float, float, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


@dataclass(frozen=True)
class FocusV2Config:
    """Single-variable ablation configuration for ALGO-004 v2b (`V0`-`V5`)."""

    name: str = "V5_full_v2_nbexcl"
    phys_consensus: bool = True
    adaptive_dark_floor: bool = True
    adaptive_window_wing: bool = True
    use_3d_local_attn: bool = True
    use_neighbor_exclusion: bool = True

    # Transmittance & dark-only im_floor parameters (FF-03)
    floor_dn: float = 6.0
    b_ref_dn: float = 40.0
    c_dark_dn: float = 20.0
    c_mad_dn: float = 0.0
    im_floor_base: float = 0.015
    im_floor_dark_add: float = 0.015
    im_floor_bg_ref: float = 30.0

    # Consensus & physical consistency thresholds (FF-04)
    prom_min: float = 0.12
    contrast_min: float = 0.04
    tog_contrast_rel_min: float = 0.65
    dub_contrast_rel_min: float = 0.60
    consensus_dub_rel: float = 0.55
    consensus_con_rel: float = 0.85

    # Window & wing expansion (FF-02)
    base_hw_min: float = 1.2
    base_hw_max: float = 3.0
    wing_step_mm: float = 1.5
    wing_max_mm: float = 4.5
    wing_lower_guard_mm: float = 5.0

    # ALGO-007 Phase 1 upgrades (all toggleable; default ON)
    use_floor_scale_lookup: bool = True
    apply_phys_scale_cap: bool = True
    near_cam_lo_guard: bool = True
    enable_ws_guard: bool = True
    enable_coplanar_dedup: bool = True
    enable_shadow_suppress: bool = True

    @classmethod
    def v0_baseline(cls) -> "FocusV2Config":
        return cls(
            name="V0_v1_baseline",
            phys_consensus=False,
            adaptive_dark_floor=False,
            adaptive_window_wing=False,
            use_3d_local_attn=False,
            use_neighbor_exclusion=False,
            enable_coplanar_dedup=False,
        )

    @classmethod
    def v1_phys_consensus(cls) -> "FocusV2Config":
        return cls(
            name="V1_phys_consensus",
            phys_consensus=True,
            adaptive_dark_floor=False,
            adaptive_window_wing=False,
            use_3d_local_attn=False,
            use_neighbor_exclusion=False,
            enable_coplanar_dedup=False,
        )

    @classmethod
    def v2_adaptive_dark_floor(cls) -> "FocusV2Config":
        return cls(
            name="V2_adaptive_dark_floor",
            phys_consensus=True,
            adaptive_dark_floor=True,
            adaptive_window_wing=False,
            use_3d_local_attn=False,
            use_neighbor_exclusion=False,
            enable_coplanar_dedup=False,
        )

    @classmethod
    def v3_safe_window_wing(cls) -> "FocusV2Config":
        return cls(
            name="V3_safe_window_wing",
            phys_consensus=True,
            adaptive_dark_floor=True,
            adaptive_window_wing=True,
            use_3d_local_attn=False,
            use_neighbor_exclusion=False,
            enable_coplanar_dedup=False,
        )

    @classmethod
    def v4_3d_local_attn(cls) -> "FocusV2Config":
        return cls(
            name="V4_3d_local_attn",
            phys_consensus=True,
            adaptive_dark_floor=True,
            adaptive_window_wing=True,
            use_3d_local_attn=True,
            use_neighbor_exclusion=False,
            enable_coplanar_dedup=False,
        )

    @classmethod
    def v5_full_v2(cls) -> "FocusV2Config":
        return cls(
            name="V5_full_v2_nbexcl",
            use_floor_scale_lookup=False,
            apply_phys_scale_cap=False,
            near_cam_lo_guard=False,
            enable_ws_guard=False,
            enable_coplanar_dedup=False,
            enable_shadow_suppress=False,
        )

    @classmethod
    def algo006_v5(cls) -> "FocusV2Config":
        return cls.v5_full_v2()

    @classmethod
    def algo007_full(cls) -> "FocusV2Config":
        return cls(
            name="ALGO007_full_v2p2",
            use_floor_scale_lookup=True,
            apply_phys_scale_cap=True,
            near_cam_lo_guard=True,
            enable_ws_guard=True,
            enable_coplanar_dedup=True,
            enable_shadow_suppress=True,
        )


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
    key = (h, w, round(float(pitch_um), 5), round(float(wavelength_nm), 2), dev_key)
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


def build_clean_transmittance_v2(
    gray: np.ndarray,
    bg_pod: Optional[np.ndarray] = None,
    alpha_pod_s2: Optional[np.ndarray] = None,
    mad_s2: Optional[np.ndarray] = None,
    *,
    floor_dn: float = 6.0,
    adaptive_dark: bool = True,
    b_ref: float = 40.0,
    c_dark: float = 20.0,
    c_mad: float = 0.0,
    return_bg_eff: bool = False,
):
    """Build regularized clean relative transmittance `I_clean` and optional effective bg `bg_eff`."""
    raw = np.asarray(gray, dtype=np.float32)
    env_raw = cv2.GaussianBlur(raw, (0, 0), sigmaX=32.0, sigmaY=32.0, borderType=cv2.BORDER_REFLECT101)
    if bg_pod is not None and bg_pod.shape == raw.shape:
        bg_f = np.asarray(bg_pod, dtype=np.float32)
        if alpha_pod_s2 is not None:
            a = cv2.resize(
                np.asarray(alpha_pod_s2, dtype=np.float32),
                (raw.shape[1], raw.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
            a = np.clip(a, 0.0, 1.0)
        else:
            a = np.full(raw.shape, 0.85, dtype=np.float32)
        bg_eff = a * bg_f + (1.0 - a) * env_raw
    else:
        bg_eff = env_raw

    fd = float(floor_dn)
    if adaptive_dark:
        fd_eff = fd + float(c_dark) * np.square(1.0 - np.clip(bg_eff / max(float(b_ref), 1.0), 0.0, 1.0))
        if mad_s2 is not None and float(c_mad) > 0.0:
            mad_arr = np.asarray(mad_s2, dtype=np.float32)
            if mad_arr.shape != raw.shape:
                mad_arr = cv2.resize(mad_arr, (raw.shape[1], raw.shape[0]), interpolation=cv2.INTER_LINEAR)
            fd_eff = fd_eff + float(c_mad) * np.maximum(mad_arr, 0.0)
        i_clean = np.clip((raw + fd_eff) / (np.maximum(bg_eff, fd) + fd_eff), 0.05, 2.5).astype(np.float32)
    else:
        i_clean = np.clip((raw + fd) / (np.maximum(bg_eff, fd) + fd), 0.05, 2.5).astype(np.float32)

    if return_bg_eff:
        return i_clean, bg_eff.astype(np.float32, copy=False)
    return i_clean


def _select_band_ctx(z_mm: float, review_ctx: Optional[dict]) -> Optional[dict]:
    """Resolve active band context for single-band or `stitch_2band` multi-band `review_ctx`."""
    if not isinstance(review_ctx, dict):
        return None
    bands = review_ctx.get("bands")
    if isinstance(bands, (list, tuple)) and len(bands) > 0:
        if len(bands) == 1:
            return bands[0] if isinstance(bands[0], dict) else None
        split_mm = float(review_ctx.get("split_mm", 50.0))
        idx = 0 if float(z_mm) < split_mm else min(1, len(bands) - 1)
        if len(bands) > 2:
            for b in bands:
                if isinstance(b, dict) and float(b.get("z_min_mm", 0.0)) <= float(z_mm) < float(b.get("z_max_mm", 100.0)):
                    return b
        cand = bands[idx]
        return cand if isinstance(cand, dict) else None
    return review_ctx


def decode_scale_priors_v2(
    centers: np.ndarray,
    depths: np.ndarray,
    review_ctx: Optional[dict],
    *,
    fallback_px: float = 12.0,
    pitch_um: Optional[float] = None,
    use_floor: bool = True,
    apply_phys_cap: bool = True,
) -> np.ndarray:
    """Decode `pred_d_px` with multi-band `stitch_2band` routing support (FF-05)."""
    n = len(centers)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if not isinstance(review_ctx, dict):
        return np.full(n, float(fallback_px), dtype=np.float64)
    pred_d = np.empty(n, dtype=np.float64)
    for i in range(n):
        x, y, z = float(centers[i, 0]), float(centers[i, 1]), float(depths[i])
        bctx = _select_band_ctx(z, review_ctx)
        scale_20 = bctx.get("scale_20") if isinstance(bctx, dict) else None
        if scale_20 is None or np.ndim(scale_20) != 3:
            pred_d[i] = float(fallback_px)
            continue
        ns, sh, sw = scale_20.shape
        z_min = float(bctx.get("z_min_mm", 0.0))
        z_max = float(bctx.get("z_max_mm", ns * SLAB_MM_V2))
        slab_mm = max((z_max - z_min) / max(ns, 1), 1e-3)
        k = int(np.clip(np.floor((z - z_min) / slab_mm), 0, ns - 1))
        if use_floor:
            ix = int(np.clip(math.floor(x / 2.0), 0, sw - 1))
            iy = int(np.clip(math.floor(y / 2.0), 0, sh - 1))
        else:
            ix = int(np.clip(round(x / 2.0), 0, sw - 1))
            iy = int(np.clip(round(y / 2.0), 0, sh - 1))
        log_s = float(np.clip(scale_20[k, iy, ix], -1.8, 3.0))
        d_val = 10.0 * math.exp(log_s)
        if apply_phys_cap and pitch_um is not None:
            d_cap = min(120.0, 500.0 / max(float(pitch_um), 1.0))
            d_val = min(d_val, d_cap)
        pred_d[i] = d_val
    return pred_d


def _extract_3d_local_attn_crop(
    review_ctx: Optional[dict],
    z_c: float,
    cx: int,
    cy: int,
    rad: int,
    full_h: int,
    full_w: int,
) -> Optional[np.ndarray]:
    """Slice 3D `vote_fg_20` (and optional `cls_logits_20`) over slabs `[k-1, k+1]` at particle ROI."""
    bctx = _select_band_ctx(z_c, review_ctx)
    if not isinstance(bctx, dict):
        return None
    vote_20 = bctx.get("vote_fg_20")
    cls_20 = bctx.get("cls_logits_20")
    if vote_20 is None and cls_20 is None:
        return None
    ref = vote_20 if vote_20 is not None else cls_20
    if np.ndim(ref) != 3:
        return None
    ns, sh, sw = ref.shape
    z_min = float(bctx.get("z_min_mm", 0.0))
    z_max = float(bctx.get("z_max_mm", ns * SLAB_MM_V2))
    slab_mm = max((z_max - z_min) / max(ns, 1), 1e-3)
    k = int(np.clip(np.floor((z_c - z_min) / slab_mm), 0, ns - 1))
    k0, k1 = max(0, k - 1), min(ns, k + 2)

    sx_scale = float(full_w) / float(max(sw, 1))
    sy_scale = float(full_h) / float(max(sh, 1))
    sx_scale = 2.0 if abs(sx_scale - 2.0) < 0.15 else sx_scale
    sy_scale = 2.0 if abs(sy_scale - 2.0) < 0.15 else sy_scale

    side = 2 * rad
    x0_f, y0_f = cx - rad, cy - rad
    x1_f, y1_f = x0_f + side, y0_f + side
    hx0 = max(0, int(math.floor(x0_f / sx_scale)) - 1)
    hy0 = max(0, int(math.floor(y0_f / sy_scale)) - 1)
    hx1 = min(sw, int(math.ceil(x1_f / sx_scale)) + 2)
    hy1 = min(sh, int(math.ceil(y1_f / sy_scale)) + 2)
    if hx1 <= hx0 or hy1 <= hy0:
        return None

    loc_map = None
    if vote_20 is not None and np.ndim(vote_20) == 3:
        loc_map = np.asarray(vote_20[k0:k1, hy0:hy1, hx0:hx1], dtype=np.float32).max(axis=0)
    if cls_20 is not None and np.ndim(cls_20) == 3:
        c_logits = np.clip(np.asarray(cls_20[k0:k1, hy0:hy1, hx0:hx1], dtype=np.float32), -20.0, 20.0)
        c_prob = (1.0 / (1.0 + np.exp(-c_logits))).max(axis=0)
        loc_map = c_prob if loc_map is None else np.maximum(loc_map, c_prob)

    if loc_map is None:
        return None

    map_x = (np.arange(x0_f, x1_f, dtype=np.float32) / sx_scale) - float(hx0)
    map_y = (np.arange(y0_f, y1_f, dtype=np.float32) / sy_scale) - float(hy0)
    gx, gy = np.meshgrid(map_x, map_y)
    crop = cv2.remap(
        np.ascontiguousarray(loc_map, dtype=np.float32),
        gx, gy,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    return np.clip(crop, 0.0, 1.0)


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
        depths: Sequence[float],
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


def _build_local_weights_v2(
    side: int,
    dp: float,
    attn_crop: np.ndarray,
    device: torch.device,
    *,
    cx: float = 0.0,
    cy: float = 0.0,
    z_c: float = 0.0,
    neighbors: Optional[np.ndarray] = None,
    use_neighbor_exclusion: bool = False,
):
    """Build local ROI, gradient, background, and core masks with edge-safe out-of-plane neighbor exclusion."""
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

    bg_mask = (r_px >= r_roi * 1.05) & (r_px <= min(side * 0.45, r_roi * 1.55))
    core_mask = r_px <= max(2.5, min(side * 0.28, 0.85 * dp))

    n_excluded = 0
    if use_neighbor_exclusion and neighbors is not None and len(neighbors) > 0:
        nb_arr = np.asarray(neighbors, dtype=np.float64)
        dx = nb_arr[:, 0] - float(cx)
        dy = nb_arr[:, 1] - float(cy)
        dist = np.hypot(dx, dy)
        dz = np.abs(nb_arr[:, 2] - float(z_c))
        min_d = max(0.75 * float(dp), 4.0)
        sel = (nb_arr[:, 3] >= 0.25) & (dz >= 1.2) & (dist > min_d) & (dist <= 1.5 * r_roi)
        if np.any(sel):
            excl = torch.ones((side, side), dtype=torch.float32, device=device)
            for j in np.flatnonzero(sel):
                lx = float(dx[j])
                ly = float(dy[j])
                dp_j = float(max(nb_arr[j, 4], 4.0))
                r_ex = max(3.0, min(0.45 * dp_j, 0.42 * float(dist[j])))
                d2 = (xx - lx).square() + (yy - ly).square()
                excl = excl * (1.0 - 0.90 * torch.exp(-0.5 * d2 / (r_ex * r_ex)))
                n_excluded += 1
            protect = r_px <= max(2.5, 0.70 * float(dp))
            excl = torch.where(protect, torch.ones_like(excl), excl)
            w_roi = w_roi * excl
            bg_filt = bg_mask & (excl >= 0.50)
            if int(bg_filt.sum().item()) >= 16:
                bg_mask = bg_filt

    w_g = w_roi[:-1, :-1]
    w_g_sum = w_g.sum().clamp_min(1e-6)
    w_sum = w_roi.sum().clamp_min(1e-6)
    idx_g = (w_g > 0.05)
    if int(idx_g.sum().item()) < 16:
        idx_g = r_px[:-1, :-1] <= max(8.0, min(side * 0.35, 1.5 * dp))
    alpha_gog = float(np.clip((dp - 8.0) / 20.0, 0.0, 0.65))
    return w_roi, w_sum, w_g, w_g_sum, idx_g, alpha_gog, bg_mask, core_mask, n_excluded


def _get_dark_im_floor(bg_eff: Optional[np.ndarray], cx: int, cy: int, cfg: FocusV2Config) -> float:
    if (not cfg.adaptive_dark_floor) or bg_eff is None:
        return float(cfg.im_floor_base)
    h, w = bg_eff.shape
    y0, y1 = max(0, cy - 2), min(h, cy + 3)
    x0, x1 = max(0, cx - 2), min(w, cx + 3)
    local_bg = float(np.median(bg_eff[y0:y1, x0:x1])) if (y1 > y0 and x1 > x0) else 255.0
    t = 1.0 - min(max(local_bg, 0.0) / max(float(cfg.im_floor_bg_ref), 1.0), 1.0)
    return float(cfg.im_floor_base) + float(cfg.im_floor_dark_add) * (t * t)


def _score_both_complex_v2(
    roi_c: torch.Tensor,
    wpack,
    z_val: float,
    z_coarse: float,
    half_w: float,
    *,
    im_floor: float = 0.015,
    phys_consensus: bool = False,
) -> Tuple[float, float, float, float, float]:
    """Compute `(sc_tog, sc_dubois, ten_re, im_energy, contrast)` in one pass."""
    w_roi, w_sum, w_g, w_g_sum, idx_g, alpha_gog, bg_mask, core_mask = wpack[:8]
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

    # A3b: Dubois-Tenengrad
    ten_re_t = (grad2_r * w_g).sum() / w_g_sum
    gx_i = im_f[:-1, 1:] - im_f[:-1, :-1]
    gy_i = im_f[1:, :-1] - im_f[:-1, :-1]
    im_grad_e = ((gx_i.square() + gy_i.square()) * w_g).sum() / w_g_sum
    im_mu = (im_f * w_roi).sum() / w_sum
    im_var = ((im_f - im_mu).square() * w_roi).sum() / w_sum
    im_energy_t = torch.sqrt((im_var + 0.25 * im_grad_e).clamp_min(1e-12))
    bg_med = re_f[bg_mask].median() if bg_mask.any() else torch.tensor(1.0, device=roi_c.device)
    core_vals = re_f[core_mask]
    k_q = max(1, int(round(0.10 * core_vals.numel())))
    core_q10 = torch.topk(core_vals, k=k_q, largest=False).values.mean()
    contrast_t = torch.clamp(bg_med - core_q10, min=0.0)

    sigma_p = max(1.3, 0.75 * half_w) if phys_consensus else max(1.2, 0.7 * half_w)
    prior_tie = math.exp(-0.5 * ((z_val - z_coarse) / sigma_p) ** 2) ** 0.25
    ten_re = float(ten_re_t.item())
    im_energy = float(im_energy_t.item())
    contrast = float(contrast_t.item())
    sc_dubois = float((ten_re / (im_energy + float(im_floor))) * (0.25 + contrast)) * prior_tie
    return sc_tog, sc_dubois, ten_re, im_energy, contrast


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
    prom_min: float = 0.12,
) -> Tuple[bool, float, float, bool]:
    if len(pts) < 3:
        return False, 0.5 * (lo + hi), 0.0, False
    pts_s = sorted(pts)
    zs_a = np.array([p[0] for p in pts_s], dtype=np.float64)
    sc_a = np.array([p[1] for p in pts_s], dtype=np.float64)
    bi_f = int(np.argmax(sc_a))
    at_fb = bi_f in (0, len(zs_a) - 1)
    prom = float((sc_a[bi_f] - med_c) / max(abs(float(sc_a[bi_f])), 1e-6))
    step_f = float(zs_a[1] - zs_a[0]) if len(zs_a) > 1 else fine_step
    z_fine = float(np.clip(zs_a[bi_f] + _parabolic_substep(sc_a, bi_f, step_f), lo, hi))
    ok = (not at_cb) and (not at_fb) and (prom >= float(prom_min))
    return ok, z_fine, prom, at_fb


def _interp_metric(pts_dict: Dict[float, Tuple[float, float, float, float, float]], z_query: float, col: int) -> float:
    if not pts_dict:
        return 0.0
    zs = sorted(pts_dict.keys())
    if z_query <= zs[0]:
        return float(pts_dict[zs[0]][col])
    if z_query >= zs[-1]:
        return float(pts_dict[zs[-1]][col])
    lo, hi = 0, len(zs) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if zs[mid] <= z_query:
            lo = mid
        else:
            hi = mid
    zl, zr = zs[lo], zs[hi]
    if zr - zl <= 1e-9:
        return float(pts_dict[zl][col])
    t = (z_query - zl) / (zr - zl)
    return float((1.0 - t) * pts_dict[zl][col] + t * pts_dict[zr][col])


def _decide_particle_v2(
    *,
    z_c: float,
    dp: float,
    dof_mm: float,
    lo: float,
    hi: float,
    fine_step: float,
    c_all_dict: Dict[float, Tuple[float, float, float, float, float]],
    f_all_dict: Dict[float, Tuple[float, float, float, float, float]],
    cfg: FocusV2Config,
) -> dict:
    """Apply either v1 cascade (`V0`) or v2b physics-verified consensus (`V1`-`V5`)."""
    merged: Dict[float, Tuple[float, float, float, float, float]] = dict(c_all_dict)
    merged.update(f_all_dict)

    c_pts = sorted(c_all_dict.items())
    if len(c_pts) < 3:
        return dict(
            z_use=z_c, status="flat_keep_coarse", prom=0.0, alt=None,
            at_cb_t=True, at_cb_d=True, at_fb_t=True, at_fb_d=True,
            ok_t=False, ok_d=False, z_t=z_c, z_d=z_c, prom_t=0.0, prom_d=0.0,
            phys_ok=False, im_at_use=0.0, con_at_use=0.0, im_min=0.0, con_max=0.0,
        )

    c_tog_arr = np.array([v[0] for _, v in c_pts], dtype=np.float64)
    c_dub_arr = np.array([v[1] for _, v in c_pts], dtype=np.float64)
    bi_ct = int(np.argmax(c_tog_arr))
    bi_cd = int(np.argmax(c_dub_arr))
    zpk_t, med_t, cb_t = c_pts[bi_ct][0], float(np.median(c_tog_arr)), bi_ct in (0, len(c_pts) - 1)
    zpk_d, med_d, cb_d = c_pts[bi_cd][0], float(np.median(c_dub_arr)), bi_cd in (0, len(c_pts) - 1)

    pts_t = [(z, v[0]) for z, v in f_all_dict.items() if abs(z - zpk_t) <= 0.30 + 1e-6]
    pts_d = [(z, v[1]) for z, v in f_all_dict.items() if abs(z - zpk_d) <= 0.30 + 1e-6]
    ok_t_c, z_t, prom_t, fb_t = _finalize_metric_curve(pts_t, med_t, cb_t, lo, hi, fine_step, cfg.prom_min)
    ok_d_c, z_d, prom_d, fb_d = _finalize_metric_curve(pts_d, med_d, cb_d, lo, hi, fine_step, cfg.prom_min)

    all_vals = list(merged.values())
    con_max = max(v[4] for v in all_vals)
    dub_max = max(v[1] for v in all_vals)
    im_min = min(v[3] for v in all_vals)
    im_max = max(v[3] for v in all_vals)
    im_span = max(im_max - im_min, 1e-6)

    if not cfg.phys_consensus:
        # Exact V0 (ALGO-004 v1) cascade: A3a ToG -> A3b Dubois -> z_coarse
        if ok_t_c:
            z_use, status, prom_use = z_t, "accepted_complex_tog", prom_t
            alt = z_d if (ok_d_c and abs(z_d - z_t) >= 0.5) else None
        elif ok_d_c:
            z_use, status, prom_use, alt = z_d, "accepted_complex_dubois", prom_d, None
        else:
            z_use, status, prom_use, alt = z_c, "flat_keep_coarse", max(prom_t, prom_d), None
    else:
        con_t = _interp_metric(merged, z_t, 4)
        dub_t = _interp_metric(merged, z_t, 1)
        con_d = _interp_metric(merged, z_d, 4)
        ok_t_v = ok_t_c and (con_t >= cfg.contrast_min) and (con_t >= cfg.tog_contrast_rel_min * con_max)
        ok_d_v = ok_d_c and (con_d >= cfg.contrast_min) and (con_d >= cfg.dub_contrast_rel_min * con_max)

        alt = None
        if ok_t_v and ok_d_v:
            tol = max(0.50, 0.35 * dof_mm)
            if abs(z_t - z_d) <= tol:
                z_use, status, prom_use = z_t, "accepted_consensus_tog", prom_t
            else:
                dub_rel = dub_t / max(dub_max, 1e-8)
                con_rel = con_t / max(con_d, 1e-6)
                dub_near_bias = (z_d < z_t) and (dp >= 16.0 or lo < 5.0) and (con_rel >= cfg.consensus_con_rel)
                if (dub_rel >= cfg.consensus_dub_rel and con_rel >= cfg.consensus_con_rel) or dub_near_bias:
                    z_use, status, prom_use, alt = z_t, "accepted_complex_tog", prom_t, z_d
                else:
                    z_use, status, prom_use, alt = z_d, "accepted_dubois_override", prom_d, z_t
        elif ok_t_v:
            z_use, status, prom_use = z_t, "accepted_complex_tog", prom_t
        elif ok_d_v:
            z_use, status, prom_use = z_d, "accepted_complex_dubois", prom_d
        else:
            z_use, status, prom_use = z_c, "flat_keep_coarse", max(prom_t, prom_d)

    con_u = _interp_metric(merged, z_use, 4)
    im_u = _interp_metric(merged, z_use, 3)
    con_ok = (con_u >= cfg.contrast_min) and (con_u >= cfg.dub_contrast_rel_min * con_max)
    im_ok = True if lo < 5.0 else (((im_u - im_min) / im_span <= 0.65) or (im_u <= 1.25 * im_min + 0.015))
    phys_ok = bool(con_ok and im_ok)
    return dict(
        z_use=z_use, status=status, prom=prom_use, alt=alt,
        at_cb_t=cb_t, at_cb_d=cb_d, at_fb_t=fb_t, at_fb_d=fb_d,
        ok_t=ok_t_c, ok_d=ok_d_c, z_t=z_t, z_d=z_d, prom_t=prom_t, prom_d=prom_d,
        phys_ok=phys_ok, im_at_use=im_u, con_at_use=con_u, im_min=im_min, con_max=con_max,
    )


def _get_particle_attn_crop(
    *,
    z_c: float,
    cx: int,
    cy: int,
    rad: int,
    attn_src: np.ndarray,
    review_ctx: Optional[dict],
    use_3d_local_attn: bool,
) -> np.ndarray:
    h, w = attn_src.shape
    if use_3d_local_attn:
        loc = _extract_3d_local_attn_crop(review_ctx, z_c, cx, cy, rad, h, w)
        if loc is not None:
            return loc
    side = 2 * rad
    attn_c = np.zeros((side, side), dtype=np.float32)
    y0, x0 = cy - rad, cx - rad
    sy0, sx0 = max(0, y0), max(0, x0)
    sy1, sx1 = min(h, y0 + side), min(w, x0 + side)
    if sy1 > sy0 and sx1 > sx0:
        attn_c[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = attn_src[sy0:sy1, sx0:sx1]
    return attn_c


@torch.inference_mode()
def score_single_particle_curve_v2(
    asm: FullFrameComplexASM,
    bg_eff: Optional[np.ndarray],
    cx: float,
    cy: float,
    z_c: float,
    dp: float,
    pitch: float,
    z_grid: Sequence[float],
    *,
    direction: int = 1,
    attention_map: Optional[np.ndarray] = None,
    review_ctx: Optional[dict] = None,
    all_neighbors: Optional[np.ndarray] = None,
    cfg: Optional[FocusV2Config] = None,
    batch_size: int = 8,
) -> dict:
    """Shared single-particle curve evaluator guaranteeing 100% batch/interactive parity."""
    cfg = cfg or FocusV2Config.algo007_full()
    h, w = asm.h, asm.w
    z_list = sorted(float(z) for z in z_grid)
    if not z_list:
        return dict(z_mm=[], dubois_scores=[], tog_scores=[], im_energy=[], contrast=[],
                    peak_z_mm=float(z_c), status="flat_keep_coarse", prominence=0.0, phys_consistent=False)
    lo, hi = z_list[0], z_list[-1]
    half_w = max(1.2, 0.5 * (hi - lo))
    dof_mm = _dof_mm(dp * float(pitch))
    rad = max(24, min(96, int(math.ceil(2.4 * max(dp, 6.0)))))
    side = 2 * rad
    icx, icy = int(round(cx)), int(round(cy))
    attn_src = np.asarray(attention_map, dtype=np.float32) if attention_map is not None else np.ones((h, w), dtype=np.float32)
    attn_c = _get_particle_attn_crop(
        z_c=float(z_c), cx=icx, cy=icy, rad=rad, attn_src=attn_src,
        review_ctx=review_ctx, use_3d_local_attn=cfg.use_3d_local_attn,
    )
    wpack = _build_local_weights_v2(
        side, float(dp), attn_c, asm.device,
        cx=float(cx), cy=float(cy), z_c=float(z_c),
        neighbors=all_neighbors, use_neighbor_exclusion=cfg.use_neighbor_exclusion,
    )
    im_floor = _get_dark_im_floor(bg_eff, icx, icy, cfg)

    pts: Dict[float, Tuple[float, float, float, float, float]] = {}
    for zv, f_hw in asm.propagate_depths(z_list, direction=direction, batch_size=batch_size):
        roi_c = _extract_roi_pad_complex(f_hw, icx, icy, rad)
        pts[round(zv, 5)] = _score_both_complex_v2(
            roi_c, wpack, zv, float(z_c), half_w,
            im_floor=im_floor, phys_consensus=cfg.phys_consensus,
        )

    zs = sorted(pts.keys())
    step = float(zs[1] - zs[0]) if len(zs) > 1 else 0.06
    dec = _decide_particle_v2(
        z_c=float(z_c), dp=float(dp), dof_mm=dof_mm, lo=lo, hi=hi, fine_step=step,
        c_all_dict=pts, f_all_dict=pts, cfg=cfg,
    )
    return dict(
        z_mm=zs,
        dubois_scores=[pts[z][1] for z in zs],
        tog_scores=[pts[z][0] for z in zs],
        ten_re=[pts[z][2] for z in zs],
        im_energy=[pts[z][3] for z in zs],
        contrast=[pts[z][4] for z in zs],
        peak_z_mm=float(dec["z_use"]),
        status=dec["status"],
        prominence=float(dec["prom"]),
        phys_consistent=bool(dec["phys_ok"]),
        im_floor=float(im_floor),
        n_excluded=int(wpack[8]),
        decision=dec,
    )


def dedup_coplanar_contours(
    centers: np.ndarray,
    confidence: np.ndarray,
    results: List[FocusResult],
    contours: List[Optional[dict]],
    pitch_um: float,
    *,
    review_bodies: Optional[dict] = None,
    diagnostics: Optional[list] = None,
) -> int:
    """ALGO-007 v2.2: merge duplicate post-segmentation detections sharing the same 3D contour.

    Priority: accepted physical focus peaks always beat `flat_keep_coarse`, then higher confidence.
    NEVER merges genuine 3D line-of-sight stacked particles (`|dz| > r_z`) or properly split
    adjacent touching particles (low IoU/IoMin and separated centroids).
    """
    n = len(results)
    if n <= 1:
        return 0
    pitch = max(float(pitch_um), 1e-6)
    valid = [i for i in range(n) if contours[i] is not None]
    if len(valid) <= 1:
        return 0

    meta = {}
    for i in valid:
        c = contours[i]
        x0 = float(c.get("contour_left_px", centers[i, 0]))
        y0 = float(c.get("contour_top_px", centers[i, 1]))
        x1 = float(c.get("contour_right_px", centers[i, 0]))
        y1 = float(c.get("contour_bottom_px", centers[i, 1]))
        area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
        eq_um = float(c.get("apparent_equivalent_diameter_um", 0.0) or 0.0)
        eq_px = eq_um / pitch
        cx = float(c.get("centroid_x_px", centers[i, 0]))
        cy = float(c.get("centroid_row_px_from_top", centers[i, 1]))
        z_i = float(results[i].depth)
        r_z = min(3.5, max(1.5, 1.5 * _dof_mm(eq_um)))
        snap_shift = math.hypot(cx - float(centers[i, 0]), cy - float(centers[i, 1]))
        on_body = snap_shift <= max(4.0, 0.50 * eq_px)
        meta[i] = (x0, y0, x1, y1, area, cx, cy, eq_px, z_i, r_z, snap_shift, on_body)

    order = sorted(
        valid,
        key=lambda i: (
            -(0 if results[i].status == "flat_keep_coarse" else 1),  # accepted focus peak first
            -(1 if meta[i][11] else 0),                              # on-body detection beats far-snapped hijacker
            -(float(confidence[i]) - 0.03 * meta[i][10]),            # confidence penalized by snap_shift
            i,
        ),
    )

    alive = set(order)
    suppressed = 0
    for pos, i in enumerate(order):
        if i not in alive:
            continue
        ax0, ay0, ax1, ay1, aa, cxi, cyi, eq_px_i, z_i, r_z, _, _ = meta[i]
        for j in order[pos + 1 :]:
            if j not in alive:
                continue
            bx0, by0, bx1, by1, ba, cxj, cyj, eq_px_j, z_j, _, _, _ = meta[j]
            if abs(z_j - z_i) > r_z:
                continue
            ix0, iy0 = max(ax0, bx0), max(ay0, by0)
            ix1, iy1 = min(ax1, bx1), min(ay1, by1)
            inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
            if inter <= 0.0:
                continue
            iou = inter / max(aa + ba - inter, 1e-6)
            iomin = inter / max(min(aa, ba), 1e-6)
            d_cnt = math.hypot(cxi - cxj, cyi - cyj)
            eq_px_min = min(eq_px_i, eq_px_j)
            eq_px_max = max(eq_px_i, eq_px_j)

            m1 = iou >= 0.45
            m2 = (iomin >= 0.70) and (iou >= 0.25) and (d_cnt <= max(4.0, 0.30 * eq_px_max))
            m3 = (d_cnt <= max(2.5, 0.22 * eq_px_min)) and (iomin >= 0.50) and (iou >= 0.25)
            if not (m1 or m2 or m3):
                continue

            old_r = results[j]
            results[j] = FocusResult(
                coarse=old_r.coarse,
                depth=old_r.depth,
                status="suppressed_coplanar_duplicate",
                score=old_r.score,
                prominence=old_r.prominence,
                alternative=old_r.alternative,
            )
            contours[j] = None
            if review_bodies is not None:
                review_bodies.pop(j + 1, None)
            if diagnostics is not None and j < len(diagnostics):
                diagnostics[j]["status"] = "suppressed_coplanar_duplicate"
                diagnostics[j]["duplicate_parent_idx"] = int(i)
            alive.remove(j)
            suppressed += 1
    return suppressed


def suppress_large_particle_shadows(
    centers: np.ndarray,
    confidence: np.ndarray,
    results: List[FocusResult],
    contours: List[Optional[dict]],
    pitch_um: float,
    *,
    review_bodies: Optional[dict] = None,
    diagnostics: Optional[list] = None,
    min_anchor_px: float = 20.0,
    min_anchor_um: float = 100.0,
) -> int:
    """ALGO-007 Problem C Layer 3: suppress `flat_keep_coarse` defocus ghosts inside large particles' cones.

    NEVER suppresses any candidate whose own physical focus peak was accepted (`status != "flat_keep_coarse"`).
    """
    n = len(results)
    if n <= 1:
        return 0
    pitch = max(float(pitch_um), 1e-6)
    pitch_mm = pitch * 1e-3
    anchors = []
    for a in range(n):
        c_a = contours[a]
        if c_a is None or results[a].status == "flat_keep_coarse":
            continue
        eq_um = float(c_a.get("apparent_equivalent_diameter_um", 0.0) or 0.0)
        eq_px = eq_um / pitch
        if not ((eq_px >= float(min_anchor_px) and eq_um >= float(min_anchor_um)) or eq_px >= 24.0):
            continue
        long_um = float(c_a.get("longest_diameter_um", eq_um) or eq_um)
        cx_a = float(c_a.get("centroid_x_px", centers[a, 0]))
        cy_a = float(c_a.get("centroid_row_px_from_top", centers[a, 1]))
        z_a = float(results[a].depth)
        r_a = 0.5 * (long_um / pitch)
        dof_a = _dof_mm(eq_um)
        max_dz = min(45.0, max(12.0, 2.0 * dof_a))
        anchors.append((a, cx_a, cy_a, z_a, r_a, max_dz, float(confidence[a])))
    if not anchors:
        return 0

    suppressed = 0
    for b in range(n):
        if results[b].status != "flat_keep_coarse":
            continue
        xb, yb = float(centers[b, 0]), float(centers[b, 1])
        zb = float(results[b].depth)
        conf_b = float(confidence[b])
        for a, cx_a, cy_a, z_a, r_a, max_dz, conf_a in anchors:
            if b == a or conf_b >= 0.72 * conf_a:
                continue
            dz = abs(zb - z_a)
            if dz <= 0.5 or dz > max_dz:
                continue
            r_cone = min(1.25 * r_a + 6.0, 1.05 * r_a + 0.35 * math.sqrt(0.000532 * dz) / pitch_mm)
            if math.hypot(xb - cx_a, yb - cy_a) <= r_cone:
                old_r = results[b]
                results[b] = FocusResult(
                    coarse=old_r.coarse,
                    depth=old_r.depth,
                    status="suppressed_large_particle_shadow",
                    score=old_r.score,
                    prominence=old_r.prominence,
                    alternative=old_r.alternative,
                )
                contours[b] = None
                if review_bodies is not None:
                    review_bodies.pop(b + 1, None)
                if diagnostics is not None and b < len(diagnostics):
                    diagnostics[b]["status"] = "suppressed_large_particle_shadow"
                    diagnostics[b]["shadow_parent_idx"] = int(a)
                suppressed += 1
                break
    return suppressed


@torch.inference_mode()
def search_and_measure_complex_focus_v2(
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
    cfg: Optional[FocusV2Config] = None,
    review_ctx: Optional[dict] = None,
    attention_map: Optional[np.ndarray] = None,
    all_neighbors: Optional[np.ndarray] = None,
    batch_size: int = 4,
    use_morph_segmenter: bool = True,
    review_trigger_um: float = 100.0,
    return_review_bodies: bool = False,
    return_diagnostics: bool = False,
):
    """Single-pass full-frame complex wavefield autofocusing (`ALGO-004 v2b`) + sizing."""
    cfg = cfg or FocusV2Config.v5_full_v2()
    centers = np.asarray(centers, dtype=np.float64)
    depths = np.asarray(depth_priors, dtype=np.float64)
    n = len(centers)
    start_mm = float(options.get("start_mm", 0.0))
    stop_mm = float(options.get("stop_mm", 100.0))
    pred_d = decode_scale_priors_v2(
        centers, depths, review_ctx,
        pitch_um=float(pitch),
        use_floor=cfg.use_floor_scale_lookup,
        apply_phys_cap=cfg.apply_phys_scale_cap,
    )
    boxes = np.column_stack((
        centers[:, 0] - pred_d / 2.0, centers[:, 1] - pred_d / 2.0,
        centers[:, 0] + pred_d / 2.0, centers[:, 1] + pred_d / 2.0,
    )).astype(np.float32) if n else np.empty((0, 4), dtype=np.float32)

    summary = dict(
        mode="particles",
        method=f"complex_v2_{cfg.name}",
        clean_wavefield=True,
        eligible_candidates=n,
        coarse_layers=0,
        wing_layers=0,
        fine_layers=0,
        sizing_layers=0,
        tog_accepted=0,
        consensus_tog=0,
        dubois_accepted=0,
        dubois_override=0,
        coarse_fallback=0,
        wing_expanded=0,
        wing_rescued=0,
        at_cb_dubois=0,
        at_cb_tog=0,
        phys_consistent_count=0,
        neighbors_excluded_total=0,
        coplanar_dedup_suppressed=0,
        shadow_suppressed=0,
        ws_blocked_d1_outside=0,
        ws_blocked_d3_bisector=0,
        ws_blocked_d4_no_valley=0,
        ws_accepted_neigh=0,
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

    base_ctx = _select_band_ctx(float(np.median(depths)), review_ctx) if isinstance(review_ctx, dict) else None
    bg_pod = review_ctx.get("bg_dn") if isinstance(review_ctx, dict) else None
    if bg_pod is None and isinstance(base_ctx, dict):
        bg_pod = base_ctx.get("bg_dn")
    alpha_s2 = review_ctx.get("alpha_pod_s2") if isinstance(review_ctx, dict) else None
    if alpha_s2 is None and isinstance(base_ctx, dict):
        alpha_s2 = base_ctx.get("alpha_pod_s2")
    mad_s2 = review_ctx.get("mad_s2") if isinstance(review_ctx, dict) else None
    if mad_s2 is None and isinstance(base_ctx, dict):
        mad_s2 = base_ctx.get("mad_s2")

    i_clean, bg_eff = build_clean_transmittance_v2(
        gray,
        bg_pod=bg_pod,
        alpha_pod_s2=alpha_s2,
        mad_s2=mad_s2,
        floor_dn=cfg.floor_dn,
        adaptive_dark=cfg.adaptive_dark_floor,
        b_ref=cfg.b_ref_dn,
        c_dark=cfg.c_dark_dn,
        c_mad=cfg.c_mad_dn,
        return_bg_eff=True,
    )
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
        if cfg.adaptive_window_wing:
            half_w = float(np.clip(
                max(cfg.base_hw_min, min(2.2, 1.5 * dof_mm)) + 0.02 * max(z_c - 40.0, 0.0),
                cfg.base_hw_min, cfg.base_hw_max,
            ))
        else:
            half_w = float(np.clip(max(1.0, 1.5 * dof_mm), 1.0, 2.2))

        coax_lo = max(start_mm, float(all_win[i, 0]))
        coax_hi = min(stop_mm, float(all_win[i, 1]))
        lo = max(coax_lo, z_c - half_w)
        hi = min(coax_hi, z_c + half_w)
        if cfg.near_cam_lo_guard and z_c >= 2.0:
            lo = max(lo, 1.0)
            coax_lo = max(coax_lo, 1.0)
        if hi - lo < 0.6:
            lo, hi = max(1.0 if (cfg.near_cam_lo_guard and z_c >= 2.0) else start_mm, z_c - 0.5), min(stop_mm, z_c + 0.5)
        rad = max(24, min(96, int(math.ceil(2.4 * max(dp, 6.0)))))
        side = 2 * rad
        attn_c = _get_particle_attn_crop(
            z_c=z_c, cx=cx, cy=cy, rad=rad, attn_src=attn_src,
            review_ctx=review_ctx, use_3d_local_attn=cfg.use_3d_local_attn,
        )
        wpack = _build_local_weights_v2(
            side, dp, attn_c, asm.device,
            cx=x, cy=y, z_c=z_c,
            neighbors=all_neighbors, use_neighbor_exclusion=cfg.use_neighbor_exclusion,
        )
        summary["neighbors_excluded_total"] += int(wpack[8])
        im_floor = _get_dark_im_floor(bg_eff, cx, cy, cfg)
        meta.append([i, cx, cy, z_c, dp, dof_mm, half_w, lo, hi, coax_lo, coax_hi, rad, wpack, im_floor, False])

        z0 = round(math.ceil(lo / coarse_step) * coarse_step, 4)
        zs = np.arange(z0, hi + 1e-8, coarse_step)
        if len(zs) < 5:
            zs = np.linspace(lo, hi, 7)
        for z in zs:
            coarse_req[round(float(z), 4)].append(i)

    # Pass 1: Shared coarse layers
    c_all: Dict[int, Dict[float, Tuple[float, float, float, float, float]]] = defaultdict(dict)
    summary["coarse_layers"] = len(coarse_req)
    for z, f_hw in asm.propagate_depths(list(coarse_req.keys()), direction=direction, batch_size=batch_size, check_stop=check_stop):
        zq = round(z, 4)
        for i in coarse_req[zq]:
            _, cx, cy, z_c, _dp, _dof, half_w, _lo, _hi, _clo, _chi, rad, wpack, im_floor, _we = meta[i]
            c_all[i][zq] = _score_both_complex_v2(
                _extract_roi_pad_complex(f_hw, cx, cy, rad), wpack, z, z_c, half_w,
                im_floor=im_floor, phys_consensus=cfg.phys_consensus,
            )

    # Pass 1b (optional): z=0-safe & contrast-rising guarded one-shot wing expansion
    if cfg.adaptive_window_wing:
        wing_req: Dict[float, List[int]] = defaultdict(list)
        for item in meta:
            i, _, _, z_c, dp, _, _hw, lo, hi, coax_lo, coax_hi, _, _, _, _ = item
            pts = sorted(c_all[i].items())
            if len(pts) < 3:
                continue
            dub_arr = np.array([v[1] for _, v in pts], dtype=np.float64)
            con_arr = np.array([v[4] for _, v in pts], dtype=np.float64)
            bi_c = int(np.argmax(dub_arr))
            new_zs = []
            con_max = max(float(con_arr.max()), 1e-6)
            if (
                bi_c == 0
                and lo > max(coax_lo, cfg.wing_lower_guard_mm) + 0.1
                and (z_c - lo) < (cfg.wing_max_mm - 0.3)
                and con_arr[0] >= 0.90 * con_max
                and (z_c >= 35.0 or dp < 25.0)
            ):
                new_lo = max(coax_lo, cfg.wing_lower_guard_mm, z_c - cfg.wing_max_mm, lo - cfg.wing_step_mm)
                if new_lo < lo - 0.1:
                    z_start = round(math.ceil(new_lo / coarse_step) * coarse_step, 4)
                    new_zs = [round(float(z), 4) for z in np.arange(z_start, lo - 1e-6, coarse_step)]
                    item[7] = float(new_lo)
            elif (
                bi_c == len(pts) - 1
                and hi < coax_hi - 0.1
                and (hi - z_c) < (cfg.wing_max_mm - 0.3)
                and con_arr[-1] >= 0.90 * con_max
            ):
                new_hi = min(coax_hi, z_c + cfg.wing_max_mm, hi + cfg.wing_step_mm)
                if new_hi > hi + 0.1:
                    z_start = round(math.floor((hi + coarse_step) / coarse_step) * coarse_step, 4)
                    new_zs = [round(float(z), 4) for z in np.arange(z_start, new_hi + 1e-6, coarse_step)]
                    item[8] = float(new_hi)
            if new_zs:
                added = False
                for zq in new_zs:
                    if zq not in c_all[i]:
                        wing_req[zq].append(i)
                        added = True
                if added:
                    item[14] = True
                    summary["wing_expanded"] += 1

        if wing_req:
            summary["wing_layers"] = len(wing_req)
            for z, f_hw in asm.propagate_depths(list(wing_req.keys()), direction=direction, batch_size=batch_size, check_stop=check_stop):
                zq = round(z, 4)
                for i in wing_req[zq]:
                    _, cx, cy, z_c, _dp, _dof, half_w, _lo, _hi, _clo, _chi, rad, wpack, im_floor, _we = meta[i]
                    c_all[i][zq] = _score_both_complex_v2(
                        _extract_roi_pad_complex(f_hw, cx, cy, rad), wpack, z, z_c, half_w,
                        im_floor=im_floor, phys_consensus=cfg.phys_consensus,
                    )

    # Pass 2: Shared fine layers around BOTH ToG and Dubois coarse peaks
    fine_req: Dict[float, List[int]] = defaultdict(list)
    for item in meta:
        i, _, _, _z_c, _, _dof, _, lo, hi, _, _, _, _, _, _ = item
        pts = sorted(c_all[i].items())
        if len(pts) < 3:
            continue
        zpk_t = pts[int(np.argmax([v[0] for _, v in pts]))][0]
        zpk_d = pts[int(np.argmax([v[1] for _, v in pts]))][0]
        sched = set()
        for zpk in (zpk_t, zpk_d):
            fl = max(lo, zpk - 0.30)
            fh = min(hi, zpk + 0.30)
            zf0 = round(math.ceil(fl / fine_step) * fine_step, 4)
            zsf = np.arange(zf0, fh + 1e-8, fine_step)
            if len(zsf) < 3:
                zsf = np.linspace(fl, fh, 5)
            for z in zsf:
                sched.add(round(float(z), 4))
        for zq in sched:
            fine_req[zq].append(i)

    f_all: Dict[int, Dict[float, Tuple[float, float, float, float, float]]] = defaultdict(dict)
    summary["fine_layers"] = len(fine_req)
    for z, f_hw in asm.propagate_depths(list(fine_req.keys()), direction=direction, batch_size=batch_size, check_stop=check_stop):
        zq = round(z, 4)
        for i in fine_req[zq]:
            _, cx, cy, z_c, _dp, _dof, half_w, _lo, _hi, _clo, _chi, rad, wpack, im_floor, _we = meta[i]
            f_all[i][zq] = _score_both_complex_v2(
                _extract_roi_pad_complex(f_hw, cx, cy, rad), wpack, z, z_c, half_w,
                im_floor=im_floor, phys_consensus=cfg.phys_consensus,
            )

    # Decision stage
    results: List[FocusResult] = []
    size_req: Dict[float, List[int]] = defaultdict(list)
    diagnostics = []
    for item in meta:
        i, _, _, z_c, dp, dof_mm, _hw, lo, hi, _, _, _, wpack, im_floor, was_wing = item
        dec = _decide_particle_v2(
            z_c=z_c, dp=dp, dof_mm=dof_mm, lo=lo, hi=hi, fine_step=fine_step,
            c_all_dict=c_all[i], f_all_dict=f_all[i], cfg=cfg,
        )
        st = dec["status"]
        if st == "accepted_complex_tog":
            summary["tog_accepted"] += 1
        elif st == "accepted_consensus_tog":
            summary["consensus_tog"] += 1
        elif st == "accepted_complex_dubois":
            summary["dubois_accepted"] += 1
        elif st == "accepted_dubois_override":
            summary["dubois_override"] += 1
        else:
            summary["coarse_fallback"] += 1
        if dec["at_cb_d"]:
            summary["at_cb_dubois"] += 1
        if dec["at_cb_t"]:
            summary["at_cb_tog"] += 1
        if dec["phys_ok"]:
            summary["phys_consistent_count"] += 1
        if was_wing and st != "flat_keep_coarse":
            summary["wing_rescued"] += 1

        results.append(FocusResult(
            coarse=z_c, depth=float(dec["z_use"]), status=st,
            score=float(confidence[i]), prominence=float(dec["prom"]), alternative=dec["alt"],
        ))
        size_req[round(round(float(dec["z_use"]) / 0.02) * 0.02, 4)].append(i)
        if return_diagnostics:
            diagnostics.append(dict(
                i=i, ok_t=dec["ok_t"], z_t=dec["z_t"], prom_t=dec["prom_t"],
                ok_d=dec["ok_d"], z_d=dec["z_d"], prom_d=dec["prom_d"],
                z_use=float(dec["z_use"]), status=st, pred_d_px=dp,
                at_cb_d=dec["at_cb_d"], at_cb_t=dec["at_cb_t"],
                at_fb_d=dec["at_fb_d"], at_fb_t=dec["at_fb_t"],
                phys_ok=dec["phys_ok"], im_at_use=dec["im_at_use"], con_at_use=dec["con_at_use"],
                im_min=dec["im_min"], con_max=dec["con_max"],
                im_floor=im_floor, wing_expanded=was_wing, n_excluded=int(wpack[8]),
            ))

    # Pass 3: Shared 0.02 mm full-frame clean complex sizing planes
    contours = [None] * n
    review_bodies = {}
    summary["sizing_layers"] = len(size_req)
    z_all_arr = np.array([float(r.depth) for r in results], dtype=np.float64)
    if use_morph_segmenter:
        from morph_contour_sizing_v2 import segment_particle_complex_morph
        ws_stats_acc: Dict[str, int] = {}

        for z, f_hw in asm.propagate_depths(list(size_req.keys()), direction=direction, batch_size=batch_size, check_stop=check_stop):
            re_host = f_hw.real.detach().cpu().numpy()
            im_host = f_hw.imag.detach().cpu().numpy()
            int_host = (re_host * re_host + im_host * im_host).astype(np.float32)
            for i in size_req[round(z, 4)]:
                zi = z_all_arr[i]
                is_acc_i = results[i].status != "flat_keep_coarse"
                if cfg.enable_ws_guard:
                    coplanar = [
                        (float(centers[j, 0]), float(centers[j, 1]), float(pred_d[j]))
                        for j in range(n)
                        if j != i
                        and abs(z_all_arr[j] - zi) <= 3.0
                        and (not is_acc_i or results[j].status != "flat_keep_coarse")
                    ]
                else:
                    coplanar = [
                        (float(centers[j, 0]), float(centers[j, 1]))
                        for j in range(n) if j != i and abs(z_all_arr[j] - zi) <= 3.0
                    ]
                c_dict, rev_body = segment_particle_complex_morph(
                    int_host, re_host, im_host, attn_src,
                    float(centers[i, 0]), float(centers[i, 1]), float(pred_d[i]), float(pitch),
                    coplanar,
                    include_bbox=True,
                    focus_accepted=is_acc_i,
                    return_review_body=True,
                    review_trigger_um=float(review_trigger_um),
                    enable_ws_guard=cfg.enable_ws_guard,
                    debug_ws_stats=ws_stats_acc,
                )
                contours[i] = c_dict
                if rev_body is not None:
                    review_bodies[i + 1] = rev_body
        summary["ws_blocked_d1_outside"] = int(ws_stats_acc.get("blocked_d1_outside", 0))
        summary["ws_blocked_d3_bisector"] = int(ws_stats_acc.get("blocked_d3_bisector", 0))
        summary["ws_blocked_d4_no_valley"] = int(ws_stats_acc.get("blocked_d4_no_valley", 0))
        summary["ws_accepted_neigh"] = int(ws_stats_acc.get("accepted_ws_neigh", 0))
    else:
        for z, f_hw in asm.propagate_depths(list(size_req.keys()), direction=direction, batch_size=batch_size, check_stop=check_stop):
            int_host = f_hw.abs().square().detach().cpu().numpy()
            for i in size_req[round(z, 4)]:
                contours[i] = _size_on_plane(int_host, float(centers[i, 0]), float(centers[i, 1]), float(pred_d[i]), float(pitch))

    del asm
    if cfg.enable_coplanar_dedup:
        summary["coplanar_dedup_suppressed"] = dedup_coplanar_contours(
            centers, confidence, results, contours, float(pitch),
            review_bodies=review_bodies if return_review_bodies else None,
            diagnostics=diagnostics if return_diagnostics else None,
        )
    if cfg.enable_shadow_suppress:
        summary["shadow_suppressed"] = suppress_large_particle_shadows(
            centers, confidence, results, contours, float(pitch),
            review_bodies=review_bodies if return_review_bodies else None,
            diagnostics=diagnostics if return_diagnostics else None,
        )
    out = [boxes, results, summary, contours]
    if return_review_bodies:
        out.append(review_bodies)
    if return_diagnostics:
        out.append(diagnostics)
    return tuple(out)
