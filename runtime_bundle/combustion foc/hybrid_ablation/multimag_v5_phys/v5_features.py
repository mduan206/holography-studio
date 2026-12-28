"""HoloResNet v5 Features: Movable-Band Band-Limited Complex ASM (`Re/Im`) + Anisotropic Filament Ridge.

Key upgrades over `v4_features.py` (ZERO extra complex FFTs; exact real `irfft2` Hermitian split):
  1. Movable arbitrary depth working band `[z_min_mm, z_max_mm]` (e.g., 5 cm dense `[15, 65]` / `[50, 100]`
     with `pps=10`, `200` planes, `dz=0.25 mm`, `slab=2.5 mm`, OR full `[0, 100]` with `pps=8/4`).
  2. Exact angular-spectrum band-limiting anti-aliasing mask (`sampling_rate * |z_m| <= 1.0`),
     fixing high-mag `8x` wrap-around aliasing at large propagation distances.
  3. 4 new D4-equivariant complex + anisotropic filament channels `cpx_s2` `(4, 20, H/2, W/2)` fp16:
       - ch0: phase-quiescent absorption `max_pool2d(a_cpx_max, 2)`
       - ch1: imaginary quiescence ratio `avg_pool2d(|Im(U)| / (|Re(U)| + 0.15), 2)` at peak plane
       - ch2: full-res 2D Hessian anisotropic dark-ridge response (`lam1 - 0.35 * |lam2|`) -> `max_pool2d`
       - ch3: full-res 4-orientation strip contrast (`max(h5, v5, d1, d2) - avg7`) -> `max_pool2d`
"""
from __future__ import annotations

from collections import OrderedDict
import math
from pathlib import Path
import sys
from typing import Optional, Tuple

import numpy as np
import torch
from torch.nn import functional as F

V5_DIR = Path(__file__).resolve().parent
ABL_DIR = V5_DIR.parent
DEPTH_DIR = ABL_DIR.parents[1] / "depth reconstruction"
for _p in (str(ABL_DIR), str(DEPTH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from multimag_v3_features import (  # noqa: E402
    RIM,
    _edge_kernels,
    _huge_safe_fine_px,
    _huge_safe_lowpass,
    _inpaint_dark_soft_v3,
    phase_per_mm,
)
from overlap3d_v2.features import NUM_SLABS_V2  # noqa: E402

_CPX_CACHE: "OrderedDict[tuple, Tuple[torch.Tensor, torch.Tensor]]" = OrderedDict()
_CPX_CACHE_MAX = 4
_RIDGE_BANK_CACHE: dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _poly_unshuffle_2slabs(x_2hw: torch.Tensor) -> torch.Tensor:
    return F.pixel_unshuffle(x_2hw.unsqueeze(1), 2).permute(1, 0, 2, 3).contiguous()


def _poly_unshuffle_1slab(x_1hw: torch.Tensor) -> torch.Tensor:
    return F.pixel_unshuffle(x_1hw.unsqueeze(1), 2).permute(1, 0, 2, 3).contiguous()


def default_pps_for_band(pitch_um: float, z_min_mm: float, z_max_mm: float) -> int:
    span = float(z_max_mm) - float(z_min_mm)
    if span <= 55.0 and float(pitch_um) <= 6.5:
        return 10  # 200 planes across 50 mm -> dz = 0.25 mm, slab = 2.5 mm
    if float(pitch_um) <= 4.5:
        return 8   # 160 planes across 100 mm (v4 parity)
    return 4       # 80 planes across 100 mm (CF2 v4 parity)


def _get_ridge_and_strip_kernels(device_str: str):
    if device_str in _RIDGE_BANK_CACHE:
        return _RIDGE_BANK_CACHE[device_str]
    dev = torch.device(device_str)
    # 2nd-order finite-difference / Sobel-smoothed Hessian kernels (3x3, exact D4 symmetric pair)
    k_xx = torch.tensor([[1.0, -2.0, 1.0], [2.0, -4.0, 2.0], [1.0, -2.0, 1.0]], dtype=torch.float32, device=dev) / 4.0
    k_yy = k_xx.T.contiguous()
    k_xy = torch.tensor([[1.0, 0.0, -1.0], [0.0, 0.0, 0.0], [-1.0, 0.0, 1.0]], dtype=torch.float32, device=dev) / 4.0
    hess_k = torch.stack((k_xx, k_yy, k_xy), dim=0).view(3, 1, 3, 3)

    # 4-orientation 5-tap strip mean filters (strictly D4-closed bank)
    s_h = torch.zeros((5, 5), dtype=torch.float32, device=dev)
    s_h[2, :] = 0.2
    s_v = s_h.T.contiguous()
    s_d1 = torch.eye(5, dtype=torch.float32, device=dev) * 0.2
    s_d2 = torch.flip(s_d1, dims=(-1,)).contiguous()
    strip_k = torch.stack((s_h, s_v, s_d1, s_d2), dim=0).view(4, 1, 5, 5)

    _RIDGE_BANK_CACHE[device_str] = (hess_k, strip_k)
    return _RIDGE_BANK_CACHE[device_str]


def _hessian_ridge_and_strip(a_hw: torch.Tensor, hess_k: torch.Tensor, strip_k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute D4-equivariant Hessian dark-ridge & 4-orientation strip contrast on `(S, H, W)`."""
    x = a_hw.unsqueeze(1)
    h3 = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), hess_k)
    dxx, dyy, dxy = h3[:, 0], h3[:, 1], h3[:, 2]
    # Dark peak -> negative Hessian eigenvalues -> flip sign
    tr = -(dxx + dyy)
    disc = torch.sqrt((dxx - dyy).square() + 4.0 * dxy.square() + 1e-8)
    lam1 = 0.5 * (tr + disc)
    lam2 = 0.5 * (tr - disc)
    ridge = torch.clamp(lam1 - 0.35 * lam2.abs(), min=0.0)

    strips = F.conv2d(F.pad(x, (2, 2, 2, 2), mode="replicate"), strip_k)
    s_max = strips.max(dim=1).values
    bg7 = F.avg_pool2d(F.pad(x, (3, 3, 3, 3), mode="replicate"), 7, 1, 0)[:, 0]
    strip_c = torch.clamp(s_max - bg7, min=0.0)
    return ridge, strip_c


def transfer_complex_band_v5(
    height: int,
    width: int,
    pitch_um: float,
    z_min_mm: float,
    z_max_mm: float,
    pps: int,
    device: torch.device,
    *,
    wavelength_nm: float = 532.0,
    use_band_limit: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Return cached `(H_cos, H_sin, pps)` for `[z_min_mm, z_max_mm]` using real-input Hermitian split."""
    dev_str = f"{device.type}:{device.index if device.index is not None else 0}"
    key = (height, width, round(float(pitch_um), 4), round(float(z_min_mm), 2), round(float(z_max_mm), 2),
           int(pps), int(bool(use_band_limit)), dev_str)
    if key in _CPX_CACHE:
        _CPX_CACHE.move_to_end(key)
        h_cos, h_sin = _CPX_CACHE[key]
        return h_cos, h_sin, int(pps)

    n_planes = NUM_SLABS_V2 * int(pps)
    dz = (float(z_max_mm) - float(z_min_mm)) / float(n_planes)
    z = (float(z_min_mm) + (torch.arange(n_planes, device=device, dtype=torch.float32) + 0.5) * dz)

    # Exact phase_per_mm (matches v3/v4 numerically when use_band_limit=False)
    phase_1 = phase_per_mm(height, width, "CF4", device, pitch_um=float(pitch_um))
    phi = z[:, None, None] * phase_1[None]

    if use_band_limit:
        pitch_m = float(pitch_um) * 1e-6
        wl_m = float(wavelength_nm) * 1e-9
        fy = torch.fft.fftfreq(height, d=pitch_m, device=device, dtype=torch.float64)
        fx = torch.fft.rfftfreq(width, d=pitch_m, device=device, dtype=torch.float64)
        inv_wl = 1.0 / wl_m
        radial = inv_wl ** 2 - fy[:, None] ** 2 - fx[None, :] ** 2
        prop = radial >= 0.0
        root = torch.sqrt(torch.clamp(radial, min=1.0))
        sr = (2.0 * torch.maximum(
            torch.abs(fx)[None, :] / (width * pitch_m),
            torch.abs(fy)[:, None] / (height * pitch_m),
        ) / root).to(torch.float32)
        z_m = z[:, None, None] * 1e-3
        mask = (prop[None] & (sr[None] * torch.abs(z_m) <= 1.0)).to(torch.float32)
        h_cos = torch.cos(phi) * mask
        h_sin = torch.sin(phi) * mask
    else:
        h_cos = torch.cos(phi)
        h_sin = torch.sin(phi)

    while len(_CPX_CACHE) >= _CPX_CACHE_MAX:
        _CPX_CACHE.popitem(last=False)
    _CPX_CACHE[key] = (h_cos, h_sin)
    return h_cos, h_sin, int(pps)


_BASE_GRID_CACHE: "OrderedDict[tuple, Tuple[torch.Tensor, torch.Tensor]]" = OrderedDict()


def _get_phase_and_sr(height: int, width: int, pitch_um: float, device: torch.device, wavelength_nm: float = 532.0):
    """Cache tiny (H, W/2+1) base phase_per_mm & sampling-rate mask (~5 MB total vs 1+ GB per band!)."""
    dev_str = f"{device.type}:{device.index if device.index is not None else 0}"
    key = (height, width, round(float(pitch_um), 4), dev_str)
    if key in _BASE_GRID_CACHE:
        _BASE_GRID_CACHE.move_to_end(key)
        return _BASE_GRID_CACHE[key]
    phase_1 = phase_per_mm(height, width, "CF4", device, pitch_um=float(pitch_um))
    pitch_m = float(pitch_um) * 1e-6
    wl_m = float(wavelength_nm) * 1e-9
    fy = torch.fft.fftfreq(height, d=pitch_m, device=device, dtype=torch.float64)
    fx = torch.fft.rfftfreq(width, d=pitch_m, device=device, dtype=torch.float64)
    inv_wl = 1.0 / wl_m
    radial = inv_wl ** 2 - fy[:, None] ** 2 - fx[None, :] ** 2
    prop = radial >= 0.0
    root = torch.sqrt(torch.clamp(radial, min=1.0))
    sr = (2.0 * torch.maximum(
        torch.abs(fx)[None, :] / (width * pitch_m),
        torch.abs(fy)[:, None] / (height * pitch_m),
    ) / root).to(torch.float32)
    sr_eff = torch.where(prop, sr, torch.full_like(sr, 1e9))
    while len(_BASE_GRID_CACHE) >= 8:
        _BASE_GRID_CACHE.popitem(last=False)
    _BASE_GRID_CACHE[key] = (phase_1, sr_eff)
    return phase_1, sr_eff


def _chunk_transfer_cos_sin(z_chunk: torch.Tensor, phase_1: torch.Tensor, sr_eff: torch.Tensor, use_band_limit: bool):
    phi = z_chunk[:, None, None] * phase_1[None]
    hc = torch.cos(phi)
    hs = torch.sin(phi)
    if use_band_limit:
        mask = (sr_eff[None] * (torch.abs(z_chunk[:, None, None]) * 1e-3) <= 1.0).to(torch.float32)
        hc = hc * mask
        hs = hs * mask
    return hc, hs


@torch.no_grad()
def spatial_features_v5_gpu(
    image: np.ndarray,
    pitch_um: float,
    device: torch.device,
    group: str = "CF4",
    *,
    z_min_mm: float = 0.0,
    z_max_mm: float = 100.0,
    pps_override: Optional[int] = None,
    use_band_limit: bool = False,
    return_cpx_abs_for_loss: bool = False,
):
    """Return `(raw_base, raw_vol_s2, raw_poly_s2, raw_cpx_s2)` with exact Hermitian `Re/Im` ASM."""
    h, w = image.shape
    img_t = torch.as_tensor(image, dtype=torch.float32, device=device)
    healed_t = _inpaint_dark_soft_v3(img_t, dark_thr=12.0)

    lowpass = _huge_safe_lowpass(healed_t, pitch_um)
    fine = _huge_safe_fine_px(healed_t, pitch_um)

    vst_denom = 2.2 * torch.sqrt(torch.clamp(lowpass - 12.0, min=12.0))
    ch0 = (img_t - 128.0) / 64.0
    ch1_dark = ((lowpass - healed_t) / vst_denom).clamp(-1.5, 2.0)
    ch2_fine = ((fine - img_t) / vst_denom).clamp(-1.5, 2.0)
    ch3_bright = ((img_t - lowpass) / vst_denom).clamp(-1.0, 2.0)
    ch4_scale = torch.full_like(img_t, math.log2(float(pitch_um) / 5.0))
    raw_base = torch.stack((ch0, ch1_dark, ch2_fine, ch3_bright, ch4_scale), dim=0).to(torch.float16)

    padded = F.pad(ch1_dark, (RIM, RIM, RIM, RIM))
    spectrum = torch.fft.rfft2(padded)
    pps = int(pps_override) if pps_override is not None else default_pps_for_band(pitch_um, z_min_mm, z_max_mm)
    phase_1, sr_eff = _get_phase_and_sr(*padded.shape, pitch_um, device)
    n_planes = NUM_SLABS_V2 * pps
    dz = (float(z_max_mm) - float(z_min_mm)) / float(n_planes)
    z_all = float(z_min_mm) + (torch.arange(n_planes, device=device, dtype=torch.float32) + 0.5) * dz
    gauss_k, sobel_xy = _edge_kernels(str(device))
    hess_k, strip_k = _get_ridge_and_strip_kernels(str(device))

    slab_peaks_s2, slab_idx_s2, slab_grads_s2 = [], [], []
    poly_dark_list, poly_lap_list = [], []
    cpx_abs_list, cpx_imr_list, cpx_ridge_list, cpx_strip_list = [], [], [], []

    for s_i in range(NUM_SLABS_V2):
        p0, p1 = s_i * pps, (s_i + 1) * pps
        hc, hs = _chunk_transfer_cos_sin(z_all[p0:p1], phase_1, sr_eff, use_band_limit)
        re_p = torch.fft.irfft2(spectrum * hc, s=padded.shape)[:, RIM:-RIM, RIM:-RIM]
        im_p = torch.fft.irfft2(spectrum * hs, s=padded.shape)[:, RIM:-RIM, RIM:-RIM]
        del hc, hs

        w_max, w_idx = re_p.max(dim=0, keepdim=True)  # (1, H, W)
        slab_peaks_s2.append(F.max_pool2d(w_max, 2))
        slab_idx_s2.append(F.avg_pool2d(w_idx.float() / float(max(1, pps - 1)) - 0.5, 2))

        poly_dark_list.append(_poly_unshuffle_1slab(w_max))
        w_avg3 = F.avg_pool2d(F.pad(w_max.unsqueeze(1), (1, 1, 1, 1), mode="replicate"), 3, 1, 0)[:, 0]
        poly_lap_list.append(_poly_unshuffle_1slab(w_max - w_avg3))

        p4 = re_p.unsqueeze(1)
        blur4 = F.conv2d(F.pad(p4, (1, 1, 1, 1), mode="replicate"), gauss_k)
        gxy = F.conv2d(F.pad(blur4, (1, 1, 1, 1), mode="replicate"), sobel_xy)
        tg = torch.sqrt(gxy[:, 0].square() + gxy[:, 1].square() + 1e-8)
        slab_grads_s2.append(F.max_pool2d(tg.max(dim=0, keepdim=True).values, 2))

        # Phase-quiescent complex absorption & anisotropic filament features
        a_cpx = torch.clamp(re_p, min=0.0) / (1.0 + 1.8 * im_p.abs())
        a_max, a_idx = a_cpx.max(dim=0, keepdim=True)
        im_pk = im_p.abs().gather(0, a_idx)
        re_pk = re_p.abs().gather(0, a_idx)
        im_ratio = im_pk / (re_pk + 0.15)
        ridge, strip_c = _hessian_ridge_and_strip(a_max, hess_k, strip_k)

        cpx_abs_list.append(F.max_pool2d(a_max, 2))
        cpx_imr_list.append(F.avg_pool2d(im_ratio, 2))
        cpx_ridge_list.append(F.max_pool2d(ridge, 2))
        cpx_strip_list.append(F.max_pool2d(strip_c, 2))

    raw_dark_20 = torch.cat(slab_peaks_s2, dim=0)
    raw_idx_20 = torch.cat(slab_idx_s2, dim=0)
    raw_grad_20 = torch.cat(slab_grads_s2, dim=0)
    raw_grad_prom_20 = raw_grad_20 - raw_grad_20.mean(dim=0, keepdim=True)
    raw_vol_s2 = torch.stack((raw_dark_20, raw_idx_20, raw_grad_20, raw_grad_prom_20), dim=0).to(torch.float16)

    poly_dark_20 = torch.cat(poly_dark_list, dim=1)
    poly_lap_20 = torch.cat(poly_lap_list, dim=1)
    poly_lap_prom_20 = poly_lap_20 - poly_lap_20.mean(dim=1, keepdim=True)
    raw_poly_s2 = torch.cat((poly_dark_20, poly_lap_prom_20), dim=0).to(torch.float16)

    cpx_abs_20 = torch.cat(cpx_abs_list, dim=0)
    cpx_imr_20 = torch.cat(cpx_imr_list, dim=0)
    cpx_ridge_20 = torch.cat(cpx_ridge_list, dim=0)
    cpx_strip_20 = torch.cat(cpx_strip_list, dim=0)
    raw_cpx_s2 = torch.stack((cpx_abs_20, cpx_imr_20, cpx_ridge_20, cpx_strip_20), dim=0).to(torch.float16)

    if return_cpx_abs_for_loss:
        return raw_base, raw_vol_s2, raw_poly_s2, raw_cpx_s2, cpx_abs_20.detach().to(torch.float16)
    return raw_base, raw_vol_s2, raw_poly_s2, raw_cpx_s2


@torch.no_grad()
def propagation_residual_v5_gpu(
    image: np.ndarray,
    bg_t: Optional[torch.Tensor],
    reliability_t: Optional[torch.Tensor],
    group: str,
    pitch_um: float,
    device: torch.device,
    *,
    z_min_mm: float = 0.0,
    z_max_mm: float = 100.0,
    pps_override: Optional[int] = None,
    use_band_limit: bool = False,
):
    """Return `(prop_vol_s2, prop_2d_s2, prop_poly_s2, prop_cpx_s2)` with strict zero-slot invariance."""
    h, w = image.shape
    h2, w2 = h // 2, w // 2
    if bg_t is None or reliability_t is None or not bool((reliability_t > 0).any()):
        return (
            torch.zeros((5, NUM_SLABS_V2, h2, w2), dtype=torch.float16, device=device),
            torch.zeros((5, h2, w2), dtype=torch.float16, device=device),
            torch.zeros((8, NUM_SLABS_V2, h2, w2), dtype=torch.float16, device=device),
            torch.zeros((4, NUM_SLABS_V2, h2, w2), dtype=torch.float16, device=device),
        )

    img_t = torch.as_tensor(image, dtype=torch.float32, device=device)
    bg_f = bg_t.to(device=device, dtype=torch.float32)
    rel_f = reliability_t.to(device=device, dtype=torch.float32)
    illum_w = ((bg_f - 12.0) / 14.0).clamp(0.15, 1.0) * (rel_f > 0).float()

    vst_denom = 2.2 * torch.sqrt(torch.clamp(bg_f - 12.0, min=9.0))
    pert = (((bg_f - img_t) / vst_denom) * illum_w).clamp(-1.25, 1.65)
    signal = (pert - _huge_safe_lowpass(pert, pitch_um)) * (rel_f > 0).float()

    padded = F.pad(signal, (RIM, RIM, RIM, RIM))
    spectrum = torch.fft.rfft2(padded)
    pps = int(pps_override) if pps_override is not None else default_pps_for_band(pitch_um, z_min_mm, z_max_mm)
    phase_1, sr_eff = _get_phase_and_sr(*padded.shape, pitch_um, device)
    n_planes_total = NUM_SLABS_V2 * pps
    dz = (float(z_max_mm) - float(z_min_mm)) / float(n_planes_total)
    z_all = float(z_min_mm) + (torch.arange(n_planes_total, device=device, dtype=torch.float32) + 0.5) * dz
    gauss_k, sobel_xy = _edge_kernels(str(device))
    hess_k, strip_k = _get_ridge_and_strip_kernels(str(device))

    dark_slabs, bright_slabs, grad_slabs, poly_dark_list, poly_lap_list = [], [], [], [], []
    cpx_abs_list, cpx_imr_list, cpx_ridge_list, cpx_strip_list = [], [], [], []
    global_max = torch.full((h, w), -1e4, dtype=torch.float32, device=device)
    global_arg = torch.zeros((h, w), dtype=torch.int64, device=device)
    plane_sum = torch.zeros((h, w), dtype=torch.float32, device=device)

    for s_i in range(NUM_SLABS_V2):
        p0, p1 = s_i * pps, (s_i + 1) * pps
        hc, hs = _chunk_transfer_cos_sin(z_all[p0:p1], phase_1, sr_eff, use_band_limit)
        re_p = torch.fft.irfft2(spectrum * hc, s=padded.shape)[:, RIM:-RIM, RIM:-RIM]
        im_p = torch.fft.irfft2(spectrum * hs, s=padded.shape)[:, RIM:-RIM, RIM:-RIM]
        del hc, hs

        pos_p = torch.clamp(re_p, min=0.0)
        neg_p = torch.clamp(-re_p, min=0.0)
        pos_slab_max = pos_p.max(dim=0, keepdim=True).values
        dark_slabs.append(F.max_pool2d(pos_slab_max, 2))
        poly_dark_list.append(_poly_unshuffle_1slab(pos_slab_max))
        pos_avg3 = F.avg_pool2d(F.pad(pos_slab_max.unsqueeze(1), (1, 1, 1, 1), mode="replicate"), 3, 1, 0)[:, 0]
        poly_lap_list.append(_poly_unshuffle_1slab(pos_slab_max - pos_avg3))
        bright_slabs.append(F.max_pool2d(neg_p.max(dim=0, keepdim=True).values, 2))

        p4 = re_p.unsqueeze(1)
        blur4 = F.conv2d(F.pad(p4, (1, 1, 1, 1), mode="replicate"), gauss_k)
        gxy = F.conv2d(F.pad(blur4, (1, 1, 1, 1), mode="replicate"), sobel_xy)
        tg = torch.sqrt(gxy[:, 0].square() + gxy[:, 1].square() + 1e-8)
        grad_slabs.append(F.max_pool2d(tg.max(dim=0, keepdim=True).values, 2))

        a_cpx = pos_p / (1.0 + 1.8 * im_p.abs())
        a_max, a_idx = a_cpx.max(dim=0, keepdim=True)
        im_pk = im_p.abs().gather(0, a_idx)
        re_pk = re_p.abs().gather(0, a_idx)
        im_ratio = im_pk / (re_pk + 0.15)
        ridge, strip_c = _hessian_ridge_and_strip(a_max, hess_k, strip_k)
        cpx_abs_list.append(F.max_pool2d(a_max, 2))
        cpx_imr_list.append(F.avg_pool2d(im_ratio, 2))
        cpx_ridge_list.append(F.max_pool2d(ridge, 2))
        cpx_strip_list.append(F.max_pool2d(strip_c, 2))

        plane_sum = plane_sum + pos_p.sum(dim=0)
        chunk_max, chunk_idx = pos_p.max(dim=0)
        better = chunk_max > global_max
        global_max = torch.where(better, chunk_max, global_max)
        global_arg = torch.where(better, p0 + chunk_idx, global_arg)

    dark_20 = torch.cat(dark_slabs, dim=0)
    bright_20 = torch.cat(bright_slabs, dim=0)
    grad_20 = torch.cat(grad_slabs, dim=0)

    plane_mean = plane_sum / float(max(n_planes_total, 1))
    axial_gain_full = torch.clamp(global_max - 0.55 * plane_mean, min=0.0)
    axial_gain_s2 = F.max_pool2d(axial_gain_full[None, None], 2)[0, 0]
    norm_depth_s2 = F.avg_pool2d(
        (global_arg.float() / float(max(1, n_planes_total - 1)) - 0.5)[None, None], 2
    )[0, 0]

    illum_rel = rel_f * ((bg_f > 24.0).float() * 0.85 + 0.15)
    rel_s2 = F.avg_pool2d(rel_f[None, None], 2)[0, 0]
    ring_rel_s2 = F.avg_pool2d(F.avg_pool2d(illum_rel[None, None], 2), 21, 1, 10)[0, 0]
    rel_aperture_s2 = torch.maximum(rel_s2, 0.85 * ring_rel_s2).clamp(0.0, 1.0)

    valid_vals = axial_gain_full[rel_f > 0]
    med = valid_vals.median() if valid_vals.numel() > 100 else axial_gain_full.new_zeros(())
    mad = (
        (valid_vals - med).abs().median().clamp_min(1e-4) * 1.4826
        if valid_vals.numel() > 100
        else axial_gain_full.new_tensor(0.02)
    )
    strong_thr = torch.clamp(med + 7.0 * mad, min=0.22)

    is_peak = axial_gain_full == F.max_pool2d(axial_gain_full[None, None], 7, 1, 3)[0, 0]
    strong_seeds = is_peak & (axial_gain_full >= strong_thr)

    peeled_20 = dark_20
    peel_gain_s2 = axial_gain_s2
    hidden_gain_s2 = torch.zeros_like(axial_gain_s2)

    if bool(strong_seeds.any()):
        strong_region = F.max_pool2d(strong_seeds[None, None].float(), 5, 1, 2)[0, 0] > 0
        core_amp = torch.where(strong_region, global_max, torch.zeros_like(global_max))
        planes_per_shell = max(1, n_planes_total // 10)
        core_shell = global_arg // planes_per_shell
        active_shells = torch.unique(core_shell[strong_seeds]).tolist()
        shell_cores, shell_kerns = [], []
        for sh in active_shells:
            sh_i = int(sh)
            m_sh = strong_region & (core_shell == sh_i)
            if bool(m_sh.any()):
                shell_cores.append(F.pad(torch.where(m_sh, core_amp, torch.zeros_like(core_amp)), (RIM, RIM, RIM, RIM)))
                mid_idx = min(n_planes_total - 1, sh_i * planes_per_shell + planes_per_shell // 2)
                hc_sh, _ = _chunk_transfer_cos_sin(z_all[mid_idx : mid_idx + 1], phase_1, sr_eff, use_band_limit)
                shell_kerns.append(hc_sh[0])
        if shell_cores:
            halo_est = torch.fft.irfft2(
                torch.fft.rfft2(torch.stack(shell_cores, 0)) * torch.stack(shell_kerns, 0), s=padded.shape
            )[:, RIM:-RIM, RIM:-RIM].sum(dim=0)
            protect = F.max_pool2d(strong_seeds[None, None].float(), 5, 1, 2)[0, 0] > 0
            halo_rings = torch.where(protect, torch.zeros_like(halo_est), halo_est)
            sig_peel = (signal - 0.65 * halo_rings) * (rel_f > 0).float()

            spec_p = torch.fft.rfft2(F.pad(sig_peel, (RIM, RIM, RIM, RIM)))
            p_slabs = []
            p_max_full = torch.full((h, w), -1e4, dtype=torch.float32, device=device)
            p_sum_full = torch.zeros((h, w), dtype=torch.float32, device=device)
            for s_i in range(NUM_SLABS_V2):
                p0, p1 = s_i * pps, (s_i + 1) * pps
                hc, _ = _chunk_transfer_cos_sin(z_all[p0:p1], phase_1, sr_eff, use_band_limit)
                pl = torch.clamp(torch.fft.irfft2(spec_p * hc, s=padded.shape)[:, RIM:-RIM, RIM:-RIM], min=0.0)
                del hc
                p_slabs.append(F.max_pool2d(pl.max(dim=0, keepdim=True).values, 2))
                p_sum_full = p_sum_full + pl.sum(dim=0)
                p_max_full = torch.maximum(p_max_full, pl.max(dim=0).values)
            peeled_20 = torch.cat(p_slabs, dim=0)
            peel_gain_full = torch.clamp(p_max_full - 0.55 * (p_sum_full / float(max(n_planes_total, 1))), min=0.0)
            peel_gain_s2 = F.max_pool2d(peel_gain_full[None, None], 2)[0, 0]
            hidden_gain_s2 = F.max_pool2d(torch.clamp(p_max_full - 0.88 * global_max, min=0.0)[None, None], 2)[0, 0]

    peel_plus_bright_20 = torch.maximum(peeled_20, 0.45 * bright_20)
    prom_20 = dark_20 - dark_20.mean(dim=0, keepdim=True)
    grad_prom_20 = grad_20 - grad_20.mean(dim=0, keepdim=True)

    prop_vol_s2 = torch.stack((dark_20, peel_plus_bright_20, prom_20, grad_20, grad_prom_20), dim=0).to(torch.float16)
    prop_2d = torch.stack((axial_gain_s2, norm_depth_s2, peel_gain_s2, hidden_gain_s2, rel_aperture_s2), dim=0).to(torch.float16)

    poly_dark_20 = torch.cat(poly_dark_list, dim=1)
    poly_lap_20 = torch.cat(poly_lap_list, dim=1)
    poly_lap_prom_20 = poly_lap_20 - poly_lap_20.mean(dim=1, keepdim=True)
    prop_poly_s2 = torch.cat((poly_dark_20, poly_lap_prom_20), dim=0).to(torch.float16)

    cpx_abs_20 = torch.cat(cpx_abs_list, dim=0)
    cpx_imr_20 = torch.cat(cpx_imr_list, dim=0)
    cpx_ridge_20 = torch.cat(cpx_ridge_list, dim=0)
    cpx_strip_20 = torch.cat(cpx_strip_list, dim=0)
    prop_cpx_s2 = torch.stack((cpx_abs_20, cpx_imr_20, cpx_ridge_20, cpx_strip_20), dim=0).to(torch.float16)
    return prop_vol_s2, prop_2d, prop_poly_s2, prop_cpx_s2


__all__ = [
    "default_pps_for_band",
    "transfer_complex_band_v5",
    "spatial_features_v5_gpu",
    "propagation_residual_v5_gpu",
]
