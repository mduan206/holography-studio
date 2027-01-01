"""ALGO-007 v2.3.1: Strictly D4-Equivariant Macroscopic 1D Schlieren Flame-Sheath Gate.

Replaces the archived negative-result `flame_cliff_gate.py` (which over-triggered on 255 DN
overexposed flat backgrounds and fine particle edges) with a pure-GPU (<1 ms), zero-retrain
macroscopic 1D structure-tensor coherence gate targeting curved thermal-gradient schlieren
flame sheaths:
  - Layer 1 (`compute_schlieren_sheath_gate`): attenuates background subtraction weight `alpha`
    ONLY where BOTH raw frame AND background-subtracted residual exhibit strong macroscopic 1D
    anisotropy (`coh_raw > 0.74, ene_raw > 1.8, coh_res > 0.72, ene_res > 1.8` at stride-2
    equivalent of `sigma_g=3 px, sigma_w=16 px`).
  - Layer 2 (`calibrate_schlieren_scores`): smoothly penalizes low-confidence (`sc < 0.62`,
    `max_penalty=0.68`) caustic detections sitting on the union of `sheath_raw_s2` and dilated
    `sheath_mov_s2` (`sheath_l2_s2`), closing upper/lower sheath-tail leaks while leaving
    high-confidence real particles (`sc >= 0.62`) strictly untouched.
"""
from __future__ import annotations

import math
from typing import Tuple, Union

import numpy as np
import torch
from torch.nn import functional as F

_GAUSS_CACHE: dict[Tuple[float, str, torch.dtype], torch.Tensor] = {}


def _gauss_kernel_1d(sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (round(float(sigma), 4), str(device), dtype)
    if key in _GAUSS_CACHE:
        return _GAUSS_CACHE[key]
    k = 2 * int(math.ceil(3.0 * max(float(sigma), 1e-3))) + 1
    r = k // 2
    x = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    w = torch.exp(-0.5 * (x / max(float(sigma), 1e-3)) ** 2)
    w = (w / w.sum()).to(dtype=dtype)
    if len(_GAUSS_CACHE) >= 32:
        _GAUSS_CACHE.clear()
    _GAUSS_CACHE[key] = w
    return w


def _gauss_blur_2d(x_4d: torch.Tensor, sigma: float) -> torch.Tensor:
    """Strictly D4-equivariant separable 2D Gaussian blur with replicate padding."""
    if float(sigma) <= 0.0:
        return x_4d
    w = _gauss_kernel_1d(float(sigma), x_4d.device, x_4d.dtype)
    r = w.numel() // 2
    kh = w.view(1, 1, 1, -1)
    kv = w.view(1, 1, -1, 1)
    y = F.pad(x_4d, (r, r, 0, 0), mode="replicate")
    y = F.conv2d(y, kh)
    y = F.pad(y, (0, 0, r, r), mode="replicate")
    y = F.conv2d(y, kv)
    return y


def _structure_tensor_s2(
    arr_s2_4d: torch.Tensor,
    sig_g_s2: float = 1.5,
    sig_w_s2: float = 8.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute `(coherence, energy)` on stride-2 tensor in full-res `DN/px` units."""
    lp = _gauss_blur_2d(arr_s2_4d, sig_g_s2)
    dev = lp.device
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=dev, dtype=torch.float32)
    ky = kx.T.contiguous()
    k = torch.stack((kx, ky), dim=0).view(2, 1, 3, 3)
    gxy = F.conv2d(F.pad(lp, (1, 1, 1, 1), mode="replicate"), k) / 16.0
    gx = gxy[:, 0:1]
    gy = gxy[:, 1:2]
    jxx = _gauss_blur_2d(gx * gx, sig_w_s2)
    jyy = _gauss_blur_2d(gy * gy, sig_w_s2)
    jxy = _gauss_blur_2d(gx * gy, sig_w_s2)
    tr = jxx + jyy + 1e-6
    diff = torch.sqrt((jxx - jyy).square() + 4.0 * jxy.square() + 1e-12)
    coh = (diff / tr).clamp(0.0, 1.0)
    ene = torch.sqrt(tr)
    return coh[0, 0], ene[0, 0]


def _ramp(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    return ((x - float(lo)) / max(float(hi) - float(lo), 1e-4)).clamp(0.0, 1.0)


def compute_schlieren_sheath_gate(
    raw_hw: torch.Tensor,
    bg_hw: torch.Tensor,
    *,
    sig_g_s2: float = 1.5,
    sig_w_s2: float = 8.0,
    coh_raw_lo: float = 0.74,
    coh_raw_hi: float = 0.88,
    ene_raw_lo: float = 1.8,
    ene_raw_hi: float = 3.4,
    coh_res_lo: float = 0.72,
    coh_res_hi: float = 0.88,
    ene_res_lo: float = 1.8,
    ene_res_hi: float = 3.4,
    raw_coh_lo: float = 0.76,
    raw_coh_hi: float = 0.90,
    raw_ene_lo: float = 2.0,
    raw_ene_hi: float = 3.6,
    dilate_s2: int = 5,
    smooth_dil_s2: float = 1.5,
    max_atten: float = 0.95,
    alpha_floor: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute strictly D4-equivariant `(atten_hw, atten_s2, sheath_mov_s2, sheath_l2_s2)`.

    Args:
        raw_hw: `(H, W)` float tensor (0..255 DN).
        bg_hw: `(H, W)` float tensor of estimated background (0..255 DN).

    Returns:
        atten_hw: `(H, W)` float32 in `[alpha_floor, 1.0]`
        atten_s2: `(1, 1, H/2, W/2)` float32 in `[alpha_floor, 1.0]`
        sheath_mov_s2: `(1, 1, H/2, W/2)` float32 in `[0.0, 1.0]`
        sheath_l2_s2: `(1, 1, H/2, W/2)` float32 in `[0.0, 1.0]` (union of `sheath_raw_s2` and dilated `sheath_mov_s2`)
    """
    raw_f = raw_hw.float()
    bg_f = bg_hw.float()
    h, w = raw_f.shape
    pad_h = h % 2
    pad_w = w % 2
    if pad_h or pad_w:
        raw_in = F.pad(raw_f[None, None], (0, pad_w, 0, pad_h), mode="replicate")
        bg_in = F.pad(bg_f[None, None], (0, pad_w, 0, pad_h), mode="replicate")
    else:
        raw_in = raw_f[None, None]
        bg_in = bg_f[None, None]

    raw_s2 = F.avg_pool2d(raw_in, kernel_size=2, stride=2)
    bg_s2 = F.avg_pool2d(bg_in, kernel_size=2, stride=2)

    coh_raw, ene_raw = _structure_tensor_s2(raw_s2, sig_g_s2=sig_g_s2, sig_w_s2=sig_w_s2)
    coh_res, ene_res = _structure_tensor_s2(raw_s2 - bg_s2, sig_g_s2=sig_g_s2, sig_w_s2=sig_w_s2)

    sheath_mov = (
        _ramp(coh_raw, coh_raw_lo, coh_raw_hi)
        * _ramp(ene_raw, ene_raw_lo, ene_raw_hi)
        * _ramp(coh_res, coh_res_lo, coh_res_hi)
        * _ramp(ene_res, ene_res_lo, ene_res_hi)
    )
    sheath_mov_s2 = sheath_mov[None, None]

    p_dil = int(dilate_s2) // 2
    if p_dil > 0:
        dil_pad = F.pad(sheath_mov_s2, (p_dil, p_dil, p_dil, p_dil), mode="replicate")
        sheath_dil = F.max_pool2d(dil_pad, kernel_size=int(dilate_s2), stride=1, padding=0)
    else:
        sheath_dil = sheath_mov_s2
    sheath_dil_s2 = _gauss_blur_2d(sheath_dil, smooth_dil_s2)

    atten_s2 = (1.0 - float(max_atten) * sheath_dil_s2).clamp(float(alpha_floor), 1.0)
    atten_hw = F.interpolate(atten_s2, size=(h, w), mode="bilinear", align_corners=False)[0, 0]

    sheath_raw_base = (_ramp(coh_raw, raw_coh_lo, raw_coh_hi) * _ramp(ene_raw, raw_ene_lo, raw_ene_hi))[None, None]
    sheath_raw_s2 = _gauss_blur_2d(sheath_raw_base, 1.0).clamp(0.0, 1.0)
    sheath_l2_s2 = torch.maximum(sheath_raw_s2, sheath_dil_s2).clamp(0.0, 1.0)

    return atten_hw, atten_s2, sheath_mov_s2, sheath_l2_s2


def calibrate_schlieren_scores(
    cands: np.ndarray,
    sheath_raw_s2: Union[np.ndarray, torch.Tensor],
    *,
    protect_lo: float = 0.45,
    protect_hi: float = 0.62,
    max_penalty: float = 0.68,
) -> Tuple[np.ndarray, int]:
    """Layer 2: smooth high-conf-protected soft score calibration on 1D raw schlieren sheaths.

    Args:
        cands: `(N, 4)` array `[x_px, y_px, score, z_mm]`.
        sheath_raw_s2: `(H/2, W/2)` or `(1, 1, H/2, W/2)` sheath map in `[0, 1]`.

    Returns:
        (calibrated_cands_sorted, n_attenuated)
    """
    if cands is None or len(cands) == 0:
        return cands, 0
    if isinstance(sheath_raw_s2, torch.Tensor):
        shr_np = sheath_raw_s2.detach().float().cpu().numpy()
    else:
        shr_np = np.asarray(sheath_raw_s2, dtype=np.float32)
    while shr_np.ndim > 2:
        shr_np = shr_np[0]
    h2, w2 = shr_np.shape

    out = np.array(cands, dtype=np.float32, copy=True)
    ix = np.clip(np.floor(out[:, 0] / 2.0).astype(np.int64), 0, w2 - 1)
    iy = np.clip(np.floor(out[:, 1] / 2.0).astype(np.int64), 0, h2 - 1)
    shr = np.clip(shr_np[iy, ix], 0.0, 1.0)
    sc = out[:, 2]

    span = max(float(protect_hi) - float(protect_lo), 1e-4)
    t = np.clip((sc - float(protect_lo)) / span, 0.0, 1.0)
    prot = t * t * (3.0 - 2.0 * t)
    sc_new = sc * (1.0 - float(max_penalty) * shr * (1.0 - prot))
    n_att = int(((shr > 0.25) & (sc_new < sc - 1e-4)).sum())
    out[:, 2] = sc_new
    order = np.argsort(-out[:, 2], kind="mergesort")
    return out[order], n_att


__all__ = ["compute_schlieren_sheath_gate", "calibrate_schlieren_scores"]
