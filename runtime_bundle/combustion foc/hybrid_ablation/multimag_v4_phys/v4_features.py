"""HoloResNet v4 Features: Focal-Preserving Polyphase Propagation (`FP-Poly`).

Zero extra FFTs relative to `multimag_v3_features.py`:
Inside the exact same Fresnel slab loop, before `max_pool2d(2)` discards sub-pixel phase
information of 2.5-6 px focal cores & thin ligaments:
  - `spatial_features_v4_gpu` extracts:
      * `raw_base`    : `(5, H, W)` fp16 (exact parity with v3)
      * `raw_vol_s2`  : `(4, 20, H/2, W/2)` fp16 (exact parity with v3)
      * `raw_poly_s2` : `(8, 20, H/2, W/2)` fp16 = `[4ch lossless 2x2 poly_dark, 4ch unblurred poly_lap]`
  - `propagation_residual_v4_gpu` extracts:
      * `prop_vol_s2`  : `(5, 20, H/2, W/2)` fp16 (exact parity with v3)
      * `prop_2d_s2`   : `(5, H/2, W/2)` fp16 (exact parity with v3)
      * `prop_poly_s2` : `(4, 20, H/2, W/2)` fp16 = `[4ch lossless 2x2 poly_pos_dark]`
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Tuple

import numpy as np
import torch
from torch.nn import functional as F

V4_DIR = Path(__file__).resolve().parent
ABL_DIR = V4_DIR.parent
DEPTH_DIR = ABL_DIR.parents[1] / "depth reconstruction"
for p in (str(ABL_DIR), str(DEPTH_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from multimag_v3_features import (  # noqa: E402
    RIM,
    _edge_kernels,
    _get_kernels_adaptive,
    _huge_safe_fine_px,
    _huge_safe_lowpass,
    _inpaint_dark_soft_v3,
    _unpack_arm_2d,
    bg2d_key,
)
from overlap3d_v2.features import NUM_SLABS_V2  # noqa: E402


def _poly_unshuffle_2slabs(x_2hw: torch.Tensor) -> torch.Tensor:
    """Lossless 2x2 polyphase rearrangement on `(2, H, W)` -> `(4, 2, H/2, W/2)`."""
    # pixel_unshuffle on (2, 1, H, W) -> (2, 4, H/2, W/2), permute -> (4, 2, H/2, W/2)
    return F.pixel_unshuffle(x_2hw.unsqueeze(1), 2).permute(1, 0, 2, 3).contiguous()


@torch.no_grad()
def spatial_features_v4_gpu(
    image: np.ndarray,
    pitch_um: float,
    device: torch.device,
    group: str = "CF4",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(raw_base, raw_vol_s2, raw_poly_s2)` with ZERO extra Fresnel FFTs vs v3."""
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
    kernels, pps = _get_kernels_adaptive(*padded.shape, group, device, pitch_um)
    gauss_k, sobel_xy = _edge_kernels(str(device))

    slab_peaks_s2, slab_idx_s2, slab_grads_s2 = [], [], []
    poly_dark_list, poly_lap_list = [], []
    chunk_sz = pps * 2
    for k_chunk in kernels.split(chunk_sz):
        planes = torch.fft.irfft2(spectrum * k_chunk, s=padded.shape)[:, RIM:-RIM, RIM:-RIM]
        two_slabs = planes.reshape(2, pps, h, w)
        w_max, w_idx = two_slabs.max(dim=1)  # (2, H, W)
        slab_peaks_s2.append(F.max_pool2d(w_max, 2))
        slab_idx_s2.append(F.avg_pool2d(w_idx.float() / float(max(1, pps - 1)) - 0.5, 2))

        # Focal-Preserving Polyphase: lossless 2x2 sub-pixel phases BEFORE pooling
        poly_dark_list.append(_poly_unshuffle_2slabs(w_max))  # (4, 2, H/2, W/2)
        # Unblurred focal local peak-contrast / Laplacian preserving 3 px dark cores
        w_avg3 = F.avg_pool2d(F.pad(w_max.unsqueeze(1), (1, 1, 1, 1), mode="replicate"), 3, 1, 0)[:, 0]
        lap = w_max - w_avg3
        poly_lap_list.append(_poly_unshuffle_2slabs(lap))  # (4, 2, H/2, W/2)

        p4 = planes.unsqueeze(1)
        blur4 = F.conv2d(F.pad(p4, (1, 1, 1, 1), mode="replicate"), gauss_k)
        gxy = F.conv2d(F.pad(blur4, (1, 1, 1, 1), mode="replicate"), sobel_xy)
        tg = torch.sqrt(gxy[:, 0].square() + gxy[:, 1].square() + 1e-8)
        slab_grads_s2.append(F.max_pool2d(tg.reshape(2, pps, h, w).max(dim=1).values, 2))

    raw_dark_20 = torch.cat(slab_peaks_s2, dim=0)
    raw_idx_20 = torch.cat(slab_idx_s2, dim=0)
    raw_grad_20 = torch.cat(slab_grads_s2, dim=0)
    raw_grad_prom_20 = raw_grad_20 - raw_grad_20.mean(dim=0, keepdim=True)
    raw_vol_s2 = torch.stack((raw_dark_20, raw_idx_20, raw_grad_20, raw_grad_prom_20), dim=0).to(torch.float16)

    poly_dark_20 = torch.cat(poly_dark_list, dim=1)  # (4, 20, H/2, W/2)
    poly_lap_20 = torch.cat(poly_lap_list, dim=1)    # (4, 20, H/2, W/2)
    poly_lap_prom_20 = poly_lap_20 - poly_lap_20.mean(dim=1, keepdim=True)
    raw_poly_s2 = torch.cat((poly_dark_20, poly_lap_prom_20), dim=0).to(torch.float16)
    return raw_base, raw_vol_s2, raw_poly_s2


@torch.no_grad()
def propagation_residual_v4_gpu(
    image: np.ndarray,
    bg_t: torch.Tensor | None,
    reliability_t: torch.Tensor | None,
    group: str,
    pitch_um: float,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(prop_vol_s2, prop_2d_s2, prop_poly_s2)` with ZERO extra Fresnel FFTs vs v3."""
    h, w = image.shape
    h2, w2 = h // 2, w // 2
    if bg_t is None or reliability_t is None or not bool((reliability_t > 0).any()):
        return (
            torch.zeros((5, NUM_SLABS_V2, h2, w2), dtype=torch.float16, device=device),
            torch.zeros((5, h2, w2), dtype=torch.float16, device=device),
            torch.zeros((8, NUM_SLABS_V2, h2, w2), dtype=torch.float16, device=device),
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
    kernels, pps = _get_kernels_adaptive(*padded.shape, group, device, pitch_um)
    n_planes_total = kernels.shape[0]
    chunk_sz = pps * 2
    gauss_k, sobel_xy = _edge_kernels(str(device))

    dark_slabs, bright_slabs, grad_slabs, poly_dark_list, poly_lap_list = [], [], [], [], []
    global_max = torch.full((h, w), -1e4, dtype=torch.float32, device=device)
    global_arg = torch.zeros((h, w), dtype=torch.int64, device=device)
    plane_sum = torch.zeros((h, w), dtype=torch.float32, device=device)
    plane_offset = 0

    for k_chunk in kernels.split(chunk_sz):
        planes = torch.fft.irfft2(spectrum * k_chunk, s=padded.shape)[:, RIM:-RIM, RIM:-RIM]
        pos_p = torch.clamp(planes, min=0.0)
        neg_p = torch.clamp(-planes, min=0.0)

        pos_slab_max = pos_p.reshape(2, pps, h, w).max(dim=1).values  # (2, H, W)
        dark_slabs.append(F.max_pool2d(pos_slab_max, 2))
        poly_dark_list.append(_poly_unshuffle_2slabs(pos_slab_max))   # (4, 2, H/2, W/2)
        pos_avg3 = F.avg_pool2d(F.pad(pos_slab_max.unsqueeze(1), (1, 1, 1, 1), mode="replicate"), 3, 1, 0)[:, 0]
        pos_lap = pos_slab_max - pos_avg3
        poly_lap_list.append(_poly_unshuffle_2slabs(pos_lap))         # (4, 2, H/2, W/2)
        bright_slabs.append(F.max_pool2d(neg_p.reshape(2, pps, h, w).max(dim=1).values, 2))

        p4 = planes.unsqueeze(1)
        blur4 = F.conv2d(F.pad(p4, (1, 1, 1, 1), mode="replicate"), gauss_k)
        gxy = F.conv2d(F.pad(blur4, (1, 1, 1, 1), mode="replicate"), sobel_xy)
        tg = torch.sqrt(gxy[:, 0].square() + gxy[:, 1].square() + 1e-8)
        grad_slabs.append(F.max_pool2d(tg.reshape(2, pps, h, w).max(dim=1).values, 2))

        plane_sum = plane_sum + pos_p.sum(dim=0)
        chunk_max, chunk_idx = pos_p.max(dim=0)
        better = chunk_max > global_max
        global_max = torch.where(better, chunk_max, global_max)
        global_arg = torch.where(better, plane_offset + chunk_idx, global_arg)
        plane_offset += planes.shape[0]

    dark_20 = torch.cat(dark_slabs, dim=0)
    bright_20 = torch.cat(bright_slabs, dim=0)
    grad_20 = torch.cat(grad_slabs, dim=0)
    prop_dark_20 = torch.cat(poly_dark_list, dim=1)
    prop_lap_20 = torch.cat(poly_lap_list, dim=1)
    prop_lap_prom_20 = prop_lap_20 - prop_lap_20.mean(dim=1, keepdim=True)
    prop_poly_s2 = torch.cat((prop_dark_20, prop_lap_prom_20), dim=0).to(torch.float16)

    plane_mean = plane_sum / max(1, plane_offset)
    axial_gain_full = torch.clamp(global_max - 0.55 * plane_mean, min=0.0)
    axial_gain_s2 = F.max_pool2d(axial_gain_full[None, None], 2)[0, 0]
    norm_depth_s2 = F.avg_pool2d((global_arg.float() / float(max(1, n_planes_total - 1)) - 0.5)[None, None], 2)[0, 0]

    illum_rel = rel_f * ((bg_f > 24.0).float() * 0.85 + 0.15)
    rel_s2 = F.avg_pool2d(rel_f[None, None], 2)[0, 0]
    ring_rel_s2 = F.avg_pool2d(F.avg_pool2d(illum_rel[None, None], 2), 21, 1, 10)[0, 0]
    rel_aperture_s2 = torch.maximum(rel_s2, 0.85 * ring_rel_s2).clamp(0.0, 1.0)

    valid_vals = axial_gain_full[rel_f > 0]
    med = valid_vals.median() if valid_vals.numel() > 100 else axial_gain_full.new_zeros(())
    mad = (valid_vals - med).abs().median().clamp_min(1e-4) * 1.4826 if valid_vals.numel() > 100 else axial_gain_full.new_tensor(0.02)
    strong_thr = torch.clamp(med + 7.0 * mad, min=0.22)

    is_peak = axial_gain_full == F.max_pool2d(axial_gain_full[None, None], 7, 1, 3)[0, 0]
    strong_seeds = is_peak & (axial_gain_full >= strong_thr)

    peeled_20 = dark_20
    peel_gain_s2 = axial_gain_s2
    hidden_gain_s2 = torch.zeros_like(axial_gain_s2)

    if bool(strong_seeds.any()):
        strong_region = F.max_pool2d(strong_seeds[None, None].float(), 5, 1, 2)[0, 0] > 0
        core_amp = torch.where(strong_region, global_max, torch.zeros_like(global_max))
        planes_per_shell = n_planes_total // 10
        core_shell = global_arg // planes_per_shell
        active_shells = torch.unique(core_shell[strong_seeds]).tolist()
        shell_cores, shell_kerns = [], []
        for sh in active_shells:
            sh_i = int(sh)
            m_sh = strong_region & (core_shell == sh_i)
            if bool(m_sh.any()):
                shell_cores.append(F.pad(torch.where(m_sh, core_amp, torch.zeros_like(core_amp)), (RIM, RIM, RIM, RIM)))
                shell_kerns.append(kernels[min(n_planes_total - 1, sh_i * planes_per_shell + planes_per_shell // 2)])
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
            for k_chunk in kernels.split(chunk_sz):
                pl = torch.clamp(torch.fft.irfft2(spec_p * k_chunk, s=padded.shape)[:, RIM:-RIM, RIM:-RIM], min=0.0)
                p_slabs.append(F.max_pool2d(pl.reshape(2, pps, h, w).max(dim=1).values, 2))
                p_sum_full = p_sum_full + pl.sum(dim=0)
                p_max_full = torch.maximum(p_max_full, pl.max(dim=0).values)
            peeled_20 = torch.cat(p_slabs, dim=0)
            peel_gain_full = torch.clamp(p_max_full - 0.55 * (p_sum_full / float(n_planes_total)), min=0.0)
            peel_gain_s2 = F.max_pool2d(peel_gain_full[None, None], 2)[0, 0]
            hidden_gain_s2 = F.max_pool2d(torch.clamp(p_max_full - 0.88 * global_max, min=0.0)[None, None], 2)[0, 0]

    peel_plus_bright_20 = torch.maximum(peeled_20, 0.45 * bright_20)
    prom_20 = dark_20 - dark_20.mean(dim=0, keepdim=True)
    grad_prom_20 = grad_20 - grad_20.mean(dim=0, keepdim=True)

    prop_vol_s2 = torch.stack((dark_20, peel_plus_bright_20, prom_20, grad_20, grad_prom_20), dim=0).to(torch.float16)
    prop_2d_s2 = torch.stack((axial_gain_s2, norm_depth_s2, peel_gain_s2, hidden_gain_s2, rel_aperture_s2), dim=0).to(torch.float16)
    return prop_vol_s2, prop_2d_s2, prop_poly_s2


__all__ = [
    "spatial_features_v4_gpu",
    "propagation_residual_v4_gpu",
    "_unpack_arm_2d",
    "bg2d_key",
]
