"""Frozen 80-plane features and three-frame aggregation (2026-12-10)."""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from pod_attention_inference import RIM, phase_per_mm

DEPTH_MM_V2 = 100.0
NUM_PLANES_V2 = 80
NUM_SLABS_V2 = 20
SLAB_MM_V2 = 5.0

@lru_cache(maxsize=3)
def transfer_80(height: int, width: int, group: str, device_str: str, pitch_um: float) -> torch.Tensor:
    """80-plane Fresnel cosine transfer kernel `(80, H_pad, W_rfft)` at 1.25 mm axial spacing (0.625..99.375 mm)."""
    device = torch.device(device_str)
    z = torch.arange(0.625, DEPTH_MM_V2, 1.25, device=device, dtype=torch.float32)  # (80,)
    phase = phase_per_mm(height, width, group, device, pitch_um=pitch_um)
    return torch.cos(z[:, None, None] * phase)


@torch.no_grad()
def _inpaint_dark_propellant_blocks(img_t: torch.Tensor, dark_thr: float = 24.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Smoothly fill opaque propellant / heavy-soot blocks (`<= dark_thr DN`) with illuminated surrounding averages
    so sharp +120 DN propellant boundaries do not launch intense step-edge diffraction ringing during `rfft2`."""
    illum_mask = (img_t > dark_thr).float()
    if bool((illum_mask > 0.5).all()) or not bool((illum_mask > 0.5).any()):
        return img_t, illum_mask
    weighted = img_t * illum_mask
    # Two-scale normalized convolution (33x33 local + 97x97 broad fallback) fills dark slabs smoothly on GPU
    num33 = F.avg_pool2d(weighted[None, None], 33, 1, 16)[0, 0]
    den33 = F.avg_pool2d(illum_mask[None, None], 33, 1, 16)[0, 0]
    num97 = F.avg_pool2d(weighted[None, None], 97, 1, 48)[0, 0]
    den97 = F.avg_pool2d(illum_mask[None, None], 97, 1, 48)[0, 0]
    fill_local = torch.where(den33 > 0.05, num33 / den33.clamp_min(0.05),
                             torch.where(den97 > 0.02, num97 / den97.clamp_min(0.02), img_t.mean()))
    # Soft transition over 18..32 DN avoids artificial derivative kinks
    blend = ((img_t - 18.0) / 14.0).clamp(0.0, 1.0)
    healed = blend * img_t + (1.0 - blend) * fill_local
    return healed, illum_mask


@torch.no_grad()
def spatial_features_v2_gpu(
    image: np.ndarray,
    group: str,
    pitch_um: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute upgraded full-res spatial base `(5, H, W)` + Stride-2 20-slab raw optical volume `(2, 20, H/2, W/2)`.

    Returns:
        raw_base_5ch: float16 `(5, H, W)`
            - 0: `(I - 128) / 64`
            - 1: variance-stabilized multi-scale (`33 + 97`) un-hollowed dark signal (preserves 100-300 um interiors!)
            - 2: fine high-frequency dark/edge contrast (`5x5` blur - `I`)
            - 3: bright constructive / Poisson-spot signal `(I - lowpass) / sqrt(scale)` (helps dark-bg & SiO2 spheres)
            - 4: optical group indicator (`+1` CF3, `-1` CF2)
        raw_vol_s2: float16 `(2, 20, H/2, W/2)`
            - [0, k]: max 80-plane dark-core contrast in 5 mm slab `k` (`k = 0..19`) pooled to Stride-2 (`2 px`)
            - [1, k]: normalized intra-slab winning sub-plane index (`0..3 -> -0.5..+0.5`) avg-pooled to Stride-2
    """
    h, w = image.shape
    img_t = torch.as_tensor(image, dtype=torch.float32, device=device)
    healed_t, _ = _inpaint_dark_propellant_blocks(img_t, dark_thr=24.0)

    # Multi-scale un-hollowed lowpass on GPU: 0.35 * 33x33 + 0.65 * 97x97 keeps 30-48 px large spheres solid!
    lp33 = F.avg_pool2d(F.avg_pool2d(healed_t[None, None], 17, 1, 8), 17, 1, 8)[0, 0]
    lp97 = F.avg_pool2d(F.avg_pool2d(healed_t[None, None], 49, 1, 24), 49, 1, 24)[0, 0]
    lowpass = 0.35 * lp33 + 0.65 * lp97
    fine = F.avg_pool2d(healed_t[None, None], 5, 1, 2)[0, 0]

    # Variance-stabilized denominator 2.2 * sqrt(max(lowpass - 12, 12)) boosts dim-region (25-45 DN) fringe SNR
    vst_denom = 2.2 * torch.sqrt(torch.clamp(lowpass - 12.0, min=12.0))
    ch0 = (img_t - 128.0) / 64.0
    ch1_dark = ((lowpass - healed_t) / vst_denom).clamp(-1.5, 2.0)
    ch2_fine = ((fine - img_t) / vst_denom).clamp(-1.5, 2.0)
    ch3_bright = ((img_t - lowpass) / vst_denom).clamp(-1.0, 2.0)
    ch4_opt = torch.full_like(img_t, 1.0 if group == "CF3" else -1.0)
    raw_base_5ch = torch.stack((ch0, ch1_dark, ch2_fine, ch3_bright, ch4_opt), dim=0).to(torch.float16)

    # 80-plane Fresnel propagation of step-free un-hollowed signal `ch1_dark` -> 20 slabs x Stride-2
    padded = F.pad(ch1_dark, (RIM, RIM, RIM, RIM))
    spectrum = torch.fft.rfft2(padded)
    kernels_80 = transfer_80(*padded.shape, group, str(device), float(round(pitch_um, 6)))

    slab_peaks_s2 = []
    slab_idx_s2 = []
    # Process 2 slabs (8 planes) per batch for minimal VRAM & maximum Tensor/cuFFT throughput
    for k_chunk in kernels_80.split(8):
        planes = torch.fft.irfft2(spectrum * k_chunk, s=padded.shape)[:, RIM:-RIM, RIM:-RIM]  # (8, H, W)
        two_slabs = planes.reshape(2, 4, h, w)
        w_max, w_idx = two_slabs.max(dim=1)  # (2, H, W)
        slab_peaks_s2.append(F.max_pool2d(w_max, 2))
        slab_idx_s2.append(F.avg_pool2d(w_idx.float() / 3.0 - 0.5, 2))

    peaks_20 = torch.cat(slab_peaks_s2, dim=0)  # (20, H/2, W/2)
    idxs_20 = torch.cat(slab_idx_s2, dim=0)     # (20, H/2, W/2)
    raw_vol_s2 = torch.stack((peaks_20, idxs_20), dim=0).to(torch.float16)
    return raw_base_5ch, raw_vol_s2


@torch.no_grad()
def propagation_residual_20slab_s2_v2(
    image: np.ndarray,
    bg_t: torch.Tensor | None,
    reliability_t: torch.Tensor | None,
    group: str,
    pitch_um: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Stride-2 20-slab Fresnel propagation residual + CLEAN halo peeling + half-aperture reliability.

    Returns:
        prop_vol_s2: float16 `(3, 20, H/2, W/2)`
            - [0, k]: Variance-stabilized dark-core focal contrast in 5 mm slab `k` (`k = 0..19`) at Stride-2
            - [1, k]: Dual-polarity / bright-core & CLEAN-peeled focal contrast in slab `k` at Stride-2
            - [2, k]: Per-slab axial prominence `slab_peak[k] - mean_k(slab_peak)` at Stride-2
        prop_2d_s2: float16 `(5, H/2, W/2)`
            - 0: Full-volume 80-plane Axial Focus Gain `max_z - 0.55 * mean_z` (Stride-2)
            - 1: Normalized winning plane index `argmax_z / 79.0 - 0.5` (Stride-2)
            - 2: CLEAN Halo-Peeled Axial Focus Gain (Stride-2)
            - 3: Halo-Unmasked Hidden Particle Gain `clamp(peeled_max - 0.88 * unpeeled_max, min=0)` (Stride-2)
            - 4: Half-Aperture Fresnel Ring Support `rel_aperture` (`max(rel_s2, 0.85 * avg_pool(rel, 41))`)
                 -> Stays >0 even when particle center sits on `<=22 DN` black soot/propellant if outer rings are lit!
    """
    h, w = image.shape
    h2, w2 = h // 2, w // 2
    if bg_t is None or reliability_t is None or not bool((reliability_t > 0).any()):
        return (
            torch.zeros((3, NUM_SLABS_V2, h2, w2), dtype=torch.float16, device=device),
            torch.zeros((5, h2, w2), dtype=torch.float16, device=device),
        )

    img_t = torch.as_tensor(image, dtype=torch.float32, device=device)
    rel_f = reliability_t.float()
    # Active illumination support: give dark propellant slabs (bg_t <= 22 DN) low direct weight in wavefield source
    # so propellant sensor noise isn't amplified, while outer illuminated Fresnel rings carry full weight!
    illum_w = ((bg_t - 15.0) / 14.0).clamp(0.15, 1.0) * (rel_f > 0).float()

    vst_denom = 2.2 * torch.sqrt(torch.clamp(bg_t - 12.0, min=9.0))
    pert = (((bg_t - img_t) / vst_denom) * illum_w).clamp(-1.15, 1.35)

    # Multi-scale un-hollowed detrending (`33 + 97` instead of `25x25`!) preserves 100-300 um solid cores
    b33 = F.avg_pool2d(F.avg_pool2d(pert[None, None], 17, 1, 8), 17, 1, 8)[0, 0]
    b97 = F.avg_pool2d(F.avg_pool2d(pert[None, None], 49, 1, 24), 49, 1, 24)[0, 0]
    signal = (pert - (0.35 * b33 + 0.65 * b97)) * (rel_f > 0).float()

    padded = F.pad(signal, (RIM, RIM, RIM, RIM))
    spectrum = torch.fft.rfft2(padded)
    kernels_80 = transfer_80(*padded.shape, group, str(device), float(round(pitch_um, 6)))

    dark_slabs = []
    bright_slabs = []
    global_max = torch.full((h, w), -1e4, dtype=torch.float32, device=device)
    global_arg = torch.zeros((h, w), dtype=torch.int64, device=device)
    plane_sum = torch.zeros((h, w), dtype=torch.float32, device=device)
    plane_offset = 0

    for k_chunk in kernels_80.split(8):
        planes = torch.fft.irfft2(spectrum * k_chunk, s=padded.shape)[:, RIM:-RIM, RIM:-RIM]  # (8, H, W)
        pos_p = torch.clamp(planes, min=0.0)
        neg_p = torch.clamp(-planes, min=0.0)  # Constructive / transparent-sphere phase-bright focal core

        pos_2 = pos_p.reshape(2, 4, h, w)
        neg_2 = neg_p.reshape(2, 4, h, w)
        d_max, d_idx = pos_2.max(dim=1)
        b_max = neg_2.max(dim=1).values
        dark_slabs.append(F.max_pool2d(d_max, 2))
        bright_slabs.append(F.max_pool2d(b_max, 2))

        plane_sum = plane_sum + pos_p.sum(dim=0)
        chunk_max, chunk_idx = pos_p.max(dim=0)
        better = chunk_max > global_max
        global_max = torch.where(better, chunk_max, global_max)
        global_arg = torch.where(better, plane_offset + chunk_idx, global_arg)
        plane_offset += planes.shape[0]

    dark_20 = torch.cat(dark_slabs, dim=0)      # (20, H/2, W/2)
    bright_20 = torch.cat(bright_slabs, dim=0)  # (20, H/2, W/2)

    plane_mean = plane_sum / max(1, plane_offset)
    axial_gain_full = torch.clamp(global_max - 0.55 * plane_mean, min=0.0)
    axial_gain_s2 = F.max_pool2d(axial_gain_full[None, None], 2)[0, 0]
    norm_depth_s2 = F.avg_pool2d((global_arg.float() / 79.0 - 0.5)[None, None], 2)[0, 0]

    # Half-Aperture Fresnel Ring Support: stays active over dark soot if surrounding 41x41 ring aperture is lit
    illum_rel = rel_f * ((bg_t > 24.0).float() * 0.85 + 0.15)
    rel_s2 = F.avg_pool2d(rel_f[None, None], 2)[0, 0]
    ring_rel_s2 = F.avg_pool2d(F.avg_pool2d(illum_rel[None, None], 2), 21, 1, 10)[0, 0]
    rel_aperture_s2 = torch.maximum(rel_s2, 0.85 * ring_rel_s2).clamp(0.0, 1.0)

    # Physical CLEAN Strong-Core Wavefield Peeling (grouped into 10 coarse shells of 8 planes = 10 mm)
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
        core_shell = global_arg // 8  # 0..9
        active_shells = torch.unique(core_shell[strong_seeds]).tolist()
        shell_cores, shell_kerns = [], []
        for sh in active_shells:
            sh_i = int(sh)
            m_sh = strong_region & (core_shell == sh_i)
            if bool(m_sh.any()):
                shell_cores.append(F.pad(torch.where(m_sh, core_amp, torch.zeros_like(core_amp)), (RIM, RIM, RIM, RIM)))
                shell_kerns.append(kernels_80[min(79, sh_i * 8 + 4)])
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
            for k_chunk in kernels_80.split(8):
                pl = torch.clamp(torch.fft.irfft2(spec_p * k_chunk, s=padded.shape)[:, RIM:-RIM, RIM:-RIM], min=0.0)
                p_slabs.append(F.max_pool2d(pl.reshape(2, 4, h, w).max(dim=1).values, 2))
                p_sum_full = p_sum_full + pl.sum(dim=0)
                p_max_full = torch.maximum(p_max_full, pl.max(dim=0).values)
            peeled_20 = torch.cat(p_slabs, dim=0)
            peel_gain_full = torch.clamp(p_max_full - 0.55 * (p_sum_full / 80.0), min=0.0)
            peel_gain_s2 = F.max_pool2d(peel_gain_full[None, None], 2)[0, 0]
            hidden_gain_s2 = F.max_pool2d(torch.clamp(p_max_full - 0.88 * global_max, min=0.0)[None, None], 2)[0, 0]

    # Combine peeled dark slabs with 0.35x dual-polarity bright core so transparent/dark-bg bright rings also register
    peel_plus_bright_20 = torch.maximum(peeled_20, 0.45 * bright_20)
    prom_20 = dark_20 - dark_20.mean(dim=0, keepdim=True)

    prop_vol_s2 = torch.stack((dark_20, peel_plus_bright_20, prom_20), dim=0).to(torch.float16)
    prop_2d_s2 = torch.stack((axial_gain_s2, norm_depth_s2, peel_gain_s2, hidden_gain_s2, rel_aperture_s2), dim=0).to(torch.float16)
    return prop_vol_s2, prop_2d_s2


@torch.no_grad()
def build_t3_neighbor_context_gpu(
    curr_img: np.ndarray,
    prev_img: np.ndarray | None,
    next_img: np.ndarray | None,
    prev_prop_vol_s2: torch.Tensor | None,
    next_prop_vol_s2: torch.Tensor | None,
    device: torch.device,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Construct 3-frame (`t-1, t, t+1`) sliding spatio-temporal context without extra FFTs in streaming mode!

    - `t3_motion_s2`: `(2, H/2, W/2)` camera-plane frame-to-frame motion innovation (`|I_t - I_{t-1}|`, `|I_t - I_{t+1}|`
      normalized by local sqrt intensity) -> immediately highlights fast-moving particles even over complex backgrounds!
    - `t3_env_20`: `(1, 20, H/2, W/2)` 5x5-dilated (`+-4 px` = `+-8 px` full-res motion cone) neighbor-frame
      20-slab focal envelope `0.5 * (MaxPool5(P_{t-1}) + MaxPool5(P_{t+1}))` -> bridges momentary dark-soot shadows
      or single-frame line-of-sight crossings!
    """
    if prev_img is None and next_img is None:
        return None, None
    c_t = torch.as_tensor(curr_img, dtype=torch.float32, device=device)
    p_t = torch.as_tensor(prev_img if prev_img is not None else next_img, dtype=torch.float32, device=device)
    n_t = torch.as_tensor(next_img if next_img is not None else prev_img, dtype=torch.float32, device=device)

    denom = 2.2 * torch.sqrt(torch.clamp(0.5 * (p_t + n_t) - 10.0, min=12.0))
    d_prev = ((p_t - c_t).abs() / denom).clamp(0.0, 2.5)
    d_next = ((n_t - c_t).abs() / denom).clamp(0.0, 2.5)
    m_mean = F.max_pool2d((0.5 * (d_prev + d_next))[None, None], 2)[0, 0]
    m_min = F.max_pool2d(torch.minimum(d_prev, d_next)[None, None], 2)[0, 0]  # True transient at t (rejects static noise!)
    t3_motion_s2 = torch.stack((m_mean, m_min), dim=0).to(torch.float16)

    pv = prev_prop_vol_s2 if prev_prop_vol_s2 is not None else next_prop_vol_s2
    nv = next_prop_vol_s2 if next_prop_vol_s2 is not None else prev_prop_vol_s2
    if pv is None:
        return None, None
    # 5x5 spatial max-pool at Stride-2 = +-4 cells = +-8 px full-res ballistic search cone per frame step!
    p_cone = F.max_pool2d(pv[1].float()[:, None], 5, 1, 2)[:, 0]  # (20, H/2, W/2)
    n_cone = F.max_pool2d(nv[1].float()[:, None], 5, 1, 2)[:, 0]
    t3_env_20 = (0.5 * (p_cone + n_cone)).unsqueeze(0).to(torch.float16)  # (1, 20, H/2, W/2)
    return t3_motion_s2, t3_env_20
