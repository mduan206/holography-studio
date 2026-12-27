"""Physics-guided v3.1 native particle ignore mask and GPU-accelerated hole-free SVD6 residuals."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
BACKGROUND_LIB = ROOT / "codexing file/refocus_cf23_svd6_ica1_20261208/changed_files/scripts"
if str(BACKGROUND_LIB) not in sys.path:
    sys.path.insert(0, str(BACKGROUND_LIB))
if str(ROOT / "depth reconstruction") not in sys.path:
    sys.path.insert(0, str(ROOT / "depth reconstruction"))

from pod_attention_inference import RIM
from pod_temporal import transfer
import svd6fit as fit
import svd6ica1 as svd


@lru_cache(maxsize=220)
def holefree_basis(references: tuple[str, ...], shape: tuple[int, int], mode: str = "svd6"):
    """Fit SVD6 window basis and heal zero-support black holes in `mean` via temporal median `common`."""
    settings = svd.FitConfig(alpha=0.5, iterations=2, use_teacher=False)
    if mode == "svd6":
        settings.residual_rank = 0
    state = fit.fit_window([Path(p) for p in references], np.zeros(shape, bool), settings)
    if state["phi"] is not None and (not state["ica"]["converged"] or state["ica"]["rank"] < 2):
        state["phi"] = None
    support = state["valid"].mean(axis=0, dtype=np.float32)
    common = state["common"].astype(np.float32)
    mean = state["mean"].astype(np.float32)
    # In svd6fit.py, pixels with 0 valid frames (static_core or >=250 bright interference fringes)
    # had cnt=0 -> mean=0.0 (-250 DN black holes). Smoothly healing low-support pixels with the
    # 24-frame temporal median `common` removes black holes and cancels static window dust cleanly.
    alpha = np.clip(support / 0.25, 0.0, 1.0)
    healed_mean = (alpha * mean + (1.0 - alpha) * common).astype(np.float32)
    modes = (state["modes"].reshape(-1, *shape).astype(np.float32)) * alpha[None]
    phi = state["phi"].astype(np.float32) * alpha if state["phi"] is not None else None
    return healed_mean, modes, phi, common, support, float(state["sigma"])


@lru_cache(maxsize=24)
def _gpu_window_tensors(references: tuple[str, ...], shape: tuple[int, int], mode: str, device_str: str):
    """Device-resident LRU cache of SVD6 basis tensors to avoid 7xHxW CPU->GPU copies every frame."""
    device = torch.device(device_str)
    mean, modes, phi, _, support, sigma = holefree_basis(references, shape, mode)
    mean_t = torch.as_tensor(mean, dtype=torch.float32, device=device)
    modes_t = torch.as_tensor(modes, dtype=torch.float32, device=device)
    ones = torch.ones((1, *shape), dtype=torch.float32, device=device)
    source = torch.cat((ones, modes_t), dim=0)
    sup_t = torch.as_tensor(support, dtype=torch.float32, device=device)
    phi_t = torch.as_tensor(phi, dtype=torch.float32, device=device) if phi is not None else None
    return mean_t, source, phi_t, sup_t, sigma


@torch.no_grad()
def fit_clean_residual_gpu(
    image: np.ndarray,
    references: tuple[str, ...],
    device: torch.device,
    mode: str = "svd6",
) -> tuple[torch.Tensor | None, torch.Tensor | None, str]:
    """Fit protected hole-free SVD6 background purely on GPU.

    Returns:
        residual_4ch: float16 tensor (4, H, W) [neg_res, pos_res, reliability, availability] on `device`
        bg_t: float32 tensor (H, W) on `device`
        status: 'svd6', 'svd6_ica1', or 'raw_fallback'
    """
    if len(references) < 9:
        return None, None, "raw_fallback"
    mean_t, source, phi_t, sup_t, sigma = _gpu_window_tensors(references, image.shape, mode, str(device))
    img_t = torch.as_tensor(image, dtype=torch.float32, device=device)
    ri = img_t - mean_t

    blur_ri = F.avg_pool2d(F.avg_pool2d(ri.abs()[None, None], 9, 1, 4), 9, 1, 4)[0, 0]
    compact = torch.clamp(ri.abs() - blur_ri, min=0.0)
    shield = F.max_pool2d((compact > max(4.0, 3.0 * sigma))[None, None].float(), 11, 1, 5)[0, 0] > 0

    # Allow up to 254 DN (exclude only hard 255 clipping and <=3 dead dark regions)
    valid = (img_t > 4.0) & (img_t < 254.5) & (sup_t >= 0.15) & (~shield)
    valid[:6, :] = False
    valid[-6:, :] = False
    valid[:, :6] = False
    valid[:, -6:] = False

    probe = valid[::4, ::4]
    stride = 4
    if int(probe.sum()) < 200:
        probe = valid[::2, ::2]
        stride = 2

    if int(probe.sum()) >= 120:
        predictor = source[:, ::stride, ::stride][:, probe].T
        observation = ri[::stride, ::stride][probe]
        weight = torch.ones_like(observation)
        penalty = torch.eye(predictor.shape[1], device=device) * 1e-4
        for _ in range(3):
            lhs = predictor.T @ (predictor * weight[:, None]) + penalty
            rhs = predictor.T @ (observation * weight)
            coeff = torch.linalg.solve(lhs, rhs)
            res = observation - predictor @ coeff
            cutoff = 4.685 * (res.abs().median() * 1.4826).clamp_min(0.7)
            weight = torch.clamp(1.0 - (res / cutoff).square(), min=0.0).square()
        bg_t = mean_t + torch.einsum("i,ihw->hw", coeff, source)
        status = "svd6"
        if phi_t is not None:
            a = phi_t[::stride, ::stride][probe]
            r = (img_t - bg_t)[::stride, ::stride][probe]
            denom_ica = torch.clamp((weight * a * a).sum(), min=1e-6)
            bg_t = bg_t + phi_t * (0.5 * (weight * a * r).sum() / denom_ica)
            status = "svd6_ica1"
    else:
        valid_any = (img_t > 4.0) & (img_t < 254.5)
        if int(valid_any.sum()) < 100:
            return None, None, "raw_fallback"
        offset = (img_t - mean_t)[valid_any].median()
        bg_t = mean_t + offset
        status = "svd6"

    bg_t = torch.clamp(bg_t, 0.0, 255.0)
    # Reliability remains smoothly active on healed bright interference regions, zero only at clipped pixels
    reliability = torch.clamp((sup_t + 0.25) / 0.95, 0.35, 1.0)
    reliability = torch.where((img_t <= 3.0) | (img_t >= 255.0), torch.zeros_like(reliability), reliability)
    if not bool((reliability > 0).any()):
        return None, None, "raw_fallback"

    denom = torch.clamp(bg_t - 20.0, min=12.0)
    signed = torch.where(reliability > 0, (img_t - bg_t) / denom, torch.zeros_like(img_t))
    neg_res = torch.clamp(-signed, min=0.0)
    pos_res = torch.clamp(signed, min=0.0)
    avail = (reliability > 0).float()
    channels = torch.stack((neg_res, pos_res, reliability, avail), dim=0).to(torch.float16)
    return channels, bg_t, status


@torch.no_grad()
def propagation_residual_features(
    image: np.ndarray,
    bg_t: torch.Tensor | None,
    reliability_t: torch.Tensor | None,
    group: str,
    pitch_um: float,
    device: torch.device,
) -> torch.Tensor:
    """Compute 10-channel Stride-4 Fresnel propagation-domain dark-core residual features (Step 2).

    Channels (10, H/4, W/4):
    - 0..7: Max dark-core focal contrast pooled over 8 depth slabs (each 5 planes = 12.5 mm, covering 0..100 mm)
    - 8:    Full-volume Axial Focus Gain (max_z - 0.55 * mean_z) pooled to Stride 4
    - 9:    Normalized winning depth plane index (argmax_z / 39.0 - 0.5) avg-pooled to Stride 4
    """
    h, w = image.shape
    if bg_t is None or reliability_t is None or not bool((reliability_t > 0).any()):
        return torch.zeros((10, h // 4, w // 4), dtype=torch.float16, device=device)

    img_t = torch.as_tensor(image, dtype=torch.float32, device=device)
    rel_mask = (reliability_t.float() > 0).float()
    denom = torch.clamp(bg_t - 20.0, min=16.0)
    pert = (((bg_t - img_t) / denom) * rel_mask).clamp(-0.85, 0.95)
    broad = F.avg_pool2d(F.avg_pool2d(pert[None, None], 25, 1, 12), 25, 1, 12)[0, 0]
    signal = (pert - broad) * rel_mask

    padded = F.pad(signal, (RIM, RIM, RIM, RIM))
    spectrum = torch.fft.rfft2(padded)

    slab_peaks = []
    global_max = torch.full((h, w), -1e4, dtype=torch.float32, device=device)
    global_arg = torch.zeros((h, w), dtype=torch.float32, device=device)
    plane_sum = torch.zeros((h, w), dtype=torch.float32, device=device)
    plane_offset = 0

    # 40 planes split into 8 depth slabs of 5 planes (12.5 mm per slab; slab 2 & 3 cover 25-50 mm!)
    for kernels in transfer(*padded.shape, group, device, pitch_um=pitch_um).split(5):
        planes = torch.fft.irfft2(spectrum * kernels, s=padded.shape)[:, RIM:-RIM, RIM:-RIM]
        pos_planes = torch.clamp(planes, min=0.0)
        slab_max, slab_idx = pos_planes.max(dim=0)
        slab_peaks.append(F.max_pool2d(slab_max[None, None], 4)[0, 0])
        plane_sum = plane_sum + pos_planes.sum(dim=0)

        better = slab_max > global_max
        global_max = torch.where(better, slab_max, global_max)
        global_arg = torch.where(better, (plane_offset + slab_idx).float(), global_arg)
        plane_offset += planes.shape[0]

    plane_mean = plane_sum / max(1, plane_offset)
    axial_gain = F.max_pool2d(torch.clamp(global_max - 0.55 * plane_mean, min=0.0)[None, None], 4)[0, 0]
    norm_depth = F.avg_pool2d((global_arg / 39.0 - 0.5)[None, None], 4)[0, 0]
    return torch.stack((*slab_peaks, axial_gain, norm_depth), dim=0).to(torch.float16)


@torch.no_grad()
def propagation_residual_10slab_peeled(
    image: np.ndarray,
    bg_t: torch.Tensor | None,
    reliability_t: torch.Tensor | None,
    group: str,
    pitch_um: float,
    device: torch.device,
    *,
    with_peeling: bool = True,
) -> torch.Tensor:
    """Compute 14-channel Stride-4 10-slab Fresnel propagation residual + CLEAN strong-halo wavefield peeling.

    Channels (14, H/4, W/4):
    - 0..9:  Max dark-core focal contrast pooled over 10 depth slabs (4 planes = 10 mm each, 0..100 mm),
             1-to-1 aligned with the 10 depth slabs of `spatial_features` and the 10-slab 3D output head!
    - 10:    Full-volume Axial Focus Gain (max_z - 0.55 * mean_z) pooled to Stride 4
    - 11:    Normalized winning depth plane index (argmax_z / 39.0 - 0.5) avg-pooled to Stride 4
    - 12:    CLEAN Halo-Peeled Axial Focus Gain (after forward-projecting & subtracting dominant strong particle halos)
    - 13:    Halo-Unmasked Hidden Particle Gain: clamp(peeled_max - 0.88 * unpeeled_max, min=0) pooled to Stride 4
    """
    h, w = image.shape
    if bg_t is None or reliability_t is None or not bool((reliability_t > 0).any()):
        return torch.zeros((14, h // 4, w // 4), dtype=torch.float16, device=device)

    img_t = torch.as_tensor(image, dtype=torch.float32, device=device)
    rel_mask = (reliability_t.float() > 0).float()
    denom = torch.clamp(bg_t - 20.0, min=16.0)
    pert = (((bg_t - img_t) / denom) * rel_mask).clamp(-0.85, 0.95)
    broad = F.avg_pool2d(F.avg_pool2d(pert[None, None], 25, 1, 12), 25, 1, 12)[0, 0]
    signal = (pert - broad) * rel_mask

    padded = F.pad(signal, (RIM, RIM, RIM, RIM))
    spectrum = torch.fft.rfft2(padded)
    all_kernels = transfer(*padded.shape, group, device, pitch_um=pitch_um)  # (40, H_pad, W_rfft)

    slab_peaks = []
    global_max = torch.full((h, w), -1e4, dtype=torch.float32, device=device)
    global_arg = torch.zeros((h, w), dtype=torch.int64, device=device)
    plane_sum = torch.zeros((h, w), dtype=torch.float32, device=device)
    plane_offset = 0

    # 40 planes split into 10 slabs of 4 planes (10 mm per slab, matching spatial_features)
    for kernels in all_kernels.split(4):
        planes = torch.fft.irfft2(spectrum * kernels, s=padded.shape)[:, RIM:-RIM, RIM:-RIM]
        pos_planes = torch.clamp(planes, min=0.0)
        slab_max, slab_idx = pos_planes.max(dim=0)
        slab_peaks.append(F.max_pool2d(slab_max[None, None], 4)[0, 0])
        plane_sum = plane_sum + pos_planes.sum(dim=0)

        better = slab_max > global_max
        global_max = torch.where(better, slab_max, global_max)
        global_arg = torch.where(better, plane_offset + slab_idx, global_arg)
        plane_offset += planes.shape[0]

    plane_mean = plane_sum / max(1, plane_offset)
    axial_gain_full = torch.clamp(global_max - 0.55 * plane_mean, min=0.0)
    axial_gain = F.max_pool2d(axial_gain_full[None, None], 4)[0, 0]
    norm_depth = F.avg_pool2d((global_arg.float() / 39.0 - 0.5)[None, None], 4)[0, 0]

    if not with_peeling:
        z_pad = torch.zeros_like(axial_gain)
        return torch.stack((*slab_peaks, axial_gain, norm_depth, z_pad, z_pad), dim=0).to(torch.float16)

    # Physical CLEAN Strong-Core Wavefield Peeling:
    # Identify dominant foreground particle cores that cast obscuring Fresnel rings over neighboring weak particles
    valid_vals = axial_gain_full[rel_mask > 0]
    med = valid_vals.median() if valid_vals.numel() > 100 else axial_gain_full.new_zeros(())
    mad = (valid_vals - med).abs().median().clamp_min(1e-4) * 1.4826 if valid_vals.numel() > 100 else axial_gain_full.new_tensor(0.02)
    strong_thr = torch.clamp(med + 7.0 * mad, min=0.18)

    is_local_peak = axial_gain_full == F.max_pool2d(axial_gain_full[None, None], 7, 1, 3)[0, 0]
    strong_seeds = is_local_peak & (axial_gain_full >= strong_thr)

    if not bool(strong_seeds.any()):
        return torch.stack((*slab_peaks, axial_gain, norm_depth, axial_gain, torch.zeros_like(axial_gain)), dim=0).to(torch.float16)

    # Group strong cores into 8 coarse depth shells (5 planes = 12.5 mm per shell) for fast batched wavefield synthesis
    strong_region = F.max_pool2d(strong_seeds[None, None].float(), 5, 1, 2)[0, 0] > 0
    core_amp = torch.where(strong_region, global_max, torch.zeros_like(global_max))
    core_shell = global_arg // 5  # 0..7

    active_shells = torch.unique(core_shell[strong_seeds]).tolist()
    shell_cores = []
    shell_kernels = []
    for sh in active_shells:
        sh_int = int(sh)
        mask_sh = strong_region & (core_shell == sh_int)
        if bool(mask_sh.any()):
            c_pad = F.pad(torch.where(mask_sh, core_amp, torch.zeros_like(core_amp)), (RIM, RIM, RIM, RIM))
            shell_cores.append(c_pad)
            # Representative transfer kernel at middle plane of shell (sh*5 + 2)
            shell_kernels.append(all_kernels[min(39, sh_int * 5 + 2)])

    if not shell_cores:
        return torch.stack((*slab_peaks, axial_gain, norm_depth, axial_gain, torch.zeros_like(axial_gain)), dim=0).to(torch.float16)

    cores_stack = torch.stack(shell_cores, dim=0)
    kern_stack = torch.stack(shell_kernels, dim=0)
    # Synthesize camera-plane Fresnel halo of dominant strong cores and peel it from `signal`
    halo_est = torch.fft.irfft2(torch.fft.rfft2(cores_stack) * kern_stack, s=padded.shape)[:, RIM:-RIM, RIM:-RIM].sum(dim=0)
    # Zero out the immediate 5x5 core centers themselves during subtraction so strong particles aren't erased,
    # ONLY peeling their wide out-of-core diffraction rings!
    ring_only_mask = (~strong_region).float() * rel_mask
    peeled_signal = signal - (0.65 * halo_est * ring_only_mask).clamp(-0.5, 0.5)

    p_pad = F.pad(peeled_signal, (RIM, RIM, RIM, RIM))
    p_spec = torch.fft.rfft2(p_pad)
    peeled_max = torch.zeros((h, w), dtype=torch.float32, device=device)
    peeled_sum = torch.zeros((h, w), dtype=torch.float32, device=device)
    for kernels in all_kernels.split(8):
        p_planes = torch.clamp(torch.fft.irfft2(p_spec * kernels, s=p_pad.shape)[:, RIM:-RIM, RIM:-RIM], min=0.0)
        peeled_max = torch.maximum(peeled_max, p_planes.amax(dim=0))
        peeled_sum = peeled_sum + p_planes.sum(dim=0)

    peeled_gain_full = torch.clamp(peeled_max - 0.55 * (peeled_sum / 40.0), min=0.0)
    peeled_gain = F.max_pool2d(peeled_gain_full[None, None], 4)[0, 0]
    unmasked_diff = F.max_pool2d(torch.clamp(peeled_gain_full - 0.88 * axial_gain_full, min=0.0)[None, None], 4)[0, 0]
    return torch.stack((*slab_peaks, axial_gain, norm_depth, peeled_gain, unmasked_diff), dim=0).to(torch.float16)


def _dilated_directional_annulus_max(field: torch.Tensor, radius: int, ksize: int) -> torch.Tensor:
    smoothed = F.avg_pool2d(field, ksize, stride=1, padding=ksize // 2)
    env_k = 3 if radius <= 7 else 5
    envelope = F.max_pool2d(smoothed, env_k, stride=1, padding=env_k // 2)
    pad = radius
    padded = F.pad(envelope, (pad, pad, pad, pad), mode="replicate")
    h, w = envelope.shape[-2:]
    d = max(1, round(radius * 0.7071))
    h2 = max(1, round(radius * 0.9239))
    s2 = max(1, round(radius * 0.3827))

    offsets = ((0, radius), (radius, 0), (d, d), (d, -d), (s2, h2), (h2, s2), (h2, -s2), (s2, -h2))
    best = None
    for dy, dx in offsets:
        pair = 0.5 * (
            padded[..., pad + dy:pad + dy + h, pad + dx:pad + dx + w]
            + padded[..., pad - dy:pad - dy + h, pad - dx:pad - dx + w]
        )
        best = pair if best is None else torch.maximum(best, pair)
    return best


def _structure_isotropy(field: torch.Tensor, win_k: int) -> torch.Tensor:
    kx = torch.tensor([[[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]], device=field.device)[None] / 8.0
    ky = kx.transpose(-1, -2)
    f_pad = F.pad(field, (1, 1, 1, 1), mode="replicate")
    gx = F.conv2d(f_pad, kx)
    gy = F.conv2d(f_pad, ky)

    pad = win_k // 2
    jxx = F.avg_pool2d(gx * gx, win_k, stride=1, padding=pad)
    jyy = F.avg_pool2d(gy * gy, win_k, stride=1, padding=pad)
    jxy = F.avg_pool2d(gx * gy, win_k, stride=1, padding=pad)

    trace = jxx + jyy
    det = torch.clamp(jxx * jyy - jxy * jxy, min=0.0)
    return (4.0 * det / (trace * trace + 1e-6)).clamp(0.0, 1.0)


@torch.no_grad()
def physics_v3_native_mask(
    raw_gray: np.ndarray,
    bg_t: torch.Tensor | None,
    group: str,
    pitch_um: float,
    device: torch.device,
    *,
    hard_cfar: float = 4.2,
    soft_cfar: float = 3.1,
    min_prom: float = 0.026,
    min_isotropy: float = 0.42,
) -> np.ndarray:
    """Compute v3.1 negative loss validity weight map in {0.0, 0.2, 1.0} (stored as uint8 0..255).

    - 0   (weight 0.0): High-confidence moving native combustion particle core (exempt from negative loss)
    - 51  (weight 0.2): Marginal compact focusing candidate ring (soft down-weighted negative loss)
    - 255 (weight 1.0): True background, static window dust, burner rim, and 1D flame streaks/plumes
    """
    h, w = raw_gray.shape
    raw_f = torch.as_tensor(raw_gray, dtype=torch.float32, device=device)

    # Macroscopic propellant slab guard (>35 px thick dark solid via morphological opening)
    smooth_raw = F.avg_pool2d(raw_f[None, None], 5, stride=1, padding=2)
    raw_dark = (smooth_raw < 32.0).float()
    eroded_dark = 1.0 - F.max_pool2d(1.0 - raw_dark, 35, stride=1, padding=17)
    dark_guard = F.max_pool2d(eroded_dark, 55, stride=1, padding=27)[0, 0] > 0

    if bg_t is not None:
        denom = torch.clamp(bg_t - 20.0, min=18.0)
        pert = (bg_t - raw_f) / denom
    else:
        low = F.avg_pool2d(F.avg_pool2d(raw_f[None, None], 21, 1, 10), 21, 1, 10)[0, 0]
        pert = (low - raw_f) / torch.clamp(low - 20.0, min=18.0)

    cam_iso = _structure_isotropy(F.avg_pool2d(pert[None, None], 5, 1, 2), win_k=21)[0, 0]
    plume_1d = (pert > 0.12) & (cam_iso < 0.22)

    pert = pert.clamp(-0.85, 0.95)
    broad = F.avg_pool2d(F.avg_pool2d(pert[None, None], 25, 1, 12), 25, 1, 12)[0, 0]
    signal = pert - broad

    valid_zone = ~(dark_guard | plume_1d)
    valid_zone[:8, :] = False
    valid_zone[-8:, :] = False
    valid_zone[:, :8] = False
    valid_zone[:, -8:] = False

    if int(valid_zone.sum()) < 400:
        return np.full((h, w), 255, dtype=np.uint8)

    padded = F.pad(signal, (RIM, RIM, RIM, RIM))
    spectrum = torch.fft.rfft2(padded)
    plane_max = torch.clamp(signal, min=0.0)
    plane_sum = plane_max.clone()
    n_planes = 1
    for kernels in transfer(*padded.shape, group, device, pitch_um=pitch_um).split(8):
        planes = torch.fft.irfft2(spectrum * kernels, s=padded.shape)[:, RIM:-RIM, RIM:-RIM]
        pos_planes = torch.clamp(planes, min=0.0)
        plane_max = torch.maximum(plane_max, pos_planes.amax(dim=0))
        plane_sum = plane_sum + pos_planes.sum(dim=0)
        n_planes += planes.shape[0]

    focal = torch.clamp(plane_max - 0.55 * (plane_sum / n_planes), min=0.0)
    f4 = focal[None, None]

    scales = (
        (3, 5, 11, 7, 3),
        (5, 8, 16, 11, 4),
        (9, 14, 24, 17, 6),
    )

    hard_mask = torch.zeros((h, w), dtype=torch.bool, device=device)
    soft_mask = torch.zeros((h, w), dtype=torch.bool, device=device)

    for core_k, near_r, far_r, iso_w, dil_r in scales:
        core = F.avg_pool2d(f4, core_k, stride=1, padding=core_k // 2)
        dir_near = _dilated_directional_annulus_max(f4, radius=near_r, ksize=core_k)
        dir_far = _dilated_directional_annulus_max(f4, radius=far_r, ksize=max(5, core_k))
        prom = torch.clamp(core - torch.maximum(dir_near, dir_far), min=0.0)[0, 0]

        iso_q = _structure_isotropy(f4, win_k=iso_w)[0, 0]
        shape_gate = torch.clamp((iso_q - 0.20) / (min_isotropy - 0.20), 0.0, 1.0)
        gated_prom = prom * shape_gate

        vals = gated_prom[valid_zone]
        med = vals.median()
        global_mad = (vals - med).abs().median().clamp_min(1e-4) * 1.4826

        p2 = prom[None, None].square()
        outer_e = F.avg_pool2d(p2, 31, stride=1, padding=15) * (31 * 31)
        inner_e = F.avg_pool2d(p2, 11, stride=1, padding=5) * (11 * 11)
        local_rms = torch.sqrt(torch.clamp((outer_e - inner_e) / (31 * 31 - 11 * 11), min=1e-8))[0, 0]

        noise_floor = torch.maximum(global_mad, 0.75 * local_rms)
        cfar_snr = (gated_prom - med) / noise_floor

        nms_k = max(5, core_k + 2)
        is_peak = gated_prom == F.max_pool2d(gated_prom[None, None], nms_k, stride=1, padding=nms_k // 2)[0, 0]

        hard_hits = is_peak & valid_zone & (iso_q >= min_isotropy) & (gated_prom >= min_prom) & (cfar_snr >= hard_cfar)
        soft_hits = is_peak & valid_zone & (iso_q >= 0.34) & (gated_prom >= 0.72 * min_prom) & (cfar_snr >= soft_cfar)

        dil_k = 2 * dil_r + 1
        if hard_hits.any():
            hard_mask |= F.max_pool2d(hard_hits[None, None].float(), dil_k, stride=1, padding=dil_r)[0, 0] > 0
        if soft_hits.any():
            soft_mask |= F.max_pool2d(soft_hits[None, None].float(), dil_k, stride=1, padding=dil_r)[0, 0] > 0

    out_u8 = torch.full((h, w), 255, dtype=torch.uint8, device=device)
    out_u8 = torch.where(soft_mask, torch.full_like(out_u8, 51), out_u8)
    out_u8 = torch.where(hard_mask, torch.zeros_like(out_u8), out_u8)
    return out_u8.cpu().numpy()
