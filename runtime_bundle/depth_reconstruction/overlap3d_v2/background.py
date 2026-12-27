"""Frozen protected SVD6 background and residual fitter (2026-12-10)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from a2_support import svd6fit as fit, svd6ica1 as svd

@lru_cache(maxsize=4)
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


@lru_cache(maxsize=4)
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
