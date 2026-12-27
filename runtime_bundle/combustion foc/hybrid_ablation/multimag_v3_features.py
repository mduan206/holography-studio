"""Next-gen (v3) Multi-Mag feature pipeline:
1. Huge-particle-safe pixel-floored lowpass (`lp_mid >= 115 px`, `lp_broad >= 285 px`, 0.25/0.75 blend)
   + softened dark-block inpaint (`dark_thr = 12.0`, blend `8..18 DN`) to prevent center hollowing
   on 60-175 px particles across ALL magnifications.
2. Compact 2D-only disk cache (`bg2d_*.pt`, ~11 MB/anchor instead of 200 GB 3D volumes) storing
   static/pod (signed_fp16, rel_u8, bg_fp16) + training `neg_u8` (with exact dynamic `float(row["pitch"])`
   instead of legacy hardcoded 3.90625).
3. Fast on-the-fly GPU 3D Fresnel (160/80 adaptive planes) + CLEAN + Tenengrad computation during
   training & inference (~50 ms/sample on RTX 5090).
"""
from __future__ import annotations

import argparse
import csv
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.nn import functional as F

ABL_DIR = Path(__file__).resolve().parent
DEPTH_DIR = ABL_DIR.parents[1] / "depth reconstruction"
for p in (str(ABL_DIR), str(DEPTH_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from native_mask_v3 import physics_v3_native_mask  # noqa: E402
from overlap3d_v2.features import DEPTH_MM_V2, NUM_SLABS_V2, transfer_80  # noqa: E402
from pod_attention_inference import RIM, phase_per_mm  # noqa: E402
import seq12_background as BG  # noqa: E402
import seq12_features as SF  # noqa: E402

V3_FRAMES_CSV = Path(r"E:\Proc_data\合成全息图\multimag_v3_seq12_20261217\frames12_multimag_v3.csv")
V3_TEMP_ROOT = Path(r"E:\processing program\codexing temp file\multimag_v3_giant_deform_20261218")
BG2D_CACHE_DIR = V3_TEMP_ROOT / "bg2d_cache"
V3_FEAT_VERSION = "multimag_v3_feat_20261218"


@lru_cache(maxsize=6)
def transfer_160_v3(height: int, width: int, group: str, device_str: str, pitch_um: float) -> torch.Tensor:
    device = torch.device(device_str)
    z = torch.arange(0.3125, DEPTH_MM_V2, 0.625, device=device, dtype=torch.float32)
    phase = phase_per_mm(height, width, group, device, pitch_um=pitch_um)
    return torch.cos(z[:, None, None] * phase)


def _get_kernels_adaptive(height: int, width: int, group: str, device: torch.device, pitch_um: float) -> tuple[torch.Tensor, int]:
    p_round = float(round(pitch_um, 6))
    if pitch_um <= 4.5:
        return transfer_160_v3(height, width, group, str(device), p_round), 8
    return transfer_80(height, width, group, str(device), p_round), 4


@lru_cache(maxsize=4)
def _edge_kernels(device_str: str) -> tuple[torch.Tensor, torch.Tensor]:
    device = torch.device(device_str)
    gauss = torch.tensor(
        [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]], dtype=torch.float32, device=device
    ) / 16.0
    sobel_x = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32, device=device
    ) / 8.0
    sobel_y = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32, device=device
    ) / 8.0
    return gauss.view(1, 1, 3, 3), torch.stack((sobel_x, sobel_y), dim=0).view(2, 1, 3, 3)


@torch.no_grad()
def _inpaint_dark_soft_v3(img_t: torch.Tensor, dark_thr: float = 12.0) -> torch.Tensor:
    """Softer dark-block healing (8..18 DN blend) preserving dark opaque centers of huge particles."""
    illum = (img_t > dark_thr).float()
    if bool((illum > 0.5).all()) or not bool((illum > 0.5).any()):
        return img_t
    w_img = img_t * illum
    num33 = F.avg_pool2d(w_img[None, None], 33, 1, 16)[0, 0]
    den33 = F.avg_pool2d(illum[None, None], 33, 1, 16)[0, 0]
    num97 = F.avg_pool2d(w_img[None, None], 97, 1, 48)[0, 0]
    den97 = F.avg_pool2d(illum[None, None], 97, 1, 48)[0, 0]
    fill = torch.where(
        den33 > 0.05,
        num33 / den33.clamp_min(0.05),
        torch.where(den97 > 0.02, num97 / den97.clamp_min(0.02), img_t.mean()),
    )
    blend = ((img_t - 8.0) / 10.0).clamp(0.0, 1.0)
    return blend * img_t + (1.0 - blend) * fill


@torch.no_grad()
def _box_lowpass_px(img_t: torch.Tensor, k_px: int) -> torch.Tensor:
    H, W = img_t.shape
    k_px = max(3, int(k_px) | 1)
    if k_px <= 35:
        return F.avg_pool2d(img_t[None, None], k_px, 1, k_px // 2)[0, 0]
    ds = max(2, int(math.ceil(k_px / 31.0)))
    small = F.avg_pool2d(img_t[None, None], ds, stride=ds, ceil_mode=True)
    k_sub = max(3, int(round(k_px / ds)) | 1)
    lp_sub = F.avg_pool2d(small, k_sub, 1, k_sub // 2)
    return F.interpolate(lp_sub, size=(H, W), mode="bilinear", align_corners=False)[0, 0]


@torch.no_grad()
def _huge_safe_lowpass(img_t: torch.Tensor, pitch_um: float) -> torch.Tensor:
    """Pixel-floored dual lowpass (`>=115 px` & `>=285 px`) preventing huge-particle center hollowing."""
    k_mid = max(int(round(300.0 / pitch_um)), 115)
    k_broad = max(int(round(900.0 / pitch_um)), 285)
    return 0.25 * _box_lowpass_px(img_t, k_mid) + 0.75 * _box_lowpass_px(img_t, k_broad)


@torch.no_grad()
def _huge_safe_fine_px(img_t: torch.Tensor, pitch_um: float) -> torch.Tensor:
    k_fine = max(3, int(round(15.0 / pitch_um)) | 1)
    return _box_lowpass_px(img_t, k_fine)


@torch.no_grad()
def compute_tenengrad_20_s2(signal_hw: torch.Tensor, group: str, pitch_um: float, device: torch.device) -> torch.Tensor:
    h, w = signal_hw.shape
    sig = signal_hw.to(device=device, dtype=torch.float32)
    padded = F.pad(sig, (RIM, RIM, RIM, RIM))
    spectrum = torch.fft.rfft2(padded)
    kernels, pps = _get_kernels_adaptive(*padded.shape, group, device, pitch_um)
    gauss_k, sobel_xy = _edge_kernels(str(device))

    slab_grads = []
    chunk_sz = pps * 2
    for k_chunk in kernels.split(chunk_sz):
        planes = torch.fft.irfft2(spectrum * k_chunk, s=padded.shape)[:, RIM:-RIM, RIM:-RIM]
        p4 = planes.unsqueeze(1)
        blur4 = F.conv2d(F.pad(p4, (1, 1, 1, 1), mode="replicate"), gauss_k)
        gxy = F.conv2d(F.pad(blur4, (1, 1, 1, 1), mode="replicate"), sobel_xy)
        tg = torch.sqrt(gxy[:, 0].square() + gxy[:, 1].square() + 1e-8)
        slab_grads.append(F.max_pool2d(tg.reshape(2, pps, h, w).max(dim=1).values, 2))
    return torch.cat(slab_grads, dim=0)


@torch.no_grad()
def spatial_features_v3_gpu(
    image: np.ndarray,
    pitch_um: float,
    device: torch.device,
    group: str = "CF4",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Huge-safe spatial base `(5, H, W)` + Stride-2 20-slab raw volume `(4, 20, H/2, W/2)` with Tenengrad."""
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
    chunk_sz = pps * 2
    for k_chunk in kernels.split(chunk_sz):
        planes = torch.fft.irfft2(spectrum * k_chunk, s=padded.shape)[:, RIM:-RIM, RIM:-RIM]
        two_slabs = planes.reshape(2, pps, h, w)
        w_max, w_idx = two_slabs.max(dim=1)
        slab_peaks_s2.append(F.max_pool2d(w_max, 2))
        slab_idx_s2.append(F.avg_pool2d(w_idx.float() / float(max(1, pps - 1)) - 0.5, 2))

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
    return raw_base, raw_vol_s2


@torch.no_grad()
def propagation_residual_v3_gpu(
    image: np.ndarray,
    bg_t: torch.Tensor | None,
    reliability_t: torch.Tensor | None,
    group: str,
    pitch_um: float,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Huge-safe pixel-floored residual propagation + CLEAN + Tenengrad `(5, 20, H/2, W/2)`."""
    h, w = image.shape
    h2, w2 = h // 2, w // 2
    if bg_t is None or reliability_t is None or not bool((reliability_t > 0).any()):
        return (
            torch.zeros((5, NUM_SLABS_V2, h2, w2), dtype=torch.float16, device=device),
            torch.zeros((5, h2, w2), dtype=torch.float16, device=device),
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

    dark_slabs, bright_slabs, grad_slabs = [], [], []
    global_max = torch.full((h, w), -1e4, dtype=torch.float32, device=device)
    global_arg = torch.zeros((h, w), dtype=torch.int64, device=device)
    plane_sum = torch.zeros((h, w), dtype=torch.float32, device=device)
    plane_offset = 0

    for k_chunk in kernels.split(chunk_sz):
        planes = torch.fft.irfft2(spectrum * k_chunk, s=padded.shape)[:, RIM:-RIM, RIM:-RIM]
        pos_p = torch.clamp(planes, min=0.0)
        neg_p = torch.clamp(-planes, min=0.0)

        dark_slabs.append(F.max_pool2d(pos_p.reshape(2, pps, h, w).max(dim=1).values, 2))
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
    return prop_vol_s2, prop_2d_s2


def _pack_arm_2d(arm_dict: dict) -> dict:
    """Compress 12-frame 2D arm tensors from ~12 MB down to ~5 MB without precision loss."""
    r4 = arm_dict["res4"]  # (4, H, W) fp16: [neg, pos, rel, avail]
    signed_fp16 = (r4[1].float() - r4[0].float()).to(torch.float16).cpu().contiguous()
    rel_u8 = torch.round(r4[2].float().clamp(0.0, 1.0) * 255.0).to(torch.uint8).cpu().contiguous()
    bg_fp16 = torch.as_tensor(arm_dict["bg"], dtype=torch.float16).cpu().contiguous()
    return {"signed": signed_fp16, "rel_u8": rel_u8, "bg": bg_fp16}


def _unpack_arm_2d(packed: dict, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    signed = packed["signed"].to(device=device, dtype=torch.float16)
    rel = (packed["rel_u8"].to(device=device, dtype=torch.float32) / 255.0).to(torch.float16)
    neg = torch.clamp(-signed, min=0.0)
    pos = torch.clamp(signed, min=0.0)
    avail = (packed["rel_u8"].to(device=device) > 0).to(torch.float16)
    res4 = torch.stack((neg, pos, rel, avail), dim=0)
    bg_t = packed["bg"].to(device=device, dtype=torch.float16)
    return res4, bg_t, rel


def bg2d_key(clip_rows: List[dict], target_offset: int) -> str:
    payload = dict(
        version=V3_FEAT_VERSION,
        observed=[r["observed_sha256"] for r in clip_rows],
        target_offset=int(target_offset),
        pitch=round(float(clip_rows[0]["pitch"]), 6),
        mag=round(float(clip_rows[0]["magnification"]), 4),
    )
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:24]


def _compute_neg_weight_u8(trow: dict, clip_rows: List[dict], device: torch.device) -> np.ndarray:
    grp = trow["optical_group"]
    if grp in ("CF2", "CF3"):
        w = SF.v31_neg_weight(trow, compute=True, device=device)
        return np.ascontiguousarray(w, dtype=np.uint8)
    raw_frames = [
        BG._read_gray(r["raw_id"]).astype(np.float32)
        for r in sorted(clip_rows, key=lambda x: int(x["offset"]))
    ]
    bg_t = torch.as_tensor(np.median(np.stack(raw_frames, axis=0), axis=0), dtype=torch.float32, device=device)
    raw_t = raw_frames[int(trow["offset"])]
    # Exact dynamic pitch (fixes legacy hardcoded 3.90625 on M_RAND & CF4 jitter!)
    pitch_val = float(trow["pitch"])
    w_u8 = physics_v3_native_mask(raw_t, bg_t, group="CF4", pitch_um=pitch_val, device=device)
    return np.ascontiguousarray(w_u8, dtype=np.uint8)


@torch.no_grad()
def build_or_load_bg2d(
    clip_rows: List[dict],
    target_offset: int,
    *,
    device: torch.device,
    cache_dir: Optional[Path] = BG2D_CACHE_DIR,
    protection_cache: Optional[dict] = None,
    include_neg_weight: bool = True,
) -> Tuple[dict, bool]:
    rows = sorted(clip_rows, key=lambda r: int(r["offset"]))
    by_off = {int(r["offset"]): r for r in rows}
    trow = by_off[target_offset]
    key = bg2d_key(rows, target_offset)

    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cpath = cache_dir / f"bg2d_{key}.pt"
        if cpath.is_file():
            return torch.load(cpath, map_location="cpu", weights_only=False), False

    cfg = BG.BGConfig()
    bg = BG.background_for_clip_rows(rows, target_offset, cfg=cfg, device=device, protection_cache=protection_cache)
    payload = {
        "version": V3_FEAT_VERSION,
        "static": _pack_arm_2d(bg["static"]),
        "pod": _pack_arm_2d(bg["pod"]),
        "neg_u8": torch.from_numpy(_compute_neg_weight_u8(trow, rows, device)) if include_neg_weight else None,
    }
    if cache_dir is not None:
        cpath = cache_dir / f"bg2d_{key}.pt"
        tmp = cpath.with_suffix(".pt.tmp")
        torch.save(payload, tmp)
        tmp.replace(cpath)
    return payload, True


@torch.no_grad()
def compute_v3_sample_gpu(
    trow: dict,
    clip_rows: List[dict],
    *,
    device: torch.device,
    cache_dir: Optional[Path] = BG2D_CACHE_DIR,
    protection_cache: Optional[dict] = None,
    include_neg_weight: bool = True,
) -> Tuple[dict, Optional[np.ndarray], np.ndarray, bool]:
    """Build complete v3 GPU inputs on-the-fly from compact 2D `bg2d` cache + raw image."""
    target_offset = int(trow["offset"])
    pitch = float(trow["pitch"])
    group = trow["optical_group"]
    raw_img = BG._read_gray(trow["observed_path"])

    bg2d, newly_built = build_or_load_bg2d(
        clip_rows, target_offset,
        device=device, cache_dir=cache_dir,
        protection_cache=protection_cache, include_neg_weight=include_neg_weight,
    )
    raw_base, raw_vol_s2 = spatial_features_v3_gpu(raw_img, pitch, device, group=group)

    arms = {}
    for arm in ("static", "pod"):
        res4, bg_t, rel_t = _unpack_arm_2d(bg2d[arm], device)
        pv, p2d = propagation_residual_v3_gpu(raw_img, bg_t, rel_t, group, pitch, device)
        arms[arm] = {"res4": res4, "prop_vol_s2": pv, "prop_2d_s2": p2d}

    neg_u8 = bg2d["neg_u8"].numpy() if (bg2d.get("neg_u8") is not None) else None
    payload = {"raw_base": raw_base, "raw_vol_s2": raw_vol_s2, "static": arms["static"], "pod": arms["pod"]}
    return payload, neg_u8, raw_img, newly_built


def build_all_bg2d_cache(frames_csv: Path = V3_FRAMES_CSV, cache_dir: Path = BG2D_CACHE_DIR, splits: tuple[str, ...] = ("train", "val", "test")) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_rows = list(csv.DictReader(frames_csv.open(encoding="utf-8-sig")))
    clips: Dict[str, List[dict]] = {}
    for r in all_rows:
        clips.setdefault(r["clip_id"], []).append(r)

    anchors = [r for r in all_rows if r["role"] == "target_anchor" and r["split"] in splits]
    anchors.sort(key=lambda r: (r["split"], r["optical_group"], r["clip_id"], int(r["offset"])))
    print(f"Building compact bg2d cache for {len(anchors)} anchors -> {cache_dir}", flush=True)

    pc: dict = {}
    built = 0
    reused = 0
    t0 = time.perf_counter()
    for i, r in enumerate(anchors, 1):
        _, new_b = build_or_load_bg2d(
            clips[r["clip_id"]], int(r["offset"]),
            device=device, cache_dir=cache_dir, protection_cache=pc,
            include_neg_weight=(r["split"] == "train"),
        )
        if new_b:
            built += 1
        else:
            reused += 1
        if i % 100 == 0 or i == len(anchors):
            print(f"  [{i:4d}/{len(anchors)}] built={built} reused={reused} elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    files = list(cache_dir.glob("bg2d_*.pt"))
    total_gb = sum(f.stat().st_size for f in files) / (1024 ** 3)
    print(f"Done bg2d cache: {len(files)} files, {total_gb:.2f} GB -> {cache_dir}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-bg-cache", action="store_true")
    ap.add_argument("--frames-csv", type=Path, default=V3_FRAMES_CSV)
    ap.add_argument("--cache-dir", type=Path, default=BG2D_CACHE_DIR)
    ap.add_argument("--splits", type=str, default="train,val,test")
    args = ap.parse_args()
    if args.build_bg_cache:
        build_all_bg2d_cache(args.frames_csv, args.cache_dir, tuple(s.strip() for s in args.splits.split(",") if s.strip()))
