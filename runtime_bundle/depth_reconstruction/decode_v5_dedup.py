"""ALGO-007: Clean 3D Decoder (`decode_overlap3d_v2_clean` + `decode_phys_v5_dedup`).

Fixes Problem C (Layers 1 & 2) with zero weight modification:
  - Fix C1a (`enable_p3_large_shield`): Blocks Pass-3 needle-Gaussian (`sigma=1.3 px`) shoulder
    peeling inside the broad peak footprint of large Pass-1 particles (`d1_px >= 12 px`, `v1 >= 0.24`),
    stopping the ring of fake `sc=0.72-0.78` duplicates 3.7-3.8 px around large particle cores.
  - Fix C1b (`enable_plateau_dedup`): Explicit `bfloat16` quantization plateau tie-break merging
    adjacent candidates within `d_xy <= 2.35 px AND |dz| <= 7.5 mm AND |score_i - score_j| <= 0.015`
    without hurting genuine close microburst pairs.
  - Fix C2 (`enable_halo_v2`): All-magnification scale-aware `halo_dedup_v2`:
      * Removes `if pitch_um > 5.0: return cands` CF2/CF3 disable switch.
      * Lowers anchor threshold `thr_hi: 0.65 -> 0.25`.
      * Uses exact `floor(x/2)` `scale_20` lookup capped at `min(120.0, 500.0 / pitch_um)`.
      * Differentiates interior duplicates vs halo/rim duplicates vs small-particle tight NMS.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch.nn import functional as F

from overlap3d_v2.features import NUM_SLABS_V2, SLAB_MM_V2
from overlap3d_v2.model import _gaussian_peel_psf


def _phys_d_cap(pitch_um: float) -> float:
    return float(min(120.0, 500.0 / max(float(pitch_um), 1.0)))


def _lookup_scale_floor(
    scale_20: Optional[torch.Tensor],
    x_px: np.ndarray,
    y_px: np.ndarray,
    z_mm: np.ndarray,
    *,
    pitch_um: float,
    z_min_mm: float,
    z_max_mm: float,
    fallback_px: float = 12.0,
) -> np.ndarray:
    n = len(x_px)
    if n == 0:
        return np.empty(0, dtype=np.float32)
    if scale_20 is None:
        return np.full(n, float(fallback_px), dtype=np.float32)
    if scale_20.ndim == 5:
        sv = scale_20[0, 0].float()
    elif scale_20.ndim == 4:
        sv = scale_20[0].float()
    else:
        sv = scale_20.float()
    ns, sh, sw = sv.shape
    slab_mm = max((float(z_max_mm) - float(z_min_mm)) / max(ns, 1), 1e-3)
    ik = np.clip(np.floor((z_mm - float(z_min_mm)) / slab_mm).astype(np.int64), 0, ns - 1)
    ix = np.clip(np.floor(x_px / 2.0).astype(np.int64), 0, sw - 1)
    iy = np.clip(np.floor(y_px / 2.0).astype(np.int64), 0, sh - 1)
    ik_t = torch.from_numpy(ik).to(sv.device)
    iy_t = torch.from_numpy(iy).to(sv.device)
    ix_t = torch.from_numpy(ix).to(sv.device)
    raw_s = sv[ik_t, iy_t, ix_t].clamp(-1.8, 3.0)
    d_px = (10.0 * torch.exp(raw_s)).cpu().numpy().astype(np.float32)
    return np.minimum(d_px, _phys_d_cap(pitch_um))


@torch.no_grad()
def decode_overlap3d_v2_clean(
    heads: dict,
    raw_vol_s2: Optional[torch.Tensor] = None,
    prop_vol_s2: Optional[torch.Tensor] = None,
    *,
    pitch_um: float = 4.0,
    z_min_mm: float = 0.0,
    z_max_mm: float = 100.0,
    limit: int = 600,
    use_companion: bool = True,
    use_shoulder_peel: bool = True,
    use_axial_gate: bool = True,
    enable_p3_large_shield: bool = True,
    enable_plateau_dedup: bool = True,
    debug_stats: Optional[Dict[str, int]] = None,
) -> np.ndarray:
    """Decode `(1, 8, 20, H/2, W/2)` predictions into `(N, 4)` `[x_px, y_px, score, z_est_mm]`."""
    vol = heads["3d_20"][0].float()
    scores_1 = vol[0].sigmoid()
    scores_2 = vol[4].sigmoid()
    k_dim, h2, w2 = scores_1.shape
    hw2 = h2 * w2
    device = vol.device
    d_cap = _phys_d_cap(pitch_um)

    # Pass 1: True 3D (3, 3, 3) local maxima
    max_3d = F.max_pool3d(scores_1[None, None], kernel_size=(3, 3, 3), stride=1, padding=1)[0, 0]
    p1_mask = scores_1 == max_3d
    v1, flat1 = scores_1.masked_fill(~p1_mask, -1.0).flatten().topk(min(900, scores_1.numel()))
    keep1 = v1 >= 1e-4
    v1, flat1 = v1[keep1], flat1[keep1]

    c_list = []
    scale_sv = None
    if "scale_20" in heads and heads["scale_20"] is not None:
        scale_sv = heads["scale_20"][0, 0].float()

    k1 = y1 = x1 = None
    if v1.numel():
        k1 = flat1 // hw2
        rem1 = flat1 % hw2
        y1, x1 = rem1 // w2, rem1 % w2
        dx1 = vol[1, k1, y1, x1].clamp(-0.6, 0.6)
        dy1 = vol[2, k1, y1, x1].clamp(-0.6, 0.6)
        dz1 = vol[3, k1, y1, x1].clamp(-0.6, 0.6)
        cx1 = (x1.float() + 0.5 + dx1) * 2.0
        cy1 = (y1.float() + 0.5 + dy1) * 2.0
        z1 = ((k1.float() + 0.5 + dz1) * SLAB_MM_V2).clamp(0.0, 100.0)
        c_list.append(torch.stack((cx1, cy1, v1, z1), dim=1))

        # Pass 2: Companion Twin-Overlap Slot
        if use_companion:
            s2_at_p1 = scores_2[k1, y1, x1]
            twin_active = (v1 >= 0.14) & (s2_at_p1 >= 0.12)
            if bool(twin_active.any()):
                kt, yt, xt = k1[twin_active], y1[twin_active], x1[twin_active]
                cxt_base = (xt.float() + 0.5) * 2.0
                cyt_base = (yt.float() + 0.5) * 2.0
                zt_base = (kt.float() + 0.5) * SLAB_MM_V2
                rdx2 = vol[5, kt, yt, xt].clamp(-3.2, 3.2) * 2.0
                rdy2 = vol[6, kt, yt, xt].clamp(-3.2, 3.2) * 2.0
                rdz2 = vol[7, kt, yt, xt].clamp(-2.2, 2.2) * SLAB_MM_V2
                vt = 0.92 * torch.sqrt((v1[twin_active] * s2_at_p1[twin_active]).clamp_min(1e-8))
                c_list.append(
                    torch.stack(
                        (cxt_base + rdx2, cyt_base + rdy2, vt, (zt_base + rdz2).clamp(0.0, 100.0)),
                        dim=1,
                    )
                )

    # Pass 3: Gaussian Shoulder-Peak Peeling with Large-Particle Broad-Peak Shield (Fix C1a)
    if use_shoulder_peel:
        psf = _gaussian_peel_psf(str(device), sigma=0.65)
        strong_1 = torch.where(p1_mask & (scores_1 >= 0.24), scores_1, torch.zeros_like(scores_1))
        peeled_1 = torch.clamp(scores_1 - F.conv2d(strong_1[:, None], psf, padding=2)[:, 0], min=0.0)
        p3_max = F.max_pool3d(peeled_1[None, None], kernel_size=(3, 3, 3), stride=1, padding=1)[0, 0]
        p3_mask = (~p1_mask) & (peeled_1 == p3_max) & (peeled_1 >= 0.08)

        n_p3_before = int(p3_mask.sum().item()) if debug_stats is not None else 0
        if enable_p3_large_shield and scale_sv is not None and v1.numel() and bool(p3_mask.any()):
            act_lg = v1 >= 0.24
            if bool(act_lg.any()):
                kl = k1[act_lg]
                yl = y1[act_lg]
                xl = x1[act_lg]
                dl = (10.0 * torch.exp(scale_sv[kl, yl, xl].clamp(-1.8, 3.0))).clamp(max=d_cap)
                is_lg = dl >= 12.0
                if bool(is_lg.any()):
                    kl_np = kl[is_lg].cpu().numpy()
                    yl_np = yl[is_lg].cpu().numpy()
                    xl_np = xl[is_lg].cpu().numpy()
                    dl_np = dl[is_lg].cpu().numpy()
                    large_block = torch.zeros((k_dim, h2, w2), dtype=torch.bool, device=device)
                    for kk_i, yy_i, xx_i, dd_i in zip(kl_np, yl_np, xl_np, dl_np):
                        r_s2 = float(np.clip(0.32 * float(dd_i) / 2.0, 2.0, 6.0))
                        r_int = int(math.ceil(r_s2))
                        k0_b, k1_b = int(kk_i), int(kk_i) + 1
                        y0_b, y1_b = max(0, int(yy_i) - r_int), min(h2, int(yy_i) + r_int + 1)
                        x0_b, x1_b = max(0, int(xx_i) - r_int), min(w2, int(xx_i) + r_int + 1)
                        dy_b = torch.arange(y0_b, y1_b, device=device, dtype=torch.float32)[:, None] - float(yy_i)
                        dx_b = torch.arange(x0_b, x1_b, device=device, dtype=torch.float32)[None, :] - float(xx_i)
                        disk = (dx_b * dx_b + dy_b * dy_b) <= (r_s2 * r_s2)
                        large_block[k0_b:k1_b, y0_b:y1_b, x0_b:x1_b] |= disk[None]
                    p3_mask = p3_mask & (~large_block)
        if debug_stats is not None:
            debug_stats["p3_shielded"] = debug_stats.get("p3_shielded", 0) + (n_p3_before - int(p3_mask.sum().item()))

        if bool(p3_mask.any()):
            v3, flat3 = (0.90 * peeled_1).masked_fill(~p3_mask, -1.0).flatten().topk(min(240, peeled_1.numel()))
            keep3 = v3 >= 0.0
            v3, flat3 = v3[keep3], flat3[keep3]
            k3 = flat3 // hw2
            rem3 = flat3 % hw2
            y3, x3 = rem3 // w2, rem3 % w2
            dx3 = vol[1, k3, y3, x3].clamp(-0.6, 0.6)
            dy3 = vol[2, k3, y3, x3].clamp(-0.6, 0.6)
            dz3 = vol[3, k3, y3, x3].clamp(-0.6, 0.6)
            c_list.append(
                torch.stack(
                    (
                        (x3.float() + 0.5 + dx3) * 2.0,
                        (y3.float() + 0.5 + dy3) * 2.0,
                        v3,
                        ((k3.float() + 0.5 + dz3) * SLAB_MM_V2).clamp(0.0, 100.0),
                    ),
                    dim=1,
                )
            )

    if not c_list:
        return np.zeros((0, 4), dtype=np.float32)

    all_c = torch.cat(c_list, dim=0)
    top_pool = all_c[all_c[:, 2].argsort(descending=True, stable=True)[: min(len(all_c), 1250)]]

    # Fine-voxel 3D Cylinder NMS + bf16 quantization plateau tie-break (Fix C1b)
    d_xy = torch.cdist(top_pool[:, :2], top_pool[:, :2])
    d_z = (top_pool[:, 3:4] - top_pool[:, 3:4].T).abs()
    dup_base = (d_xy <= 1.75) & (d_z <= 7.5)
    if enable_plateau_dedup:
        d_sc = (top_pool[:, 2:3] - top_pool[:, 2:3].T).abs()
        dup_plat = (d_xy <= 2.35) & (d_z <= 7.5) & (d_sc <= 0.015)
        dup_all = dup_base | dup_plat
        if debug_stats is not None:
            debug_stats["plateau_killed"] = debug_stats.get("plateau_killed", 0) + int(
                (torch.triu(dup_plat & (~dup_base), diagonal=1).any(dim=0)).sum().item()
            )
    else:
        dup_all = dup_base
    dup_upper = torch.triu(dup_all, diagonal=1)
    g_nms = top_pool[~dup_upper.any(dim=0)][:900]

    # 20-Slab Physical 1D Axial-Peak Sidelobe Gate (unchanged)
    if use_axial_gate and len(g_nms) > 1 and raw_vol_s2 is not None:
        raw_20 = F.max_pool2d(raw_vol_s2[0, 0].float()[:, None], 3, 1, 1)[:, 0]
        if prop_vol_s2 is not None:
            prop_20 = F.max_pool2d(prop_vol_s2[0, 1].float()[:, None], 3, 1, 1)[:, 0]
            phys_e = prop_20 + 0.45 * raw_20
        else:
            phys_e = 0.45 * raw_20
        phys_1d_max = (
            F.max_pool1d(phys_e.permute(1, 2, 0).reshape(-1, 1, NUM_SLABS_V2), kernel_size=3, stride=1, padding=1)
            .reshape(h2, w2, NUM_SLABS_V2)
            .permute(2, 0, 1)
        )
        ix2 = (g_nms[:, 0] / 2.0).long().clamp(0, w2 - 1)
        iy2 = (g_nms[:, 1] / 2.0).long().clamp(0, h2 - 1)
        ik = (g_nms[:, 3] / SLAB_MM_V2).long().clamp(0, NUM_SLABS_V2 - 1)

        d_xy_nms = torch.cdist(g_nms[:, :2], g_nms[:, :2])
        los_upper = torch.triu(d_xy_nms <= 2.8, diagonal=1)
        has_los = los_upper.any(dim=0)
        anc = los_upper.float().argmax(dim=0)

        s_rat = (g_nms[:, 2] / g_nms[anc, 2].clamp_min(1e-6)).clamp(0.0, 1.0)
        c_phys = phys_e[ik, iy2, ix2]
        a_phys = phys_e[ik[anc], iy2[anc], ix2[anc]]
        p_rat = (c_phys / a_phys.clamp_min(1e-4)).clamp(0.0, 1.5)
        is_p_peak = c_phys >= 0.95 * phys_1d_max[ik, iy2, ix2]

        credible_dual = (s_rat >= 0.48) & (is_p_peak | (p_rat >= 0.50))
        sidelobe = has_los & (~credible_dual)
        g_nms = g_nms.clone()
        g_nms[:, 2] = torch.where(sidelobe, g_nms[:, 2] * 0.10 * s_rat * p_rat.clamp(0.05, 1.0), g_nms[:, 2])
        g_nms = g_nms[g_nms[:, 2].argsort(descending=True, stable=True)]

    out_np = g_nms[:limit].cpu().numpy()
    if len(out_np) and (abs(float(z_min_mm)) > 1e-6 or abs(float(z_max_mm) - 100.0) > 1e-6):
        span = float(z_max_mm) - float(z_min_mm)
        out_np = out_np.copy()
        out_np[:, 3] = float(z_min_mm) + (out_np[:, 3] / 100.0) * span
    return out_np


def _apply_legacy_halo_dedup(cands: np.ndarray, pitch_um: float) -> np.ndarray:
    if len(cands) <= 1 or float(pitch_um) > 5.0:
        return cands
    r_xy = min(10.0, 40.0 / max(float(pitch_um), 1.0))
    r_xy2 = r_xy * r_xy
    thr_hi = 0.65
    r_z = 7.5
    keep = np.ones(len(cands), dtype=bool)
    for i in range(len(cands)):
        if not keep[i] or cands[i, 2] < thr_hi:
            if cands[i, 2] < thr_hi:
                break
            continue
        dx = cands[i + 1 :, 0] - cands[i, 0]
        dy = cands[i + 1 :, 1] - cands[i, 1]
        dz = np.abs(cands[i + 1 :, 3] - cands[i, 3])
        dup = (dx * dx + dy * dy <= r_xy2) & (dz <= r_z)
        keep[i + 1 :][dup] = False
    return cands[keep]


def _apply_halo_dedup_v2(
    cands: np.ndarray,
    d_px: np.ndarray,
    pitch_um: float,
    *,
    z_span_mm: float = 100.0,
    thr_hi: float = 0.25,
    debug_stats: Optional[Dict[str, int]] = None,
) -> np.ndarray:
    """All-magnification depth-safe & overlap-safe scale-aware `halo_dedup_v2` (Fix C2)."""
    n = len(cands)
    if n <= 1:
        return cands
    pitch = max(float(pitch_um), 1.0)
    r_z_body = min(7.5, 0.20 * max(float(z_span_mm), 10.0))
    keep = np.ones(n, dtype=bool)
    n_killed = 0
    for i in range(n):
        if not keep[i]:
            continue
        sc_i = float(cands[i, 2])
        if sc_i < thr_hi:
            break
        if i + 1 >= n:
            break
        d_i = float(d_px[i])
        dx = cands[i + 1 :, 0] - cands[i, 0]
        dy = cands[i + 1 :, 1] - cands[i, 1]
        d_xy = np.hypot(dx, dy)
        dz = np.abs(cands[i + 1 :, 3] - cands[i, 3])
        sc_j = cands[i + 1 :, 2]
        d_j = d_px[i + 1 :]

        if d_i >= 12.0:
            in_z = dz <= r_z_body
            r_core = min(6.0, 0.25 * d_i)
            dup_core = in_z & (d_xy <= r_core)
            r_int = min(18.0, 0.35 * d_i)
            dup_int = in_z & (d_xy <= r_int) & (sc_j < 0.85 * sc_i)
            r_halo = min(24.0, 0.48 * d_i)
            dup_halo = (
                in_z & (d_xy <= r_halo) & (sc_j < 0.55 * sc_i) & (d_j <= 1.25 * d_i)
                if d_i >= 16.0 else np.zeros(n - i - 1, dtype=bool)
            )
            dup = dup_core | dup_int | dup_halo
        elif d_i >= 8.0:
            r_med_core = min(3.2, 0.30 * d_i)
            dup = (dz <= r_z_body) & (d_xy <= r_med_core) & (sc_j < 0.85 * sc_i)
        elif sc_i >= 0.65:
            r_small = min(4.0, 20.0 / pitch)
            dup = (d_xy <= r_small) & (dz <= r_z_body) & (sc_j < 0.55 * sc_i)
        else:
            continue

        kill_mask = dup & keep[i + 1 :]
        if np.any(kill_mask):
            n_killed += int(kill_mask.sum())
            keep[i + 1 :][kill_mask] = False

    if debug_stats is not None:
        debug_stats["halo_v2_killed"] = debug_stats.get("halo_v2_killed", 0) + n_killed
    return cands[keep]


@torch.no_grad()
def decode_phys_v5_dedup(
    out_dict: dict,
    *,
    raw_vol_s2: Optional[torch.Tensor] = None,
    prop_vol_s2: Optional[torch.Tensor] = None,
    pitch_um: float = 4.0,
    z_min_mm: float = 0.0,
    z_max_mm: float = 100.0,
    limit: int = 600,
    halo_dedup: bool = True,
    vote_boost: float = 0.0,
    enable_p3_large_shield: bool = True,
    enable_plateau_dedup: bool = True,
    enable_halo_v2: bool = True,
    debug_stats: Optional[Dict[str, int]] = None,
) -> np.ndarray:
    """Drop-in replacement for `decode_phys_v5` with Fix C1a, C1b, and C2."""
    if vote_boost > 0.0 and "vote_20" in out_dict:
        head = out_dict["3d_20"].clone()
        vote = out_dict["vote_20"][0].float()
        p_fg = torch.sigmoid(head[0, 0].float())
        fg_mask = p_fg >= 0.25
        if bool(fg_mask.any()):
            K, H2, W2 = p_fg.shape
            kk, yy, xx = fg_mask.nonzero(as_tuple=True)
            w_fg = p_fg[kk, yy, xx]
            tx = (xx.float() + vote[1, kk, yy, xx] * 16.0).round().long().clamp(0, W2 - 1)
            ty = (yy.float() + vote[2, kk, yy, xx] * 16.0).round().long().clamp(0, H2 - 1)
            flat_idx = kk * (H2 * W2) + ty * W2 + tx
            vote_map = torch.zeros(K * H2 * W2, device=head.device, dtype=torch.float32)
            vote_map.scatter_add_(0, flat_idx, w_fg)
            vote_map = torch.tanh(vote_map.view(K, H2, W2) / 3.0)
            p_3d = torch.sigmoid(head[0, 0].float())
            p_new = (p_3d + float(vote_boost) * vote_map * (1.0 - p_3d)).clamp(1e-5, 1.0 - 1e-5)
            head[0, 0] = torch.logit(p_new).to(dtype=head.dtype)
        dec_in = {**out_dict, "3d_20": head}
    else:
        dec_in = out_dict

    cands = decode_overlap3d_v2_clean(
        dec_in,
        raw_vol_s2=raw_vol_s2,
        prop_vol_s2=prop_vol_s2,
        pitch_um=pitch_um,
        z_min_mm=z_min_mm,
        z_max_mm=z_max_mm,
        limit=max(limit, 800) if (halo_dedup and enable_halo_v2) else limit,
        enable_p3_large_shield=enable_p3_large_shield,
        enable_plateau_dedup=enable_plateau_dedup,
        debug_stats=debug_stats,
    )
    if not halo_dedup or len(cands) <= 1:
        return cands[:limit]
    if not enable_halo_v2:
        return _apply_legacy_halo_dedup(cands, pitch_um)[:limit]

    d_px = _lookup_scale_floor(
        out_dict.get("scale_20"),
        cands[:, 0], cands[:, 1], cands[:, 3],
        pitch_um=pitch_um, z_min_mm=z_min_mm, z_max_mm=z_max_mm, fallback_px=12.0,
    )
    z_span_mm = max(float(z_max_mm) - float(z_min_mm), 10.0)
    return _apply_halo_dedup_v2(
        cands, d_px, pitch_um, z_span_mm=z_span_mm, thr_hi=0.25, debug_stats=debug_stats
    )[:limit]


__all__ = ["decode_overlap3d_v2_clean", "decode_phys_v5_dedup"]
