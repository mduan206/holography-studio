"""Plan B (Phase B0): Multi-Scale Clean-Log Subspace Basis Bank & D4 Diagnostics.

Strictly isolated from frozen `bg_degrade_methods.py` and `ortho_bg_methods.py`.
Decomposes shifted log-domain intensity `log(I + eps)` into:
  - Static high-frequency optical pattern: `mu_high` (`< k_mid`, zero-error dirt/streaks)
  - Static low/mid baselines: `mu_low31`, `mu_mid` (`mu_log = mu_high + mu_low31 + mu_mid`)
  - Coarse Rank-4 gappy POD modes (`k_coarse=31`): `m_0..m_3` (global drift, smoke, flame glow)
  - Mid-scale Rank-2 gappy POD modes (`k_mid=21 - k_coarse=31`): `m_4..m_5` (sharp flame fronts)

Zero `slow_fp` erasure, zero `_spatial_heal` ghosts, smooth `rel_base >= 0.35`.
"""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.nn import functional as F

PLANB_DIR = Path(__file__).resolve().parent
ABL_DIR = PLANB_DIR.parent
PLUS8X_DIR = ABL_DIR / "multimag_v3_plus8x"
DEPTH_DIR = ABL_DIR.parents[1] / "depth reconstruction"
for _p in (str(PLUS8X_DIR), str(ABL_DIR), str(DEPTH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from a2_support import svd6ica1 as _svd  # noqa: E402
from bg_degrade_methods import _avg_pool_reflect, _cap_mask_fraction  # noqa: E402
import seq12_background as BG  # noqa: E402


def _masked_lp(x: torch.Tensor, m: torch.Tensor, k: int) -> torch.Tensor:
    num = _avg_pool_reflect(x * m, k)
    den = _avg_pool_reflect(m, k).clamp_min(0.15)
    return num / den


def _fit_gappy_pod_with_modes(
    cf_obs: torch.Tensor,
    valid_flat: torch.Tensor,
    tgt_flat: torch.Tensor,
    mean_flat: torch.Tensor,
    pidx: torch.Tensor,
    rank: int,
    *,
    svd_iters: int = 2,
    ridge: float = 1e-3,
    robust_rounds: int = 3,
    max_coeff_ratio: float = 6.0,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], np.ndarray, dict, bool]:
    """Gappy Gram-SVD POD returning `(beta, modes_f, energy_ratios, fit_meta, ok)`."""
    cf = torch.where(valid_flat, cf_obs, torch.zeros_like(cf_obs))
    for _ in range(max(0, svd_iters)):
        modes_i, coeff_i, _ = _svd._gram_svd(cf, rank)
        cf = torch.where(valid_flat, cf_obs, coeff_i @ modes_i)
    modes_f, _, info = _svd._gram_svd(cf, rank)
    sv = info["values"].detach().float().cpu().numpy()
    sv_sq = sv * sv
    sv_sum = float(sv_sq.sum()) + 1e-12
    e_rat = np.zeros(rank, dtype=np.float32)
    n_avail = min(rank, len(sv_sq))
    e_rat[:n_avail] = (sv_sq[:n_avail] / sv_sum).astype(np.float32)

    x = torch.cat([torch.ones((int(pidx.sum().item()), 1), device=cf.device), modes_f[:, pidx].T], dim=1)
    y = tgt_flat[pidx] - mean_flat[pidx]
    beta, fit_meta = BG._robust_ridge_fit(x, y, ridge, robust_rounds)
    pred = x[:, 1:] @ beta[1:]
    y_std = float(y.std().clamp_min(1.0).item())
    # Use relaxed threshold for band-pass tiny-energy residual bands so true quiet frames pass cleanly
    ok = bool(torch.isfinite(beta).all()) and float(pred.std().item()) <= max_coeff_ratio * y_std
    fit_meta["pred_std"] = float(pred.std().item())
    fit_meta["y_std"] = y_std
    fit_meta["explained"] = float(sv[:n_avail].sum() / max(float(sv.sum()), 1e-9))
    if not ok:
        return None, modes_f, e_rat, fit_meta, False
    return beta, modes_f, e_rat, fit_meta, True


@torch.no_grad()
def estimate_subspace_bank(
    target: np.ndarray,
    references: List[np.ndarray],
    device: torch.device,
    *,
    rank_coarse: int = 4,
    rank_mid: int = 2,
    k_coarse: int = 31,
    k_mid: int = 21,
    eps: float = 12.0,
) -> dict:
    """Extract zero-training Clean-Log orthogonal subspace basis bank `(mu_log, mode_maps)`."""
    h, w = target.shape
    R = len(references)
    N = h * w
    tgt = torch.as_tensor(target, dtype=torch.float32, device=device)
    stack = torch.stack([torch.as_tensor(r, dtype=torch.float32, device=device) for r in references], dim=0)
    naive_bg = stack.mean(dim=0)

    border = BG._border_mask(h, w, 8, device)
    med0 = stack.median(dim=0).values
    mad0 = (stack - med0[None]).abs().median(dim=0).values * 1.4826
    sigma_bg = float(mad0[border].median().clamp_min(1.0).item())

    # Transient-only moving-particle mask (NO slow_fp stationary erasure!)
    q75 = torch.quantile(stack, 0.75, dim=0)
    thr_mov = max(7.0, 4.5 * sigma_bg)
    ad_dark = (q75[None] - stack).clamp_min(0.0)
    raw_mov = ad_dark > thr_mov
    mov_list = []
    for i in range(R):
        mi = BG._dilate_bool(raw_mov[i], 1)
        if float(mi.float().mean().item()) > 0.25:
            mi_core = _cap_mask_fraction(ad_dark[i], raw_mov[i], border, 0.08, 0.94)
            mi = BG._dilate_bool(mi_core, 1)
        mov_list.append(mi)
    mov_stack = torch.stack(mov_list, dim=0)
    mov_union = (mov_stack.sum(dim=0) > 0).float()

    sat_ok_stack = (stack > 4.0) & (stack < 254.5)
    valid = sat_ok_stack & (~mov_stack)
    n_eff = valid.sum(dim=0)
    ne = n_eff.float()
    sup0_frac = float((n_eff == 0).float().mean().item())

    ad_t = (q75 - tgt).clamp_min(0.0)
    raw_tmov = (ad_t > thr_mov) & border
    tmov = BG._dilate_bool(raw_tmov, 1)
    if float(tmov.float().mean().item()) > 0.25:
        tmov = BG._dilate_bool(_cap_mask_fraction(ad_t, raw_tmov, border, 0.08, 0.94), 1)
    probe_base = (~tmov) & (tgt > 4.0) & (tgt < 254.5) & border & (n_eff >= 4)
    stride = 4 if int(probe_base[::4, ::4].sum().item()) >= 200 else 2
    probe = torch.zeros_like(probe_base)
    probe[::stride, ::stride] = probe_base[::stride, ::stride]
    if int(probe.sum().item()) < 200:
        probe = probe_base
    n_probes = int(probe.sum().item())
    pidx = probe.reshape(-1)
    valid_flat = valid.reshape(R, N)

    # Exact telescoping log-domain band decomposition
    log_stack = torch.log(stack.clamp(0.0, 255.0) + eps)
    log_tgt = torch.log(tgt.clamp(0.0, 255.0) + eps)
    l_low31 = _avg_pool_reflect(log_stack, k_coarse)
    if rank_mid > 0:
        l_low21 = _avg_pool_reflect(log_stack, k_mid)
        l_mid = l_low21 - l_low31
        l_high = log_stack - l_low21
    else:
        l_mid = torch.zeros_like(l_low31)
        l_high = log_stack - l_low31

    v_f = valid.float()
    v_cnt = v_f.sum(dim=0).clamp_min(1.0)
    mu_high = torch.where(n_eff >= 2, (l_high * v_f).sum(dim=0) / v_cnt, l_high.mean(dim=0))
    mu_low31 = torch.where(n_eff >= 2, (l_low31 * v_f).sum(dim=0) / v_cnt, l_low31.mean(dim=0))
    mu_mid = torch.where(n_eff >= 2, (l_mid * v_f).sum(dim=0) / v_cnt, l_mid.mean(dim=0))
    mu_log = mu_high + mu_low31 + mu_mid

    k_tot = int(rank_coarse) + int(rank_mid)
    mode_maps = torch.zeros((k_tot, h, w), dtype=torch.float32, device=device)
    energy_ratios = np.zeros(k_tot, dtype=np.float32)
    coarse_ok = False
    mid_ok = False
    rc_use = min(int(rank_coarse), max(2, R - 2))
    rm_use = min(int(rank_mid), max(1, R - 2)) if rank_mid > 0 else 0

    if n_probes >= 200:
        # Coarse Rank-4 POD on l_low31
        ll_mean_f = mu_low31.reshape(-1)
        ll_cf = l_low31.reshape(R, N) - ll_mean_f[None]
        lt_low31 = _avg_pool_reflect(log_tgt, k_coarse).reshape(-1)
        beta_c, modes_c, er_c, _, ok_c = _fit_gappy_pod_with_modes(
            ll_cf, valid_flat, lt_low31, ll_mean_f, pidx, rank=rc_use, ridge=1e-3, max_coeff_ratio=6.0
        )
        energy_ratios[:rc_use] = er_c
        if ok_c and beta_c is not None and modes_c is not None:
            coarse_ok = True
            for j in range(min(rc_use, modes_c.shape[0])):
                mj = (beta_c[j + 1] * modes_c[j]).reshape(h, w)
                if j == 0:
                    mj = mj + beta_c[0]
                mode_maps[j] = mj

        # Mid-scale Rank-2 POD on l_mid = l_low21 - l_low31
        if rm_use > 0:
            lm_mean_f = mu_mid.reshape(-1)
            lm_cf = l_mid.reshape(R, N) - lm_mean_f[None]
            lt_mid = (_avg_pool_reflect(log_tgt, k_mid) - _avg_pool_reflect(log_tgt, k_coarse)).reshape(-1)
            beta_m, modes_m, er_m, _, ok_m = _fit_gappy_pod_with_modes(
                lm_cf, valid_flat, lt_mid, lm_mean_f, pidx, rank=rm_use, ridge=5e-3, max_coeff_ratio=4.0
            )
            energy_ratios[rank_coarse : rank_coarse + rm_use] = er_m
            if ok_m and beta_m is not None and modes_m is not None:
                mid_ok = True
                for j in range(min(rm_use, modes_m.shape[0])):
                    mode_maps[rank_coarse + j] = (beta_m[j + 1] * modes_m[j]).reshape(h, w)

    # Compute D4-invariant transient particle leakage ratio for each mode
    mov_leak = np.zeros(k_tot, dtype=np.float32)
    mov_frac = float(mov_union.mean().item())
    for k in range(k_tot):
        m_sq = mode_maps[k].square()
        tot_e = float(m_sq.sum().item())
        if tot_e > 1e-10:
            # Normalized by mov_union area ratio so random uniform mode ~= 1.0, leaking mode > 1.0
            raw_frac = float((m_sq * mov_union).sum().item()) / tot_e
            mov_leak[k] = min(raw_frac / max(mov_frac, 0.02), 4.0) / 4.0

    # Smooth strictly positive reliability baseline (>= 0.35 everywhere)
    rel_base = torch.where(
        ne >= 4.0,
        torch.ones_like(ne),
        torch.where(ne >= 1.0, 0.55 + 0.45 * (ne - 1.0) / 3.0, torch.full_like(ne, 0.35)),
    )

    clean_static_bg = (torch.exp(mu_log.clamp(-2.0, 6.0)) - eps).clamp(0.0, 255.0)
    clean_pod4_bg = (torch.exp((mu_log + mode_maps[:rank_coarse].sum(dim=0)).clamp(-2.0, 6.0)) - eps).clamp(0.0, 255.0)
    clean_pod_all_bg = (torch.exp((mu_log + mode_maps.sum(dim=0)).clamp(-2.0, 6.0)) - eps).clamp(0.0, 255.0)

    return {
        "mu_log": mu_log,
        "mode_maps": mode_maps,
        "energy_ratios": torch.from_numpy(energy_ratios).to(device=device, dtype=torch.float32),
        "mov_leak": torch.from_numpy(mov_leak).to(device=device, dtype=torch.float32),
        "mad": mad0.clamp(0.0, 255.0),
        "neff_frac": (ne / max(R, 1)).clamp(0.0, 1.0),
        "rel_base": rel_base,
        "naive_bg": naive_bg,
        "clean_static_bg": clean_static_bg,
        "clean_pod4_bg": clean_pod4_bg,
        "clean_pod_all_bg": clean_pod_all_bg,
        "sup0_frac": sup0_frac,
        "rank_coarse": int(rank_coarse),
        "rank_mid": int(rank_mid),
        "coarse_ok": coarse_ok,
        "mid_ok": mid_ok,
    }


@torch.no_grad()
def build_subspace_diag_s2(
    tgt_hw: torch.Tensor,
    mu_log: torch.Tensor,
    mode_maps: torch.Tensor,
    energy_ratios: torch.Tensor,
    mov_leak: torch.Tensor,
    mad_hw: torch.Tensor,
    neff_hw: torch.Tensor,
    *,
    rank_coarse: int = 4,
    k_coarse: int = 31,
    k_mid: int = 21,
    eps: float = 12.0,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Build strictly D4-equivariant `(1, 4 + 4*K, H/2, W/2)` physics-basis diagnostics."""
    tgt_f = tgt_hw.float()
    mad_c = mad_hw.float().clamp(0.0, 255.0)
    neff_c = neff_hw.float().clamp(0.0, 1.0)
    K = int(mode_maps.shape[0])

    mu_dn = (torch.exp(mu_log.float().clamp(-2.0, 6.0)) - eps).clamp(0.0, 255.0)
    noise_floor = (mad_c + torch.sqrt(mu_dn + 12.0)).clamp_min(1.0)
    non_part = ((mu_dn - tgt_f) < torch.maximum(torch.full_like(mad_c, 7.0), 3.5 * mad_c)).float()
    stat_risk = torch.tanh((_avg_pool_reflect(mu_dn, 45) - mu_dn).clamp_min(0.0) / (noise_floor + 4.0))

    chans = [
        mu_dn / 255.0,
        torch.log1p(mad_c / 5.0) / 3.0,
        neff_c,
        stat_risk,
    ]

    cur_log = mu_log.float().clone()
    cur_bg = mu_dn
    dE_list = []
    for k in range(K):
        ker = k_coarse if k < rank_coarse else k_mid
        # Same kernel for e_prev and e_cur so dE isolates mode k's marginal improvement!
        e_prev = _masked_lp(tgt_f - cur_bg, non_part, ker).abs() + 0.25 * _masked_lp((tgt_f - cur_bg).abs(), non_part, ker)
        next_log = cur_log + mode_maps[k].float()
        next_bg = (torch.exp(next_log.clamp(-2.0, 6.0)) - eps).clamp(0.0, 255.0)
        e_cur = _masked_lp(tgt_f - next_bg, non_part, ker).abs() + 0.25 * _masked_lp((tgt_f - next_bg).abs(), non_part, ker)
        dE = torch.tanh((e_prev - e_cur) / noise_floor)
        dE_list.append(dE)

        ch_e = torch.full_like(tgt_f, float(energy_ratios[k].item()))
        ch_amp = torch.tanh((mode_maps[k].float().abs() * (mu_dn + eps)) / noise_floor)
        ch_leak = torch.full_like(tgt_f, float(mov_leak[k].item()))
        chans.extend([ch_e, ch_amp, dE, ch_leak])

        cur_log = next_log
        cur_bg = next_bg

    diag = torch.stack(chans, dim=0).unsqueeze(0)
    diag_s2 = F.avg_pool2d(diag, kernel_size=2, stride=2)
    aux = {
        "stat_risk_s2": F.avg_pool2d(stat_risk[None, None], kernel_size=2, stride=2),
        "non_part_full": non_part,
        "dE_s2": F.avg_pool2d(torch.stack(dE_list, dim=0).unsqueeze(0), kernel_size=2, stride=2) if dE_list else None,
    }
    return diag_s2, aux


__all__ = ["estimate_subspace_bank", "build_subspace_diag_s2"]
