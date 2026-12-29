"""Plan A (TRAIN-009): Orthogonal Background Estimators & Contrastive 7-ch Physics Evidence.

Strictly isolated from frozen `bg_degrade_methods.py` and `v4_slot_attn.py`.
Fixes the root causes identified in the TRAIN-008 forensic diagnosis:
  1. `estimate_clean_logpod4`:
     - Removes `slow_fp` stationary erasure and `_spatial_heal` ghosting completely.
     - Keeps transient-only moving-particle masking (with 0.25 -> 0.08 safety cap).
     - Preserves 100% of static optical dirt/streaks/vignetting via unmasked mean fallback.
     - Performs Rank-4 gappy POD strictly on the low-frequency log-domain band (`k_lp=31`, `eps=12.0`).
     - Smooth positive reliability (`rel_pod >= 0.35`, zero interior dead zones or hard DN clipping).
  2. `build_ortho_phys_s2`:
     - Strictly D4-equivariant 7-ch physical & cross-slot contrastive evidence `(1, 7, H/2, W/2)`
       computed ONLINE on GPU AFTER augmentation (exact D4 / crop / illum sync):
         ch0: `bg_dn / 255`
         ch1: `log1p(mad / 5) / 3`
         ch2: `n_eff_frac` (`1.0` for unmasked Naive-Static!)
         ch3: `tanh(|tgt - bg| / noise_floor)`
         ch4: `div_ps = tanh(|p_bg - s_bg| / noise_floor)` (0 if single slot)
         ch5: signed local residual advantage (`tanh(-gain)` for static, `tanh(+gain)` for pod; 0 if single slot)
         ch6: `stat_risk = tanh(max(LP45(ref_bg) - ref_bg, 0) / (noise_floor + 4))` (anchors Raw)
     - Particle-masked low-pass residual comparison avoids dark moving-particle self-subtraction bias.
"""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.nn import functional as F

ORTHO_DIR = Path(__file__).resolve().parent
ABL_DIR = ORTHO_DIR.parent
PLUS8X_DIR = ABL_DIR / "multimag_v3_plus8x"
DEPTH_DIR = ABL_DIR.parents[1] / "depth reconstruction"
for _p in (str(PLUS8X_DIR), str(ABL_DIR), str(DEPTH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from bg_degrade_methods import (  # noqa: E402
    _avg_pool_reflect,
    _cap_mask_fraction,
    _fit_gappy_pod,
    _res4_exact,
)
import seq12_background as BG  # noqa: E402


def _masked_lp(x: torch.Tensor, m: torch.Tensor, k: int = 31) -> torch.Tensor:
    """Strictly D4-equivariant particle-masked reflect-padded box average."""
    num = _avg_pool_reflect(x * m, k)
    den = _avg_pool_reflect(m, k).clamp_min(0.15)
    return num / den


@torch.no_grad()
def estimate_clean_logpod4(
    target: np.ndarray,
    references: List[np.ndarray],
    device: torch.device,
    *,
    rank: int = 4,
    k_lp: int = 31,
    eps: float = 12.0,
) -> dict:
    """Estimate unmasked Naive-Static and Clean-LogPOD4 (no `slow_fp`, no `_spatial_heal`)."""
    h, w = target.shape
    R = len(references)
    N = h * w
    tgt = torch.as_tensor(target, dtype=torch.float32, device=device)
    stack = torch.stack([torch.as_tensor(r, dtype=torch.float32, device=device) for r in references], dim=0)

    naive_bg = stack.mean(dim=0)
    ones = torch.ones_like(naive_bg)

    # Border mask is used ONLY for robust sigma_bg estimation and target probe selection.
    border = BG._border_mask(h, w, 8, device)
    med0 = stack.median(dim=0).values
    mad0 = (stack - med0[None]).abs().median(dim=0).values * 1.4826
    sigma_bg = float(mad0[border].median().clamp_min(1.0).item())

    # Transient-only moving-particle mask (NO stationary slow_fp erasure!)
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

    sat_ok_stack = (stack > 4.0) & (stack < 254.5)
    valid = sat_ok_stack & (~mov_stack)  # No border cutout -> border pixels stay valid too
    n_eff = valid.sum(dim=0)
    sup0_frac = float((n_eff == 0).float().mean().item())

    # Target probe mask (for gappy-POD ridge fitting only)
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

    # Log-domain band split: static high-frequency mean + low-frequency gappy Rank-4 POD
    log_stack = torch.log(stack.clamp(0.0, 255.0) + eps)
    log_tgt = torch.log(tgt.clamp(0.0, 255.0) + eps)
    l_low = _avg_pool_reflect(log_stack, k_lp)
    l_high = log_stack - l_low

    v_f = valid.float()
    v_cnt = v_f.sum(dim=0).clamp_min(1.0)
    lh_m = (l_high * v_f).sum(dim=0) / v_cnt
    l_high_static = torch.where(n_eff >= 2, lh_m, l_high.mean(dim=0))
    ll_m = (l_low * v_f).sum(dim=0) / v_cnt
    ll_mean = torch.where(n_eff >= 2, ll_m, l_low.mean(dim=0)).reshape(-1)

    p_rank = min(int(rank), max(2, R - 2))
    bg_pod = naive_bg.clone()
    pod_status = "clean_pod_fallback_low_probes"
    fit_meta: dict = {}

    if n_probes >= 200:
        ll_cf = l_low.reshape(R, N) - ll_mean[None]
        lt_low = _avg_pool_reflect(log_tgt, k_lp).reshape(-1)
        b_low_flat, _, _, _, fm, ok = _fit_gappy_pod(
            ll_cf,
            valid.reshape(R, N),
            lt_low,
            ll_mean,
            probe.reshape(-1),
            rank=p_rank,
            svd_iters=2,
            ridge=1e-3,
            robust_rounds=3,
            max_coeff_ratio=6.0,
        )
        fit_meta = fm
        if ok and b_low_flat is not None:
            bg_log = b_low_flat.reshape(h, w) + l_high_static
            bg_pod = torch.clamp(torch.exp(bg_log.clamp(-2.0, 6.0)) - eps, 0.0, 255.0)
            pod_status = f"clean_logpod{p_rank}"
        else:
            bg_pod = naive_bg.clone()
            pod_status = "clean_pod_fallback_naive"

    # Smooth strictly positive reliability (ZERO interior dead zones / zero hard DN clips)
    ne = n_eff.float()
    rel_pod = torch.where(
        ne >= 4.0,
        torch.ones_like(ne),
        torch.where(ne >= 1.0, 0.55 + 0.45 * (ne - 1.0) / 3.0, torch.full_like(ne, 0.35)),
    )
    res4_static = _res4_exact(tgt, naive_bg, ones)
    res4_pod = _res4_exact(tgt, bg_pod, rel_pod)

    return {
        "naive_bg": naive_bg,
        "static": {"status": "naive_mean", "bg": naive_bg, "reliability": ones, "res4": res4_static},
        "pod": {"status": pod_status, "bg": bg_pod, "reliability": rel_pod, "res4": res4_pod},
        "phys_aux": {
            "mad": mad0.clamp(0.0, 255.0),
            "n_eff_frac": (ne / max(R, 1)).clamp(0.0, 1.0),
        },
        "sup0_frac": sup0_frac,
        "probes": n_probes,
        "fit_meta": fit_meta,
    }


@torch.no_grad()
def build_ortho_phys_s2(
    tgt_hw: torch.Tensor,
    s_bg_hw: Optional[torch.Tensor],
    p_bg_hw: Optional[torch.Tensor],
    mad_hw: torch.Tensor,
    neff_hw: torch.Tensor,
    *,
    has_static: bool = True,
    has_pod: bool = True,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Dict[str, torch.Tensor]]:
    """Build strictly D4-equivariant 7-ch contrastive physical quality maps at `(1, 7, H/2, W/2)`."""
    assert has_static or has_pod, "At least one background slot must be enabled."
    tgt_f = tgt_hw.float()
    mad_c = mad_hw.float().clamp(0.0, 255.0)
    neff_c = neff_hw.float().clamp(0.0, 1.0)

    s_c = s_bg_hw.float().clamp(0.0, 255.0) if (has_static and s_bg_hw is not None) else None
    p_c = p_bg_hw.float().clamp(0.0, 255.0) if (has_pod and p_bg_hw is not None) else None
    if has_static and s_c is None:
        raise ValueError("has_static=True requires s_bg_hw")
    if has_pod and p_c is None:
        raise ValueError("has_pod=True requires p_bg_hw")

    ref_bg = s_c if has_static else p_c
    noise_floor = (mad_c + torch.sqrt(ref_bg + 12.0)).clamp_min(1.0)

    # Particle-masked low-pass background residual (immune to moving dark-particle self-subtraction)
    non_part = ((ref_bg - tgt_f) < torch.maximum(torch.full_like(mad_c, 7.0), 3.5 * mad_c)).float()

    # Stationary dark-target risk (anchors Raw slot on persistent dark blobs / substrate edge)
    stat_risk = torch.tanh((_avg_pool_reflect(ref_bg, 45) - ref_bg).clamp_min(0.0) / (noise_floor + 4.0))

    ch_mad = torch.log1p(mad_c / 5.0) / 3.0
    zeros = torch.zeros_like(tgt_f)

    if has_static and has_pod:
        e_s = _masked_lp(tgt_f - s_c, non_part, 31).abs() + 0.25 * _masked_lp((tgt_f - s_c).abs(), non_part, 31)
        e_p = _masked_lp(tgt_f - p_c, non_part, 31).abs() + 0.25 * _masked_lp((tgt_f - p_c).abs(), non_part, 31)
        div_ps = torch.tanh((p_c - s_c).abs() / noise_floor)
        gain_p_over_s = (e_s - e_p) / noise_floor
        ch5_static = torch.tanh(-gain_p_over_s)
        ch5_pod = torch.tanh(gain_p_over_s)
    else:
        div_ps = zeros
        gain_p_over_s = zeros
        ch5_static = zeros
        ch5_pod = zeros

    static_phys_s2: Optional[torch.Tensor] = None
    if has_static:
        noise_s = (mad_c + torch.sqrt(s_c + 12.0)).clamp_min(1.0)
        ch_snr_s = torch.tanh((tgt_f - s_c).abs() / noise_s)
        # ch2 = ones for unmasked Naive-Static (100% reference support)
        phys_s = torch.stack((s_c / 255.0, ch_mad, torch.ones_like(neff_c), ch_snr_s, div_ps, ch5_static, stat_risk), dim=0).unsqueeze(0)
        static_phys_s2 = F.avg_pool2d(phys_s, kernel_size=2, stride=2)

    pod_phys_s2: Optional[torch.Tensor] = None
    if has_pod:
        noise_p = (mad_c + torch.sqrt(p_c + 12.0)).clamp_min(1.0)
        ch_snr_p = torch.tanh((tgt_f - p_c).abs() / noise_p)
        phys_p = torch.stack((p_c / 255.0, ch_mad, neff_c, ch_snr_p, div_ps, ch5_pod, stat_risk), dim=0).unsqueeze(0)
        pod_phys_s2 = F.avg_pool2d(phys_p, kernel_size=2, stride=2)

    route_aux_s2 = {
        "gain_p_over_s": F.avg_pool2d(gain_p_over_s[None, None], kernel_size=2, stride=2),
        "stat_risk": F.avg_pool2d(stat_risk[None, None], kernel_size=2, stride=2),
    }
    return static_phys_s2, pod_phys_s2, route_aux_s2


__all__ = ["estimate_clean_logpod4", "build_ortho_phys_s2"]
