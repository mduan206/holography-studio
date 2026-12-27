"""Mask-repaired multi-mag background degradation methods (B1, B2a, B2b, B3, B4)
for the controlled 600-step ablation study on HoloResNet v3 (`multimag_v3_plus8x`).

Fixes the CF4/8x `sup0 = 90-98%` reference-mask blackout collapse in legacy `seq12_background.py`
while preserving stationary and transient particle protection, then compares:
  - B1  (`repaired_pod4`)          : Repaired mask + gappy Gram-SVD Rank-4 POD
  - B2a (`repaired_pod4_ica1`)     : Repaired mask + Rank-4 POD + physical residual FastICA-1
  - B2b (`repaired_pod6_ica1`)     : Repaired mask + Rank-6 POD + physical residual FastICA-1
  - B3  (`repaired_rpca`)          : Repaired mask + GPU gappy IALM-RPCA (L+S) -> top-4 modes
  - B4  (`repaired_band_log_pod6`) : Log-domain band-split (low-freq Rank-6 POD + high-freq static)
                                     + soft low-DN reliability gate

Strictly read-only on frozen datasets, legacy `seq12_background.py`, and `BG2D_CACHE_DIR`.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ABL_DIR = Path(__file__).resolve().parents[1]
DEPTH_DIR = ABL_DIR.parents[1] / "depth reconstruction"
for _p in (str(ABL_DIR), str(DEPTH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from a2_support import svd6ica1 as _svd  # noqa: E402
from multimag_v3_features import BG2D_CACHE_DIR, V3_FEAT_VERSION, _pack_arm_2d, bg2d_key  # noqa: E402
import seq12_background as BG  # noqa: E402

PLUS8X_CSV = Path(r"E:\Proc_data\合成全息图\multimag_v3_plus8x_20261219\frames12_multimag_v3_plus8x.csv")
LOWDN_CSV = Path(r"E:\Proc_data\合成全息图\multimag_v3_plus8x_20261219\frames12_lowdn_stress_test.csv")
RES_DIR = Path(r"E:\processing program\codexing file\multimag_v3_plus8x_ft20261219\bg_ablation_600")

ALL_METHODS = ("B1", "B2a", "B2b", "B3", "B4", "B5", "B6")
METHOD_NAMES = {
    "B0": "legacy_seq12_pod2",
    "B1": "repaired_pod4",
    "B2a": "repaired_pod4_ica1",
    "B2b": "repaired_pod6_ica1",
    "B3": "repaired_rpca",
    "B4": "repaired_band_log_pod6",
    "B5": "repaired_pod4_dngate",
    "B6": "repaired_pod4_dngate_12_35",
}


def _avg_pool_reflect(x: torch.Tensor, k: int) -> torch.Tensor:
    """Reflect-padded box blur on (H, W) or (B, H, W) tensor to prevent dark border artifacts."""
    p = k // 2
    if x.ndim == 2:
        xp = F.pad(x[None, None], (p, p, p, p), mode="reflect")
        return F.avg_pool2d(xp, k, stride=1, padding=0)[0, 0]
    xp = F.pad(x.unsqueeze(1), (p, p, p, p), mode="reflect")
    return F.avg_pool2d(xp, k, stride=1, padding=0).squeeze(1)


def _res4_exact(tgt: torch.Tensor, bg_t: torch.Tensor, rel_t: torch.Tensor) -> torch.Tensor:
    denom = torch.clamp(bg_t - 20.0, min=12.0)
    signed = torch.where(rel_t > 0, (tgt - bg_t) / denom, torch.zeros_like(tgt))
    pos = torch.clamp(signed, min=0.0)
    neg = torch.clamp(-signed, min=0.0)
    avail = (rel_t > 0).float()
    return torch.stack((neg, pos, rel_t, avail), dim=0).to(torch.float16)


def _cap_mask_fraction(score: torch.Tensor, mask: torch.Tensor, border: torch.Tensor, max_frac: float, q_keep: float) -> torch.Tensor:
    if float(mask.float().mean().item()) <= max_frac:
        return mask
    vals = score[border]
    thr = vals.quantile(q_keep)
    return (score > thr) & border


@torch.no_grad()
def build_protection_repaired(
    tgt: torch.Tensor,
    stack: torch.Tensor,
    pitch_um: float,
    *,
    border_px: int = 8,
    sat_lo: float = 4.0,
    sat_hi: float = 254.5,
    min_support: int = 4,
    probe_stride: int = 4,
    min_probes: int = 200,
    probe_stable_quantile: float = 0.5,
    probe_agree_k: float = 3.0,
    probe_agree_floor_dn: float = 4.0,
    vst_dark_slow: bool = False,
    vst_mode: str = "none",
) -> dict:
    """Repaired multi-mag reference & target protection preventing CF4/8x sup0 blackout."""
    R, h, w = stack.shape
    dev = stack.device
    border = BG._border_mask(h, w, border_px, dev)
    sat_ok_stack = (stack > sat_lo) & (stack < sat_hi)
    sat_ok_t = (tgt > sat_lo) & (tgt < sat_hi)

    # Initial robust temporal median & MAD across references
    med0 = stack.median(dim=0).values
    mad0 = (stack - med0[None]).abs().median(dim=0).values * 1.4826
    sigma_bg = float(mad0[border].median().clamp_min(1.0).item())

    # Multi-scale stationary dark-core protection:
    # catches BOTH small compact cores (lp25) AND 30-175 px giant slow opaque particles (huge-safe lp115+lp285),
    # while capping coverage strictly to prevent CF4/8x sup0 blackout!
    lp25 = _avg_pool_reflect(med0, 25)
    lp115 = _avg_pool_reflect(med0, 115)
    lp285 = _avg_pool_reflect(med0, 285)
    bg_env = 0.25 * lp115 + 0.75 * lp285
    vst = torch.sqrt(torch.clamp(bg_env - 12.0, min=12.0))

    d_fine = (lp25 - med0).clamp_min(0.0) * border.float()
    if vst_mode == "bright_matched":
        bright_scale = (lp25.clamp_min(12.0) / 100.0).clamp(0.35, 1.0)
        thr_fine_map = torch.maximum(7.0 * bright_scale, 4.5 * sigma_bg * bright_scale)
        slow_fine = (d_fine > thr_fine_map) & border
        if float(slow_fine.float().mean().item()) > 0.08:
            score_f = d_fine / thr_fine_map.clamp_min(1.0)
            thr_qf = float(score_f[border].quantile(0.92).item())
            slow_fine = (score_f > max(1.0, thr_qf)) & border
    elif vst_dark_slow:
        local_sig = mad0.clamp_min(0.8) * (0.5 + 0.5 * torch.sqrt(lp25.clamp_min(12.0) / 100.0))
        thr_fine_map = torch.maximum(
            3.0 * (lp25.clamp_min(12.0) / 60.0).clamp(0.45, 1.25),
            3.8 * local_sig,
        )
        slow_fine = (d_fine > thr_fine_map) & border
        if float(slow_fine.float().mean().item()) > 0.08:
            score_f = d_fine / thr_fine_map.clamp_min(1.0)
            thr_qf = float(score_f[border].quantile(0.92).item())
            slow_fine = (score_f > max(1.0, thr_qf)) & border
    else:
        thr_fine = max(7.0, 4.5 * sigma_bg)
        slow_fine = (d_fine > thr_fine) & border
        if float(slow_fine.float().mean().item()) > 0.08:
            thr_q = float(d_fine[border].quantile(0.92).item())
            slow_fine = (d_fine > max(thr_fine, thr_q)) & border

    d_broad = (bg_env - med0).clamp_min(0.0) * border.float()
    thr_broad = torch.clamp(1.6 * vst, min=12.0)
    slow_broad = (d_broad > thr_broad) & (med0 < 0.72 * bg_env) & border
    if float(slow_broad.float().mean().item()) > 0.14:
        score_b = d_broad / vst.clamp_min(1.0)
        thr_qb = float(score_b[border].quantile(0.86).item())
        slow_broad = (score_b > thr_qb) & (med0 < 0.72 * bg_env) & border

    slow_core = slow_fine | slow_broad
    ring_px = min(max(2, int(round(12.0 / max(float(pitch_um), 1e-3)))), 4)
    slow_fp = BG._dilate_bool(slow_core, ring_px)
    if float(slow_fp.float().mean().item()) > 0.35:
        ring_px = max(1, ring_px - 2)
        slow_fp = BG._dilate_bool(slow_core, ring_px)

    # Upper-envelope transient moving-particle protection (avoids eating dark moving particles)
    q75 = torch.quantile(stack, 0.75, dim=0)
    thr_mov = max(7.0, 4.5 * sigma_bg)
    ad_dark = (q75[None] - stack).clamp_min(0.0)
    raw_mov = (ad_dark > thr_mov) & border[None]
    ref_protect = []
    for i in range(R):
        mi = BG._dilate_bool(raw_mov[i], 2)
        if float(mi.float().mean().item()) > 0.25:
            mi_core = _cap_mask_fraction(ad_dark[i], raw_mov[i], border, 0.08, 0.94)
            mi = BG._dilate_bool(mi_core, 1)
        ref_protect.append(slow_fp | mi)
    pm = torch.stack(ref_protect, dim=0)
    valid = sat_ok_stack & (~pm) & border[None]
    n_eff = valid.sum(0)

    # Protected robust stats & healed trimmed temporal mean
    # Crucially: exclude slow_fp cores from seeding _spatial_heal so giant dark cores fill from true bg!
    med, mad, cnt = BG._safe_median_over_valid(stack, valid)
    tmean = BG._trimmed_mean(
        stack.reshape(R, -1), valid.reshape(R, -1),
        med.reshape(-1), mad.reshape(-1), cnt.reshape(-1),
        2.5, min_support,
    ).reshape(h, w)
    heal_support = (n_eff >= 2) & (~slow_fp)
    if int(heal_support.sum().item()) < 500:
        heal_support = n_eff > 0
    healed_mean = BG._spatial_heal(tmean, heal_support)

    # Target transient moving-particle protection
    ad_t_dark = (q75 - tgt).clamp_min(0.0)
    raw_tmov = (ad_t_dark > thr_mov) & border
    tmov = BG._dilate_bool(raw_tmov, 2)
    if float(tmov.float().mean().item()) > 0.25:
        tmov = BG._dilate_bool(_cap_mask_fraction(ad_t_dark, raw_tmov, border, 0.08, 0.94), 1)
    target_protect = slow_fp | tmov

    # Target background probes
    probe_base = (~target_protect) & sat_ok_t & border & (n_eff >= min_support)
    probe_all = probe_base
    if int(probe_base.sum().item()) >= min_probes:
        mad_q = mad[probe_base].quantile(probe_stable_quantile)
        agree = (tgt - healed_mean).abs() <= (probe_agree_k * mad + probe_agree_floor_dn)
        stable = probe_base & (mad <= mad_q) & agree
        if int(stable.sum().item()) >= min_probes:
            probe_all = stable
        else:
            probe_all = probe_base & agree
    stride = probe_stride if int(probe_all[::probe_stride, ::probe_stride].sum().item()) >= min_probes else 2
    probe = torch.zeros_like(probe_all)
    probe[::stride, ::stride] = probe_all[::stride, ::stride]
    if int(probe.sum().item()) < min_probes:
        probe = probe_all
    n_probes = int(probe.sum().item())

    return {
        "valid": valid,
        "pm": pm,
        "n_eff": n_eff,
        "border": border,
        "sat_ok_t": sat_ok_t,
        "med": med,
        "mad": mad,
        "cnt": cnt,
        "healed_mean": healed_mean,
        "slow_core": slow_core,
        "slow_fp": slow_fp,
        "target_protect": target_protect,
        "probe": probe,
        "n_probes": n_probes,
        "ring_px": ring_px,
        "sigma_bg": sigma_bg,
        "slow_core_frac": float(slow_core.float().mean().item()),
        "slow_fp_frac": float(slow_fp.float().mean().item()),
        "sup0_frac": float((n_eff == 0).float().mean().item()),
        "ref_prot_frac_mean": float(pm.float().mean().item()),
    }


def _select_physical_ica_map(
    resid_flat: torch.Tensor,
    valid: torch.Tensor,
    pm: torch.Tensor,
    cf_flat: torch.Tensor,
    residual_rank: int,
    h: int,
    w: int,
    *,
    ica_seed: int = 0,
    min_enrichment: float = 1.12,
    max_protect_fraction: float = 0.35,
    min_broadness: float = 0.22,
    min_score: float = 0.02,
) -> Tuple[Optional[torch.Tensor], dict]:
    """Run FastICA on masked residual subspace and pick 1 map using physical criteria."""
    R = resid_flat.shape[0]
    dev = resid_flat.device
    rv_modes, rv_coeff, rv_info = _svd._gram_svd(resid_flat, min(residual_rank, max(1, R - 1)))
    rvals = rv_info["values"].detach().cpu().numpy()
    eff = int(np.sum(rvals > max(1e-9, rvals[0] * 1e-4))) if len(rvals) else 0
    r = int(min(residual_rank, max(0, eff)))
    meta = {"requested_r": residual_rank, "used_r": r, "accepted": False}
    if r < 1:
        return None, meta

    y = rv_coeff[:, :r].detach().float().cpu().numpy()
    try:
        if r == 1:
            src = y / (np.std(y, axis=0, keepdims=True) + 1e-9)
            mix_t = np.ones((1, 1), dtype=np.float32)
            meta["converged"] = True
        else:
            import warnings
            from sklearn.decomposition import FastICA
            from sklearn.exceptions import ConvergenceWarning
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                ica = FastICA(
                    n_components=r, whiten="unit-variance", random_state=ica_seed,
                    max_iter=400, tol=1e-4, algorithm="parallel",
                )
                src = ica.fit_transform(y)
            mix_t = ica.mixing_.T.astype(np.float32)
            meta["converged"] = bool(ica.n_iter_ < ica.max_iter)

        mix_gpu = torch.from_numpy(mix_t).to(device=dev, dtype=torch.float32)
        maps_gpu = mix_gpu @ rv_modes[:r]  # (r, N)

        union_np = (valid.float().mean(dim=0) > 0.5).cpu().numpy()
        prot_np = (pm.float().mean(dim=0) > 0.5).cpu().numpy()
        if union_np.sum() < 100:
            meta["reject_reason"] = "small_valid_union"
            return None, meta

        var_np = torch.var(cf_flat, dim=0).reshape(h, w).cpu().numpy()
        cut = float(np.quantile(var_np[union_np], 0.75))
        flame_np = union_np & (var_np >= cut)
        area_frac = float(flame_np.sum() / max(union_np.sum(), 1))

        scores = []
        maps_np = maps_gpu.reshape(r, h, w).cpu().numpy()
        for j in range(r):
            m = maps_np[j]
            rms = float(np.sqrt(np.mean(m[union_np] ** 2)) + 1e-9)
            m_n = m / rms
            es = cv2.GaussianBlur(m_n, (0, 0), 5.0)
            gy, gx = np.gradient(es)
            grad = float(np.mean(np.hypot(gx, gy)))
            sc = float(np.sqrt(np.mean(es ** 2)) + 1e-12)
            broad = 1.0 / (1.0 + grad / (sc / 24.0 + 1e-9))
            tot = float(np.sum(m_n ** 2))
            fl = float(np.sum(m_n[flame_np] ** 2) / (tot + 1e-12))
            enrich = fl / max(area_frac, 1e-6)
            pr = float(np.sum(m_n[prot_np] ** 2) / (tot + 1e-12))
            c = src[:, j]
            smooth = float(np.mean(np.abs(np.diff(c))) / (np.std(c) + 1e-9))
            score = enrich * broad * max(0.0, 1.0 - min(1.0, pr / 0.25)) / (1.0 + 0.6 * smooth)
            scores.append((score, j, enrich, pr, broad, rms))

        scores.sort(key=lambda x: x[0], reverse=True)
        best_score, best_j, best_enr, best_pr, best_br, best_rms = scores[0]
        meta["best"] = {
            "score": round(best_score, 4),
            "enrichment": round(best_enr, 3),
            "protect_frac": round(best_pr, 3),
            "broadness": round(best_br, 3),
        }
        if (
            best_enr > min_enrichment
            and best_pr < max_protect_fraction
            and best_br > min_broadness
            and best_score > min_score
        ):
            phi = maps_gpu[best_j] / max(best_rms, 1e-9)
            meta["accepted"] = True
            return phi, meta
        meta["reject_reason"] = "physical_criteria"
        return None, meta
    except Exception as exc:
        meta["error"] = f"{type(exc).__name__}: {exc}"
        return None, meta


def _fit_gappy_pod(
    cf_obs: torch.Tensor,
    valid_flat: torch.Tensor,
    tgt_flat: torch.Tensor,
    mean_flat: torch.Tensor,
    pidx: torch.Tensor,
    rank: int,
    *,
    svd_iters: int = 2,
    ridge: float = 1e-4,
    robust_rounds: int = 3,
    max_coeff_ratio: float = 6.0,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor, dict, bool]:
    cf = torch.where(valid_flat, cf_obs, torch.zeros_like(cf_obs))
    for _ in range(max(0, svd_iters)):
        modes_i, coeff_i, _ = _svd._gram_svd(cf, rank)
        cf = torch.where(valid_flat, cf_obs, coeff_i @ modes_i)
    modes_f, coeff_f, info = _svd._gram_svd(cf, rank)
    x = torch.cat([torch.ones((int(pidx.sum().item()), 1), device=cf.device), modes_f[:, pidx].T], dim=1)
    y = tgt_flat[pidx] - mean_flat[pidx]
    beta, fit_meta = BG._robust_ridge_fit(x, y, ridge, robust_rounds)
    pred = x[:, 1:] @ beta[1:]
    y_std = float(y.std().clamp_min(1.0).item())
    ok = bool(torch.isfinite(beta).all()) and float(pred.std().item()) <= max_coeff_ratio * y_std
    fit_meta["pred_std"] = float(pred.std().item())
    fit_meta["y_std"] = y_std
    sv = info["values"].detach().float().cpu().numpy()
    fit_meta["explained"] = float(sv[:rank].sum() / max(float(sv.sum()), 1e-9))
    if not ok:
        return None, modes_f, coeff_f, cf, fit_meta, False
    bg_flat = mean_flat + float(beta[0].item()) + (beta[1:] @ modes_f)
    return bg_flat, modes_f, coeff_f, cf, fit_meta, True


def _fit_rpca_ialm_gpu(
    M_obs: torch.Tensor,
    valid_flat: torch.Tensor,
    *,
    lam_scale: float = 1.0,
    max_iter: int = 25,
    tol: float = 1e-4,
) -> Tuple[torch.Tensor, torch.Tensor, dict]:
    """Fast GPU gappy Inexact ALM RPCA: M = L + S for short stack (R, N)."""
    R, N = M_obs.shape
    dev = M_obs.device
    M0 = torch.where(valid_flat, M_obs, torch.zeros_like(M_obs))
    lam = float(lam_scale) / math.sqrt(float(N))

    # Spectral norm via small R x R Gram matrix
    g0 = M0 @ M0.T
    ev0 = torch.linalg.eigvalsh(g0).clamp_min(0.0)
    norm_two = float(torch.sqrt(ev0.max()).item())
    norm_inf = float(M0.abs().max().item()) / max(lam, 1e-12)
    dual_norm = max(norm_two, norm_inf, 1e-6)
    norm_f = float(torch.norm(M0).item()) + 1e-9

    Y = M0 / dual_norm
    mu = 1.25 / max(norm_two, 1e-6)
    rho = 1.5
    L = torch.zeros_like(M0)
    S = torch.zeros_like(M0)
    M_eff = M0
    iters_run = 0
    rel_err = 1.0

    for it in range(1, max_iter + 1):
        iters_run = it
        # Low-rank SVD shrinkage via R x R Gram matrix
        W = M_eff - S + (Y / mu)
        G = W @ W.T
        evals, evecs = torch.linalg.eigh(G)
        svals = torch.sqrt(evals.clamp_min(0.0))
        inv_s = torch.where(svals > 1e-8, 1.0 / svals.clamp_min(1e-8), torch.zeros_like(svals))
        s_shrunk = torch.clamp(svals - (1.0 / mu), min=0.0)
        # L = U diag(s_shrunk) U^T W = U diag(s_shrunk / s) U^T W
        coeff = evecs @ torch.diag(s_shrunk * inv_s) @ evecs.T
        L = coeff @ W

        # Update missing entries to current low-rank background L
        M_eff = torch.where(valid_flat, M_obs, L)

        # Sparse shrinkage on observed entries only
        T = M_eff - L + (Y / mu)
        thr = lam / mu
        S_new = torch.sign(T) * torch.clamp(T.abs() - thr, min=0.0)
        S = torch.where(valid_flat, S_new, torch.zeros_like(S_new))

        Z = M_eff - L - S
        Y = Y + mu * Z
        mu = min(mu * rho, 1e7)

        rel_err = float(torch.norm(Z).item()) / norm_f
        if rel_err < tol:
            break

    s_obs_nz = float(((S.abs() > 0.5) & valid_flat).float().sum().item() / valid_flat.float().sum().clamp_min(1.0).item())
    return L, S, {"iters": iters_run, "rel_err": round(rel_err, 5), "s_nz_frac": round(s_obs_nz, 4), "lam_scale": lam_scale}


@torch.no_grad()
def estimate_bg_method(
    method: str,
    target: np.ndarray,
    references: List[np.ndarray],
    pitch_um: float,
    group: str,
    device: torch.device,
    *,
    rpca_lam_scale: float = 1.0,
) -> dict:
    assert method in ALL_METHODS, f"Unknown method: {method}"
    t0 = time.perf_counter()
    h, w = target.shape
    R = len(references)
    N = h * w
    tgt = torch.as_tensor(target, dtype=torch.float32, device=device)
    stack = torch.stack([torch.as_tensor(r, dtype=torch.float32, device=device) for r in references], dim=0)

    prot = build_protection_repaired(
        tgt, stack, pitch_um,
        vst_dark_slow=(method == "B5"),
        vst_mode=("bright_matched" if method == "B6" else "none"),
    )
    valid = prot["valid"]
    n_eff = prot["n_eff"]
    sat_ok_t = prot["sat_ok_t"]
    healed_mean = prot["healed_mean"]
    probe = prot["probe"]
    n_probes = prot["n_probes"]
    pidx = probe.reshape(-1)
    valid_flat = valid.reshape(R, N)
    mean_flat = healed_mean.reshape(-1)
    tgt_flat = tgt.reshape(-1)
    stack_flat = stack.reshape(R, N)
    ne = n_eff.float()

    # Shared static arm
    if n_probes >= 200:
        static_offset = float((tgt - healed_mean)[probe].median().item())
        static_status = "static"
    else:
        static_offset = 0.0
        static_status = "raw_fallback_low_probes"
    bg_static = torch.clamp(healed_mean + static_offset, 0.0, 255.0)
    low_static = torch.where(
        ne >= 4.0, torch.ones_like(ne),
        torch.where(ne >= 1.0, 0.35 + (1.0 - 0.35) * (ne - 1.0) / 3.0, torch.zeros_like(ne)),
    )
    rel_static = torch.where(sat_ok_t, low_static, torch.zeros_like(low_static))
    if static_status != "static":
        rel_static = torch.zeros_like(rel_static)

    # Method-specific dynamic arm
    bg_pod = bg_static
    pod_status = "raw_fallback_low_probes"
    extra_diag: dict = {}

    if n_probes >= 200:
        cf_obs = stack_flat - mean_flat[None]

        if method in ("B1", "B5", "B6"):
            bg_flat, _, _, _, fm, ok = _fit_gappy_pod(cf_obs, valid_flat, tgt_flat, mean_flat, pidx, rank=4, ridge=1e-4)
            extra_diag.update(fm)
            if ok and bg_flat is not None:
                bg_pod = torch.clamp(bg_flat.reshape(h, w), 0.0, 255.0)
                pod_status = {
                    "B1": "repaired_pod4",
                    "B5": "repaired_pod4_dngate",
                    "B6": "repaired_pod4_dngate_12_35",
                }[method]
            else:
                pod_status = "pod_fallback_static"

        elif method in ("B2a", "B2b"):
            p_rank = 4 if method == "B2a" else min(6, max(2, R - 2))
            p_ridge = 1e-4 if method == "B2a" else 1e-3
            r_rank = min(4, max(1, R - 1 - p_rank)) if method == "B2a" else min(3, max(1, R - 1 - p_rank))
            bg_flat, modes_f, coeff_f, cf_filled, fm, ok = _fit_gappy_pod(
                cf_obs, valid_flat, tgt_flat, mean_flat, pidx, rank=p_rank, ridge=p_ridge
            )
            extra_diag.update(fm)
            if ok and bg_flat is not None and modes_f is not None and coeff_f is not None:
                pod_status = f"repaired_pod{p_rank}"
                resid = torch.where(valid_flat, cf_filled - coeff_f @ modes_f, torch.zeros_like(cf_filled))
                rvals_obs = resid[valid_flat]
                rscale = float((rvals_obs.abs().median() * 1.4826).clamp_min(0.5).item()) if rvals_obs.numel() > 100 else 1.0
                resid = torch.clamp(resid, -6.0 * rscale, 6.0 * rscale)
                phi, ica_meta = _select_physical_ica_map(
                    resid, valid, prot["pm"], cf_filled, r_rank, h, w
                )
                extra_diag["ica"] = ica_meta
                if phi is not None:
                    diff_p = (tgt_flat - bg_flat)[pidx]
                    phi_p = phi[pidx]
                    # Tukey-robust scalar projection of residual onto phi
                    w_t = torch.ones_like(diff_p)
                    c_t = 0.0
                    for _ in range(3):
                        den = (phi_p * phi_p * w_t).sum().clamp_min(1e-9)
                        c_t = float(((diff_p * phi_p * w_t).sum() / den).item())
                        r_t = diff_p - c_t * phi_p
                        sc_t = (r_t.abs().median() * 1.4826).clamp_min(0.7)
                        u_t = (r_t / (4.685 * sc_t)).clamp(-1.0, 1.0)
                        w_t = (1.0 - u_t * u_t).square()
                    y_std = max(float(fm["y_std"]), 1.0)
                    if math.isfinite(c_t) and abs(c_t) <= 4.0 * y_std:
                        bg_flat = bg_flat + c_t * phi
                        pod_status = f"repaired_pod{p_rank}_ica1"
                        extra_diag["ica"]["c_t"] = round(c_t, 4)
                    else:
                        extra_diag["ica"]["accepted"] = False
                        extra_diag["ica"]["reject_reason"] = "coeff_bound"
                bg_pod = torch.clamp(bg_flat.reshape(h, w), 0.0, 255.0)
            else:
                pod_status = "pod_fallback_static"

        elif method == "B3":
            L_low, _, rpca_meta = _fit_rpca_ialm_gpu(cf_obs, valid_flat, lam_scale=rpca_lam_scale)
            extra_diag["rpca"] = rpca_meta
            rank_l = min(4, max(1, R - 2))
            modes_l, _, info_l = _svd._gram_svd(L_low, rank_l)
            sv_l = info_l["values"].detach().float().cpu().numpy()
            extra_diag["explained"] = float(sv_l[:rank_l].sum() / max(float(sv_l.sum()), 1e-9))
            x = torch.cat([torch.ones((int(pidx.sum().item()), 1), device=device), modes_l[:, pidx].T], dim=1)
            y = tgt_flat[pidx] - mean_flat[pidx]
            beta, fm = BG._robust_ridge_fit(x, y, 1e-4, 3)
            extra_diag.update(fm)
            pred = x[:, 1:] @ beta[1:]
            y_std = float(y.std().clamp_min(1.0).item())
            if bool(torch.isfinite(beta).all()) and float(pred.std().item()) <= 6.0 * y_std:
                bg_flat = mean_flat + float(beta[0].item()) + (beta[1:] @ modes_l)
                bg_pod = torch.clamp(bg_flat.reshape(h, w), 0.0, 255.0)
                pod_status = "repaired_rpca_rank4"
            else:
                pod_status = "rpca_fallback_static"

        elif method == "B4":
            eps = 12.0
            log_stack = torch.log(stack.clamp(0.0, 255.0) + eps)
            log_tgt = torch.log(tgt.clamp(0.0, 255.0) + eps)
            l_low = _avg_pool_reflect(log_stack, 31)
            l_high = log_stack - l_low

            # Static high-frequency optical pattern (particles cannot leak into high-rank modes!)
            # Seed _spatial_heal with non-slow_fp valid pixels so slow opaque cores heal from true bg!
            h_sup = (n_eff >= 2) & (~prot["slow_fp"])
            if int(h_sup.sum().item()) < 500:
                h_sup = n_eff > 0
            lh_med, lh_mad, lh_cnt = BG._safe_median_over_valid(l_high, valid)
            lh_tm = BG._trimmed_mean(
                l_high.reshape(R, N), valid_flat,
                lh_med.reshape(-1), lh_mad.reshape(-1), lh_cnt.reshape(-1),
                2.5, 4,
            ).reshape(h, w)
            l_high_static = BG._spatial_heal(lh_tm, h_sup)

            # Low-frequency temporal mean + Rank-6 gappy POD strictly on low-freq band
            ll_med, ll_mad, ll_cnt = BG._safe_median_over_valid(l_low, valid)
            ll_tm = BG._trimmed_mean(
                l_low.reshape(R, N), valid_flat,
                ll_med.reshape(-1), ll_mad.reshape(-1), ll_cnt.reshape(-1),
                2.5, 4,
            ).reshape(h, w)
            ll_mean = BG._spatial_heal(ll_tm, h_sup).reshape(-1)
            ll_cf = l_low.reshape(R, N) - ll_mean[None]
            lt_low = _avg_pool_reflect(log_tgt, 31).reshape(-1)
            p_rank = min(6, max(2, R - 2))
            b_low_flat, _, _, _, fm, ok = _fit_gappy_pod(
                ll_cf, valid_flat, lt_low, ll_mean, pidx, rank=p_rank, ridge=1e-3, max_coeff_ratio=6.0
            )
            extra_diag.update(fm)
            if ok and b_low_flat is not None:
                bg_log = b_low_flat.reshape(h, w) + l_high_static
                bg_pod = torch.clamp(torch.exp(bg_log.clamp(-2.0, 6.0)) - eps, 0.0, 255.0)
                pod_status = f"repaired_band_log_pod{p_rank}"
            else:
                bg_pod = torch.clamp(torch.exp((ll_mean.reshape(h, w) + l_high_static).clamp(-2.0, 6.0)) - eps, 0.0, 255.0)
                pod_status = "band_log_fallback_static"

    low_pod = torch.where(
        ne >= 4.0, torch.ones_like(ne),
        torch.where(ne >= 1.0, 0.55 + (1.0 - 0.55) * (ne - 1.0) / 3.0, torch.full_like(ne, 0.35)),
    )
    rel_pod = torch.where(sat_ok_t, low_pod, torch.zeros_like(low_pod))
    if pod_status.startswith("raw_fallback"):
        rel_pod = torch.zeros_like(rel_pod)
    elif "fallback_static" in pod_status and method != "B4":
        rel_pod = rel_static

    # Soft low-DN reliability gate for B4/B5/B6 (prevents dark-zone shot-noise amplification)
    if method == "B4":
        dn_gate_p = ((bg_pod - 10.0) / 25.0).clamp(0.15, 1.0)
        dn_gate_s = ((bg_static - 10.0) / 25.0).clamp(0.15, 1.0)
        rel_pod = rel_pod * dn_gate_p
        rel_static = rel_static * dn_gate_s
    elif method == "B5":
        dn_gate_p = ((bg_pod - 18.0) / 37.0).clamp(0.0, 1.0).pow(1.5)
        dn_gate_s = ((bg_static - 18.0) / 37.0).clamp(0.0, 1.0).pow(1.5)
        rel_pod = rel_pod * dn_gate_p
        rel_static = rel_static * dn_gate_s
    elif method == "B6":
        dn_gate_p = ((bg_pod - 12.0) / 23.0).clamp(0.0, 1.0).pow(1.5)
        dn_gate_s = ((bg_static - 12.0) / 23.0).clamp(0.0, 1.0).pow(1.5)
        rel_pod = rel_pod * dn_gate_p
        rel_static = rel_static * dn_gate_s

    res_static = _res4_exact(tgt, bg_static, rel_static)
    res_pod = _res4_exact(tgt, bg_pod, rel_pod)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    diag = {
        "method": method,
        "method_name": METHOD_NAMES[method],
        "n_refs": R,
        "ring_px": prot["ring_px"],
        "sigma_bg": round(prot["sigma_bg"], 3),
        "slow_core_frac": round(prot["slow_core_frac"], 4),
        "slow_fp_frac": round(prot["slow_fp_frac"], 4),
        "sup0_frac": round(prot["sup0_frac"], 4),
        "ref_prot_frac_mean": round(prot["ref_prot_frac_mean"], 4),
        "probes": n_probes,
        "static_status": static_status,
        "pod_status": pod_status,
        "ms": round(dt_ms, 2),
        **extra_diag,
    }
    return {
        "static": {"status": static_status, "bg": bg_static, "reliability": rel_static, "res4": res_static},
        "pod": {"status": pod_status, "bg": bg_pod, "reliability": rel_pod, "res4": res_pod},
        "phys_aux": {
            "mad": prot["mad"].clamp(0.0, 255.0),
            "n_eff_frac": (prot["n_eff"].float() / max(R, 1)).clamp(0.0, 1.0),
        },
        "diagnostics": diag,
    }


def _load_clips(csv_path: Path) -> Tuple[List[dict], Dict[str, List[dict]]]:
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8-sig")))
    clips: Dict[str, List[dict]] = {}
    for r in rows:
        clips.setdefault(r["clip_id"], []).append(r)
    for k in clips:
        clips[k].sort(key=lambda r: int(r["offset"]))
    return rows, clips


@torch.no_grad()
def run_prescreen(rpca_lam_scale: float = 1.0) -> dict:
    """Stage 0 offline physics pre-screen: 20 stratified anchors (CF2/CF3/CF4/M8X/CF4_LOWDN)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p8_rows, p8_clips = _load_clips(PLUS8X_CSV)
    ld_rows, ld_clips = _load_clips(LOWDN_CSV)

    sample_spec = [
        ("CF2", p8_rows, p8_clips, "test", 4),
        ("CF3", p8_rows, p8_clips, "test", 4),
        ("CF4", p8_rows, p8_clips, "test", 4),
        ("M8X", p8_rows, p8_clips, "test", 4),
        ("CF4_LOWDN", ld_rows, ld_clips, "test", 4),
    ]
    samples = []
    for grp, rows, clips, sp, k in sample_spec:
        cands = [r for r in rows if r["split"] == sp and r["role"] == "target_anchor" and r["optical_group"] == grp]
        cands.sort(key=lambda r: (r["clip_id"], int(r["offset"])))
        step = max(1, len(cands) // k)
        for r in cands[::step][:k]:
            samples.append((grp, r, clips[r["clip_id"]]))

    print(f"=== STAGE 0 PHYSICS PRE-SCREEN ({len(samples)} anchors, rpca_lam={rpca_lam_scale}) ===", flush=True)
    methods_all = ("B0",) + ALL_METHODS
    acc: Dict[str, Dict[str, List[dict]]] = {m: {} for m in methods_all}

    for i, (grp, trow, crows) in enumerate(samples, 1):
        offs = [int(r["offset"]) for r in crows]
        toff = int(trow["offset"])
        ref_offs, _ = BG.reference_offsets(offs, toff)
        by_off = {int(r["offset"]): r for r in crows}
        obs = BG._read_gray(trow["observed_path"])
        raw_pre = BG._read_gray(trow["raw_id"]) if (trow.get("raw_id") and Path(trow["raw_id"]).is_file()) else None
        refs = [BG._read_gray(by_off[o]["observed_path"]) for o in ref_offs]
        pitch = float(trow["pitch"])
        h, w = obs.shape

        # Build GT particle mask + background mask (far from GT)
        lbl = json.loads(Path(trow["label_path"]).read_text(encoding="utf-8-sig"))
        parts = [p for p in lbl["particles"] if abs(float(p["z_mm"])) < 100.0]
        gt_mask = np.zeros((h, w), dtype=np.uint8)
        gt_pts = []
        for p in parts:
            cx, cy = int(round(float(p["x_px"]))), int(round(float(p["y_px"])))
            d_px = float(p["diameter_um"]) / pitch
            if 0 <= cx < w and 0 <= cy < h:
                cv2.circle(gt_mask, (cx, cy), max(4, int(round(d_px * 0.6 + 12))), 1, -1)
                if d_px >= 4.0:
                    gt_pts.append((cx, cy, d_px))
        bg_eval_mask = (gt_mask == 0)
        bg_eval_mask[:8, :] = False; bg_eval_mask[-8:, :] = False
        bg_eval_mask[:, :8] = False; bg_eval_mask[:, -8:] = False

        # Exact synthetic injection dark-core signal map: raw_pre_roi - obs (positive = dark particle)
        obs_f = obs.astype(np.float32)
        if raw_pre is not None and raw_pre.shape != obs_f.shape:
            try:
                roi_vals = json.loads(trow.get("roi", "")) if trow.get("roi") else None
                if isinstance(roi_vals, (list, tuple)) and len(roi_vals) >= 2:
                    rx0, ry0 = int(roi_vals[0]), int(roi_vals[1])
                    if ry0 + h <= raw_pre.shape[0] and rx0 + w <= raw_pre.shape[1]:
                        raw_pre = raw_pre[ry0:ry0 + h, rx0:rx0 + w]
            except Exception:
                pass
        true_inj_delta = (raw_pre.astype(np.float32) - obs_f) if (raw_pre is not None and raw_pre.shape == obs_f.shape) else None

        for m in methods_all:
            if m == "B0":
                t0 = time.perf_counter()
                res = BG.background_for_clip_rows(crows, toff, cfg=BG.BGConfig(rank=2), device=device)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                bg_pod_np = np.asarray(res["pod"]["bg"], dtype=np.float32)
                sup0 = float(res["diagnostics"]["support_zero_frac"])
                ica_ok = None
                s_nz = None
            else:
                res = estimate_bg_method(m, obs, refs, pitch, grp, device, rpca_lam_scale=rpca_lam_scale)
                dt_ms = float(res["diagnostics"]["ms"])
                bg_pod_np = res["pod"]["bg"].detach().cpu().numpy().astype(np.float32)
                sup0 = float(res["diagnostics"]["sup0_frac"])
                ica_ok = bool(res["diagnostics"]["ica"]["accepted"]) if "ica" in res["diagnostics"] else None
                s_nz = res["diagnostics"]["rpca"]["s_nz_frac"] if "rpca" in res["diagnostics"] else None

            diff_bg = (bg_pod_np - obs_f)[bg_eval_mask]
            bg_mad = float(np.median(np.abs(diff_bg)) * 1.4826) if diff_bg.size else float("nan")

            # Measure synthetic GT contrast retention against raw_pre - obs (local 5x5 peak around GT center)
            # Without artificial frame_off inflation (so B0's -56 DN shadow bias isn't hidden!)
            ret_vals = []
            if true_inj_delta is not None and gt_pts:
                est_delta = bg_pod_np - obs_f
                for cx, cy, _ in gt_pts:
                    y0, y1 = max(0, cy - 2), min(h, cy + 3)
                    x0, x1 = max(0, cx - 2), min(w, cx + 3)
                    t_pk = float(true_inj_delta[y0:y1, x0:x1].max())
                    if t_pk >= 6.0:
                        e_pk = float(est_delta[y0:y1, x0:x1].max())
                        ret_vals.append(e_pk / t_pk)
            gt_ret = float(np.median(ret_vals) * 100.0) if ret_vals else float("nan")

            acc[m].setdefault(grp, []).append({
                "sup0_pct": sup0 * 100.0,
                "bg_mad_dn": bg_mad,
                "gt_ret_pct": gt_ret,
                "ms": dt_ms,
                "ica_ok": ica_ok,
                "s_nz": s_nz,
            })

    summary = {"rpca_lam_scale": rpca_lam_scale, "by_method": {}}
    print("\n--- SUMMARY (mean across anchors) ---", flush=True)
    header = f"{'Method':6s} | {'CF4 sup0':>8s} | {'8x sup0':>7s} | {'CF4 MAD':>7s} | {'8x MAD':>6s} | {'LDN MAD':>7s} | {'GT Ret%':>7s} | {'ICA%':>5s} | {'ms':>6s}"
    print(header, flush=True)
    for m in methods_all:
        m_dict = {}
        for grp in ("CF2", "CF3", "CF4", "M8X", "CF4_LOWDN"):
            rs = acc[m][grp]
            ica_list = [r["ica_ok"] for r in rs if r["ica_ok"] is not None]
            snz_list = [r["s_nz"] for r in rs if r["s_nz"] is not None]
            m_dict[grp] = {
                "sup0_pct": round(float(np.mean([r["sup0_pct"] for r in rs])), 2),
                "bg_mad_dn": round(float(np.mean([r["bg_mad_dn"] for r in rs])), 2),
                "gt_ret_pct": round(float(np.nanmedian([r["gt_ret_pct"] for r in rs])), 2),
                "ms": round(float(np.mean([r["ms"] for r in rs])), 1),
                "ica_accept_pct": round(100.0 * sum(ica_list) / len(ica_list), 1) if ica_list else None,
                "rpca_s_nz_pct": round(100.0 * float(np.mean(snz_list)), 2) if snz_list else None,
            }
        all_gt = [r["gt_ret_pct"] for g in m_dict for r in acc[m][g] if np.isfinite(r["gt_ret_pct"])]
        all_ms = [r["ms"] for g in m_dict for r in acc[m][g]]
        all_ica = [r["ica_ok"] for g in m_dict for r in acc[m][g] if r["ica_ok"] is not None]
        m_dict["ALL"] = {
            "gt_ret_pct": round(float(np.median(all_gt)), 2) if all_gt else None,
            "ms": round(float(np.mean(all_ms)), 1),
            "ica_accept_pct": round(100.0 * sum(all_ica) / len(all_ica), 1) if all_ica else None,
        }
        summary["by_method"][m] = m_dict
        ica_s = f"{m_dict['ALL']['ica_accept_pct']:4.0f}%" if m_dict["ALL"]["ica_accept_pct"] is not None else "  -  "
        print(
            f"{m:6s} | {m_dict['CF4']['sup0_pct']:7.2f}% | {m_dict['M8X']['sup0_pct']:6.2f}% | "
            f"{m_dict['CF4']['bg_mad_dn']:7.2f} | {m_dict['M8X']['bg_mad_dn']:6.2f} | {m_dict['CF4_LOWDN']['bg_mad_dn']:7.2f} | "
            f"{m_dict['ALL']['gt_ret_pct']:6.2f}% | {ica_s} | {m_dict['ALL']['ms']:6.1f}",
            flush=True,
        )

    RES_DIR.mkdir(parents=True, exist_ok=True)
    out_p = RES_DIR / "stage0_physics_prescreen.json"
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved -> {out_p}", flush=True)
    return summary


@torch.no_grad()
def build_method_bg2d_cache(
    method: str,
    cache_dir: Path,
    *,
    device: torch.device,
    rpca_lam_scale: float = 1.0,
) -> dict:
    """Fast clip-batched 2D background cache builder for all 2,346 anchors."""
    assert method in ALL_METHODS
    cache_dir.mkdir(parents=True, exist_ok=True)
    p8_rows, p8_clips = _load_clips(PLUS8X_CSV)
    ld_rows, ld_clips = _load_clips(LOWDN_CSV)

    tasks: List[Tuple[str, List[dict], List[dict]]] = []
    for cid, crows in sorted(p8_clips.items()):
        anchors = [r for r in crows if r["role"] == "target_anchor" and r["split"] in ("train", "val", "test")]
        if anchors:
            tasks.append((cid, crows, anchors))
    for cid, crows in sorted(ld_clips.items()):
        anchors = [r for r in crows if r["role"] == "target_anchor" and r["split"] == "test"]
        if anchors:
            tasks.append((cid, crows, anchors))

    total_anchors = sum(len(a) for _, _, a in tasks)
    print(f"[{method}] Building clip-batched bg2d cache ({len(tasks)} clips, {total_anchors} anchors) -> {cache_dir}", flush=True)
    t0 = time.perf_counter()
    built = reused = 0
    done = 0
    sup0_by_g: Dict[str, List[float]] = {}
    ica_acc_list: List[bool] = []

    for cid, crows, anchors in tasks:
        # Check if all anchors already exist before reading 12 images from disk
        needed = []
        for trow in anchors:
            key = bg2d_key(crows, int(trow["offset"]))
            cpath = cache_dir / f"bg2d_{key}.pt"
            if cpath.is_file():
                reused += 1
                done += 1
            else:
                needed.append((trow, key, cpath))
        if not needed:
            continue

        # Read clip's 12 images ONCE
        imgs_by_off = {int(r["offset"]): BG._read_gray(r["observed_path"]) for r in crows}
        all_offs = sorted(imgs_by_off.keys())

        for trow, key, cpath in needed:
            toff = int(trow["offset"])
            ref_offs, _ = BG.reference_offsets(all_offs, toff)
            obs = imgs_by_off[toff]
            refs = [imgs_by_off[o] for o in ref_offs]
            pitch = float(trow["pitch"])
            grp = trow["optical_group"]

            res = estimate_bg_method(method, obs, refs, pitch, grp, device, rpca_lam_scale=rpca_lam_scale)
            diag = res["diagnostics"]
            sup0_by_g.setdefault(grp, []).append(float(diag["sup0_frac"]))
            if "ica" in diag:
                ica_acc_list.append(bool(diag["ica"]["accepted"]))

            # Reuse exact legacy neg_u8 (read-only) for train anchors
            neg_u8 = None
            if trow["split"] == "train":
                leg_p = BG2D_CACHE_DIR / f"bg2d_{key}.pt"
                assert leg_p.is_file(), f"Missing legacy neg_u8 cache: {leg_p}"
                leg_d = torch.load(leg_p, map_location="cpu", weights_only=False)
                neg_u8 = leg_d["neg_u8"]

            payload = {
                "version": V3_FEAT_VERSION,
                "method": method,
                "method_name": METHOD_NAMES[method],
                "static": _pack_arm_2d(res["static"]),
                "pod": _pack_arm_2d(res["pod"]),
                "neg_u8": neg_u8,
            }
            tmp = cpath.with_suffix(".pt.tmp")
            torch.save(payload, tmp)
            tmp.replace(cpath)
            built += 1
            done += 1

        if done % 300 < len(needed) or done == total_anchors:
            elapsed = time.perf_counter() - t0
            rate = built / max(elapsed, 1e-6)
            print(f"  [{method}] {done:4d}/{total_anchors} (built={built} reused={reused}) {elapsed:.1f}s ({rate:.1f} ank/s)", flush=True)

    meta = {
        "method": method,
        "method_name": METHOD_NAMES[method],
        "built": built,
        "reused": reused,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "sup0_pct_by_group": {g: round(100.0 * float(np.mean(v)), 2) for g, v in sorted(sup0_by_g.items())},
        "ica_accept_pct": round(100.0 * sum(ica_acc_list) / len(ica_acc_list), 1) if ica_acc_list else None,
    }
    print(f"[{method}] Cache DONE: {meta}", flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prescreen", action="store_true")
    ap.add_argument("--rpca-lam", type=float, default=1.0)
    ap.add_argument("--build-cache", type=str, default="")
    ap.add_argument("--cache-dir", type=Path, default=None)
    args = ap.parse_args()
    if args.prescreen:
        run_prescreen(rpca_lam_scale=args.rpca_lam)
    elif args.build_cache:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cdir = args.cache_dir or (Path(r"E:\processing program\codexing temp file\multimag_v3_plus8x_ft20261219\bg_ablation_600") / f"cache_{args.build_cache}")
        build_method_bg2d_cache(args.build_cache, cdir, device=dev, rpca_lam_scale=args.rpca_lam)


if __name__ == "__main__":
    main()
