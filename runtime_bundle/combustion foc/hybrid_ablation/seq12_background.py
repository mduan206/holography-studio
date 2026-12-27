"""HoloRes3D twelve-frame particle-laden background estimation (2026-12-15, seq12_bg_v2).

Observed-only forward path for the twelve-frame design:

* references for target offset ``t`` are the nine or ten particle-laden observed
  frames of the same twelve-frame clip after excluding ``t-1, t, t+1``;
* reference protection: focal peaks are proposed on each observed frame and on
  the temporal median of the reference stack (the median keeps slow/stationary
  compact objects while smearing moving ones).  The slow-object footprint
  (median focal peaks dilated to the object-space ring scale) is removed from
  the reference stack, so a stationary particle is not absorbed into the mean or
  POD modes; transient per-frame peaks are optionally dilated by a small radius.
  No labels, no injection-free base image and no historical 24-frame reference
  are used;
* the static arm is a protected trimmed temporal mean plus a scalar brightness
  offset fitted on target background probes.  Pixels with zero valid reference
  observations contribute zero residual evidence; 1-3 valid samples use the
  per-pixel median as a weak estimate with reduced reliability;
* the POD arm shares the reference set, protection and healed mean, runs
  truncated SVD with two low-rank back-fill passes (missing entries start at
  zero residual), and fits constant + modal coefficients with a Tukey-reweighted
  Ridge on target background probes.  At pixels with zero valid references the
  spatial healed mean is used with a floor reliability (0.35), which is what
  retains the correct-depth evidence of stationary particles in the residual;
* the 80-plane / 20-slab propagated evidence is built from these outputs by
  ``seq12_features.py`` using the frozen ``propagation_residual_20slab_s2_v2``.
"""
from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
DEPTH = ROOT / "depth reconstruction"
for _p in (str(DEPTH), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from native_mask_v3 import physics_v3_native_mask  # noqa: E402
from a2_support import svd6ica1 as _svd  # noqa: E402

BG_VERSION = "seq12_bg_v2_20261215"
PROTECT_VERSION = "seq12_protect_v2_slowmedian_20261215"


# ----------------------------------------------------------------------------- config
@dataclass(frozen=True)
class ProtectConfig:
    """Observed-image protection (no labels, no injection-free base, no 24-frame refs)."""

    border: int = 8
    sat_lo: float = 4.0
    sat_hi: float = 254.5
    min_support: int = 4
    # Slow-object footprint on the temporal median of the references, expanded to the
    # object-space ring scale (microns); converted to pixels with the sample pitch.
    ref_ring_um: float = 40.0
    # Optional dilation of transient per-frame focal peaks in the references (microns).
    transient_ref_ring_um: float = 0.0
    # Optional dilation of target focal peaks when excluding target probes (microns).
    probe_ring_um: float = 0.0
    # Include v3.1 soft focal candidates (weight 0.2) as protection.
    include_soft: bool = True
    # Use the temporal-median slow-core protection (vs. per-frame focal protection only).
    slow_core: bool = True

    def as_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class BGConfig:
    version: str = BG_VERSION
    protect: ProtectConfig = field(default_factory=ProtectConfig)
    rank: int = 2
    svd_iters: int = 2
    min_support: int = 4
    trim_k: float = 2.5
    ridge: float = 1e-4
    robust_rounds: int = 3
    probe_stride: int = 4
    min_probes: int = 200
    max_coeff_ratio: float = 6.0
    # Background probe selection: reference temporal stability + target/mean agreement.
    probe_stable_quantile: float = 0.5
    probe_agree_k: float = 3.0
    probe_agree_floor_dn: float = 4.0
    probe_use_stability: bool = True
    probe_shield: bool = False
    shield_k: float = 3.0
    shield_floor_dn: float = 4.0
    shield_dilate: int = 5
    static_low_rel: float = 0.35
    pod_low_rel: float = 0.55
    pod_floor_rel: float = 0.35

    def as_dict(self):
        d = asdict(self)
        d["protect"] = self.protect.as_dict()
        return d

    def sha(self) -> str:
        return hashlib.sha256(json.dumps(self.as_dict(), sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


# ----------------------------------------------------------------------------- protection
def _dilate_bool(mask: torch.Tensor, radius: int) -> torch.Tensor:
    if radius <= 0:
        return mask
    k = 2 * radius + 1
    return F.max_pool2d(mask.float()[None, None], k, stride=1, padding=radius)[0, 0] > 0


def _border_mask(h: int, w: int, b: int, device) -> torch.Tensor:
    border = torch.ones((h, w), dtype=torch.bool, device=device)
    if b > 0:
        border[:b, :] = False
        border[-b:, :] = False
        border[:, :b] = False
        border[:, -b:] = False
    return border


def frame_focal_core(image: np.ndarray, pitch_um: float, group: str, device: torch.device,
                     cfg: ProtectConfig) -> dict:
    """Observed-image focal peak proposal (frozen v3.1 physics mask with ``bg_t=None``)."""
    wmap = physics_v3_native_mask(image, None, group, float(pitch_um), device)
    core = torch.as_tensor(wmap < 255, device=device) if cfg.include_soft else torch.as_tensor(wmap == 0, device=device)
    return dict(core=core, focus_frac=float(core.float().mean().item()),
                hard_frac=float((wmap == 0).mean()), soft_frac=float((wmap == 51).mean()))


def build_protection(
    ref_images: list[np.ndarray],
    target_image: np.ndarray,
    pitch_um: float,
    group: str,
    device: torch.device,
    cfg: ProtectConfig,
    *,
    ref_cores: list[dict] | None = None,
    target_core: dict | None = None,
) -> dict:
    """Reference and target-probe protection for one target.

    Reference protection = slow-object footprint on the temporal median of the references
    (dilated to ``ref_ring_um``) plus optional per-frame transient focal peaks.
    Target probe protection = target focal peaks (dilated to ``probe_ring_um``) plus the same
    slow footprint, so the coefficient regression is not driven by the target particle.
    """
    R = len(ref_images)
    h, w = target_image.shape
    dev = device
    if ref_cores is None:
        ref_cores = [frame_focal_core(im, pitch_um, group, dev, cfg) for im in ref_images]
    if target_core is None:
        target_core = frame_focal_core(target_image, pitch_um, group, dev, cfg)
    ring_px = int(round(cfg.ref_ring_um / float(pitch_um))) if cfg.ref_ring_um > 0 else 0
    trans_px = int(round(cfg.transient_ref_ring_um / float(pitch_um))) if cfg.transient_ref_ring_um > 0 else 0
    probe_px = int(round(cfg.probe_ring_um / float(pitch_um))) if cfg.probe_ring_um > 0 else 0
    border = _border_mask(h, w, int(cfg.border), dev)
    sat_ok_t = (torch.as_tensor(target_image, dtype=torch.float32, device=dev) > cfg.sat_lo) & (
        torch.as_tensor(target_image, dtype=torch.float32, device=dev) < cfg.sat_hi)
    if cfg.slow_core and R >= 3:
        med = torch.stack([torch.as_tensor(im, dtype=torch.float32, device=dev) for im in ref_images]).median(dim=0).values
        med_u8 = torch.clamp(torch.round(med), 0, 255).to(torch.uint8).cpu().numpy()
        slow_core = frame_focal_core(med_u8, pitch_um, group, dev, cfg)["core"]
    else:
        slow_core = torch.zeros((h, w), dtype=torch.bool, device=dev)
    slow_fp = _dilate_bool(slow_core, ring_px)
    protect_refs = []
    for c in ref_cores:
        p = slow_fp | _dilate_bool(c["core"], trans_px)
        protect_refs.append(p)
    prot_target = _dilate_bool(target_core["core"], probe_px) | slow_fp
    return dict(
        ref_protect=protect_refs,
        target_protect=prot_target,
        slow_core=slow_core,
        ring_px=ring_px, transient_px=trans_px, probe_px=probe_px,
        sat_ok_target=sat_ok_t,
        border=border,
        stats=dict(
            slow_core_frac=float(slow_core.float().mean().item()),
            slow_footprint_frac=float(slow_fp.float().mean().item()),
            ref_protect_frac_mean=float(np.mean([float(p.float().mean().item()) for p in protect_refs])),
            target_protect_frac=float(prot_target.float().mean().item()),
            target_focus_frac=float(target_core["focus_frac"]),
            ref_focus_frac_mean=float(np.mean([c["focus_frac"] for c in ref_cores])),
            ring_px=ring_px, transient_px=trans_px, probe_px=probe_px,
        ),
    )


def frame_protection(image: np.ndarray, pitch_um: float, group: str, device: torch.device,
                     cfg: ProtectConfig, *, ring_um: float | None = None) -> dict:
    """Single-frame protection helper (focal peaks + optional ring + saturation + border).

    Kept for callers that only need an image-level protection mask (e.g. mask bridge or
    diagnostics); the main background path uses :func:`build_protection`.
    """
    core = frame_focal_core(image, pitch_um, group, device, cfg)["core"]
    r_um = cfg.ref_ring_um if ring_um is None else ring_um
    ring_px = int(round(r_um / float(pitch_um))) if r_um > 0 else 0
    h, w = image.shape
    border = _border_mask(h, w, int(cfg.border), device)
    img_t = torch.as_tensor(image, dtype=torch.float32, device=device)
    sat = (img_t <= cfg.sat_lo) | (img_t >= cfg.sat_hi)
    protect = _dilate_bool(core, ring_px) | sat | (~border)
    return dict(protect=protect, protect_core=core, ring_px=ring_px,
                focus_mask_frac=float(core.float().mean().item()),
                protect_frac=float(protect.float().mean().item()),
                sat_frac=float(sat.float().mean().item()))


# ----------------------------------------------------------------------------- helpers
def _safe_median_over_valid(vals: torch.Tensor, valid: torch.Tensor):
    """Per-pixel robust center and MAD over valid references (sort-based, exact for R<=12)."""
    R, h, w = vals.shape
    N = h * w
    v = vals.reshape(R, N)
    m = valid.reshape(R, N)
    cnt = m.sum(0)
    inf = torch.full((R, N), float("inf"), device=vals.device, dtype=torch.float32)
    sv, _ = torch.where(m, v, inf).sort(dim=0)
    lo = ((cnt - 1) // 2).clamp_min(0)
    hi = (cnt // 2).clamp_min(0)
    ar = torch.arange(N, device=vals.device)
    med = 0.5 * (sv[lo, ar] + sv[hi, ar])
    med = torch.where(cnt > 0, med, torch.zeros_like(med))
    d = torch.where(m, (v - med[None]).abs(), inf)
    ds, _ = d.sort(dim=0)
    mad = 0.5 * (ds[lo, ar] + ds[hi, ar]) * 1.4826
    mad = torch.where(cnt > 0, mad.clamp_min(0.5), torch.ones_like(mad))
    return med.reshape(h, w), mad.reshape(h, w), cnt.reshape(h, w)


def _spatial_heal(field: torch.Tensor, support: torch.Tensor) -> torch.Tensor:
    """Smooth spatial fill of no-support pixels (normalized 33/97 px convolution, global fallback)."""
    f = field[None, None]
    w = support[None, None].float()
    num33 = F.avg_pool2d(f * w, 33, 1, 16)
    den33 = F.avg_pool2d(w, 33, 1, 16)
    num97 = F.avg_pool2d(f * w, 97, 1, 48)
    den97 = F.avg_pool2d(w, 97, 1, 48)
    glob = (f * w).sum() / w.sum().clamp_min(1.0)
    fill = torch.where(den33 > 0.05, num33 / den33.clamp_min(0.05),
                       torch.where(den97 > 0.02, num97 / den97.clamp_min(0.02), glob))
    return torch.where(support[None, None], f, fill)[0, 0]


def _trimmed_mean(vals, valid, med, mad, cnt, trim_k: float, min_support: int):
    clipped = (vals - med[None]).clamp(-trim_k * mad[None], trim_k * mad[None])
    trimmed = med + (torch.where(valid, clipped, torch.zeros_like(clipped))).sum(0) / cnt.clamp_min(1)
    return torch.where(cnt >= min_support, trimmed, med)


def _robust_ridge_fit(x: torch.Tensor, y: torch.Tensor, ridge: float, rounds: int):
    """Tukey-reweighted Ridge for design x (Np,k) and observations y (Np)."""
    n, k = x.shape
    w = torch.ones_like(y)
    pen = torch.eye(k, device=x.device, dtype=torch.float32) * ridge
    pen[0, 0] = min(1e-6, ridge)
    beta = torch.zeros(k, device=x.device, dtype=torch.float32)
    for _ in range(rounds):
        lhs = x.T @ (x * w[:, None]) + pen
        rhs = x.T @ (y * w)
        beta = torch.linalg.solve(lhs, rhs)
        res = y - x @ beta
        scale = (res.abs().median() * 1.4826).clamp_min(0.7)
        cutoff = 4.685 * scale
        u = (res / cutoff).clamp(-1.0, 1.0)
        w = (1.0 - u * u).square()
    res = y - x @ beta
    keep = w > 1e-6
    rmse = float(torch.sqrt(res[keep].square().mean())) if bool(keep.any()) else float(torch.sqrt(res.square().mean()))
    med_abs = float(res.abs().median())
    return beta, dict(fit_rmse=rmse, fit_med_abs_dn=med_abs, fit_mad_dn=med_abs * 1.4826)


def reference_offsets(offsets, target_offset: int) -> tuple[list[int], list[int]]:
    """Return (ref_offsets, excluded_offsets) for one target, excluding t-1,t,t+1."""
    excluded = {target_offset - 1, target_offset, target_offset + 1}
    refs = [int(o) for o in offsets if int(o) not in excluded]
    ex = [int(o) for o in offsets if int(o) in excluded]
    return refs, ex


# ----------------------------------------------------------------------------- main estimator
@torch.no_grad()
def estimate_background(
    target: np.ndarray,
    references: list[np.ndarray],
    pitch_um: float,
    group: str,
    *,
    ref_offsets: list[int] | None = None,
    target_offset: int | None = None,
    ref_cores: list[dict] | None = None,
    target_core: dict | None = None,
    protection: dict | None = None,
    cfg: BGConfig | None = None,
    device: torch.device | str = "cuda:0",
    return_arrays: bool = True,
) -> dict:
    """Estimate static and POD backgrounds for one target from observed reference frames.

    ``references`` must contain only particle-laden observed images (9-10 frames).
    Returns a dict with ``static`` and ``pod`` arms; each arm carries ``bg`` (H,W float32),
    ``res4`` (4,H,W float16), ``reliability``, ``status``, ``n_probes`` and diagnostics.
    """
    cfg = cfg or BGConfig()
    device = torch.device(device)
    if len(references) < 4:
        raise ValueError("seq12 background needs at least 4 references")
    h, w = target.shape
    if any(r.shape != (h, w) for r in references):
        raise ValueError("target/reference shape mismatch")
    R = len(references)
    tgt = torch.as_tensor(target, dtype=torch.float32, device=device)
    stack = torch.stack([torch.as_tensor(r, dtype=torch.float32, device=device) for r in references])
    if protection is None:
        protection = build_protection(references, target, pitch_um, group, device, cfg.protect,
                                      ref_cores=ref_cores, target_core=target_core)
    pm = torch.stack(protection["ref_protect"])
    valid = (stack > cfg.protect.sat_lo) & (stack < cfg.protect.sat_hi) & (~pm) & protection["border"][None]
    n_eff = valid.sum(0)

    # ---- protected trimmed temporal mean + weak median fallback
    med, mad, cnt = _safe_median_over_valid(stack, valid)
    tmean = _trimmed_mean(stack.reshape(R, -1), valid.reshape(R, -1), med.reshape(-1), mad.reshape(-1),
                          cnt.reshape(-1), cfg.trim_k, cfg.min_support).reshape(h, w)
    healed_mean = _spatial_heal(tmean, n_eff > 0)

    # ---- target background probes (target focal protection + slow footprint + stability/agreement)
    sat_ok_t = protection["sat_ok_target"]
    probe_base = (~protection["target_protect"]) & sat_ok_t & protection["border"] & (n_eff >= cfg.min_support)
    probe_all = probe_base
    probe_base_count = int(probe_base.sum().item())
    probe_stable_count = probe_base_count
    if cfg.probe_use_stability and probe_base_count >= cfg.min_probes:
        # Stable background: low temporal MAD across references and target consistent with the mean.
        mad_q = mad[probe_base].quantile(cfg.probe_stable_quantile)
        agree = (tgt - healed_mean).abs() <= (cfg.probe_agree_k * mad + cfg.probe_agree_floor_dn)
        stable = probe_base & (mad <= mad_q) & agree
        probe_stable_count = int(stable.sum().item())
        if probe_stable_count >= cfg.min_probes:
            probe_all = stable
        else:
            probe_all = probe_base & agree
            probe_stable_count = int(probe_all.sum().item())
    shield_frac = 0.0
    if cfg.probe_shield:
        ri_abs = (tgt - healed_mean).abs()
        blur_ri = F.avg_pool2d(F.avg_pool2d(ri_abs[None, None], 9, 1, 4), 9, 1, 4)[0, 0]
        compact = (ri_abs - blur_ri).clamp(min=0.0)
        sup_mask = n_eff >= cfg.min_support
        sig_c = (compact[sup_mask].median() * 1.4826) if bool(sup_mask.any()) else torch.tensor(4.0, device=device)
        shield = _dilate_bool(compact > torch.clamp(cfg.shield_k * sig_c, min=cfg.shield_floor_dn), int(cfg.shield_dilate))
        shield_frac = float(shield.float().mean().item())
        probe_all = probe_all & (~shield)
    stride = cfg.probe_stride if int(probe_all[::cfg.probe_stride, ::cfg.probe_stride].sum()) >= cfg.min_probes else 2
    probe = torch.zeros_like(probe_all)
    probe[::stride, ::stride] = probe_all[::stride, ::stride]
    n_probes = int(probe.sum().item())
    if n_probes < cfg.min_probes:
        probe = probe_all
        n_probes = int(probe.sum().item())

    # ---- static arm
    if n_probes >= cfg.min_probes:
        static_offset = float((tgt - healed_mean)[probe].median().item())
        static_status = "static"
    else:
        static_offset = 0.0
        static_status = "raw_fallback_low_probes"
    bg_static = torch.clamp(healed_mean + static_offset, 0.0, 255.0)

    ne = n_eff.float()
    low_static = torch.where(ne >= cfg.min_support, torch.ones_like(ne),
                             torch.where(ne >= 1, cfg.static_low_rel + (1.0 - cfg.static_low_rel) * (ne - 1) / max(1, cfg.min_support - 1),
                                         torch.zeros_like(ne)))
    rel_static = torch.where(sat_ok_t, low_static, torch.zeros_like(low_static))
    if static_status != "static":
        rel_static = torch.zeros_like(rel_static)

    # ---- POD arm
    modes = None
    pod_coeff = None
    pod_spectrum = None
    pod_fit = {}
    pod_status = "raw_fallback_low_probes"
    if n_probes >= cfg.min_probes and cfg.rank > 0:
        Rr, N = R, h * w
        mean_flat = healed_mean.reshape(-1)
        valid_flat = valid.reshape(Rr, N)
        stack_flat = stack.reshape(Rr, N)
        cf = torch.where(valid_flat, stack_flat - mean_flat[None], torch.zeros((Rr, N), device=device))
        for _ in range(max(0, int(cfg.svd_iters))):
            modes_i, coeff_i, _ = _svd._gram_svd(cf, cfg.rank)
            recon = coeff_i @ modes_i
            cf = torch.where(valid_flat, stack_flat - mean_flat[None], recon)
        modes_f, _, info = _svd._gram_svd(cf, cfg.rank)
        modes = modes_f.reshape(cfg.rank, h, w)
        sv = info["values"].detach().float().cpu().numpy()
        pod_spectrum = dict(values=sv[: max(cfg.rank + 2, 8)].tolist(),
                            explained=float(sv[: cfg.rank].sum() / max(float(sv.sum()), 1e-9)))
        pidx = probe.reshape(-1)
        x = torch.cat([torch.ones((int(pidx.sum()), 1), device=device), modes_f[:, pidx].T], dim=1)
        y = (tgt.reshape(-1)[pidx] - mean_flat[pidx])
        beta, pod_fit = _robust_ridge_fit(x, y, cfg.ridge, cfg.robust_rounds)
        pod_coeff = beta.detach().cpu().numpy()
        pred = x[:, 1:] @ beta[1:]
        y_std = float(y.std().clamp_min(1.0).item())
        ok = bool(torch.isfinite(beta).all()) and float(pred.std().item()) <= cfg.max_coeff_ratio * y_std
        if ok:
            pod_bg = healed_mean + float(beta[0]) + torch.einsum("k,khw->hw", beta[1:], modes)
            bg_pod = torch.clamp(pod_bg, 0.0, 255.0)
            pod_status = f"pod_rank{cfg.rank}"
            pod_fit["pred_std"] = float(pred.std().item())
            pod_fit["y_std"] = y_std
        else:
            bg_pod = bg_static
            pod_status = "pod_fallback_static_coeff"
    elif n_probes >= cfg.min_probes:
        bg_pod = bg_static
        pod_status = "pod_rank0_static"
    else:
        bg_pod = bg_static
        pod_status = "raw_fallback_low_probes"

    low_pod = torch.where(ne >= cfg.min_support, torch.ones_like(ne),
                          torch.where(ne >= 1, cfg.pod_low_rel + (1.0 - cfg.pod_low_rel) * (ne - 1) / max(1, cfg.min_support - 1),
                                      torch.full_like(ne, cfg.pod_floor_rel)))
    rel_pod = torch.where(sat_ok_t, low_pod, torch.zeros_like(low_pod))
    if pod_status.startswith("raw_fallback"):
        rel_pod = torch.zeros_like(rel_pod)
    elif pod_status.startswith("pod_fallback_static"):
        rel_pod = rel_static

    def _res4(bg_t: torch.Tensor, rel_t: torch.Tensor):
        denom = torch.clamp(bg_t - 20.0, min=12.0)
        signed = torch.where(rel_t > 0, (tgt - bg_t) / denom, torch.zeros_like(tgt))
        pos = torch.clamp(signed, min=0.0)
        neg = torch.clamp(-signed, min=0.0)
        avail = (rel_t > 0).float()
        return torch.stack((neg, pos, rel_t, avail), dim=0).to(torch.float16)

    res_static = _res4(bg_static, rel_static)
    res_pod = _res4(bg_pod, rel_pod)

    diag = dict(
        version=cfg.version, protect_version=PROTECT_VERSION,
        protect_sha=cfg.protect.as_dict(), bg_config_sha=cfg.sha(),
        n_refs=R, target_offset=target_offset,
        ref_offsets=list(ref_offsets) if ref_offsets is not None else None,
        n_left=int(sum(1 for o in (ref_offsets or []) if target_offset is not None and o < target_offset)),
        n_right=int(sum(1 for o in (ref_offsets or []) if target_offset is not None and o > target_offset)),
        probes=n_probes, probe_stride=int(stride),
        probe_shield_frac=shield_frac,
        probe_base_count=probe_base_count, probe_stable_count=probe_stable_count,
        support_ge4_frac=float((n_eff >= cfg.min_support).float().mean().item()),
        support_zero_frac=float((n_eff == 0).float().mean().item()),
        support_hist=[float((n_eff == k).float().mean().item()) for k in range(R + 1)],
        static_offset=static_offset, static_status=static_status,
        static_fit_med_abs_dn=(float((tgt - bg_static)[probe].abs().median().item()) if n_probes >= cfg.min_probes else None),
        static_fit_mad_dn=(float((tgt - bg_static)[probe].abs().median().item() * 1.4826) if n_probes >= cfg.min_probes else None),
        pod_status=pod_status, pod_coeff=(pod_coeff.tolist() if pod_coeff is not None else None),
        pod_spectrum=pod_spectrum, **{f"pod_{k}": v for k, v in pod_fit.items()},
        **protection["stats"],
    )
    out = dict(
        diagnostics=diag,
        support=n_eff.to(torch.uint8).cpu().numpy() if return_arrays else None,
        mean=(healed_mean.cpu().numpy() if return_arrays else None),
        modes=(modes.cpu().numpy() if (modes is not None and return_arrays) else None),
        static=dict(status=static_status, bg=(bg_static.cpu().numpy() if return_arrays else None),
                    reliability=(rel_static.cpu().numpy() if return_arrays else None),
                    res4=(res_static.cpu() if return_arrays else None)),
        pod=dict(status=pod_status, bg=(bg_pod.cpu().numpy() if return_arrays else None),
                 reliability=(rel_pod.cpu().numpy() if return_arrays else None),
                 res4=(res_pod.cpu() if return_arrays else None)),
    )
    return out


# ----------------------------------------------------------------------------- data helpers
def load_clip_rows(frames12_csv: Path, clip_id: str | None = None) -> dict[str, list[dict]]:
    import csv

    rows = list(csv.DictReader(open(frames12_csv, encoding="utf-8-sig")))
    out: dict[str, list[dict]] = {}
    for r in rows:
        if clip_id is not None and r["clip_id"] != clip_id:
            continue
        out.setdefault(r["clip_id"], []).append(r)
    for k in out:
        out[k].sort(key=lambda r: int(r["offset"]))
    return out


def cache_key(clip_rows: list[dict], target_offset: int, cfg: BGConfig) -> str:
    """Cache identity: ordered 12 observed hashes + target offset + protection/rank config + optics."""
    payload = dict(
        observed=[r["observed_sha256"] for r in clip_rows],
        target_offset=int(target_offset),
        pitch=round(float(clip_rows[0]["pitch"]), 6),
        group=clip_rows[0]["optical_group"],
        magnification=round(float(clip_rows[0]["magnification"]), 4),
        protect=cfg.protect.as_dict(), rank=cfg.rank, svd_iters=cfg.svd_iters,
        min_support=cfg.min_support, trim_k=cfg.trim_k, ridge=cfg.ridge,
        probe_stride=cfg.probe_stride, min_probes=cfg.min_probes,
        version=cfg.version, protect_version=PROTECT_VERSION,
    )
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:24]


def _read_gray(path):
    import cv2

    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise OSError(path)
    return img


def background_for_clip_rows(
    clip_rows: list[dict],
    target_offset: int,
    *,
    cfg: BGConfig | None = None,
    device: torch.device | str = "cuda:0",
    read_gray=None,
    protection_cache: dict | None = None,
) -> dict:
    """Read observed images for a clip and estimate the backgrounds of one target."""
    cfg = cfg or BGConfig()
    read_gray = read_gray or _read_gray
    offsets = [int(r["offset"]) for r in clip_rows]
    if target_offset not in offsets:
        raise KeyError(target_offset)
    ref_offs, ex_offs = reference_offsets(offsets, target_offset)
    by_off = {int(r["offset"]): r for r in clip_rows}
    trow = by_off[target_offset]
    target = read_gray(trow["observed_path"])
    refs = [read_gray(by_off[o]["observed_path"]) for o in ref_offs]
    pitch = float(trow["pitch"])
    group = trow["optical_group"]
    device = torch.device(device)
    cache = protection_cache if protection_cache is not None else {}
    pid = json.dumps(cfg.protect.as_dict(), sort_keys=True, ensure_ascii=False)
    ref_cores = []
    for o in ref_offs:
        k = (clip_rows[0]["clip_id"], o, "core", pid)
        if k not in cache:
            cache[k] = frame_focal_core(read_gray(by_off[o]["observed_path"]), pitch, group, device, cfg.protect)
        ref_cores.append(cache[k])
    tk = (clip_rows[0]["clip_id"], target_offset, "tcore", pid)
    if tk not in cache:
        cache[tk] = frame_focal_core(target, pitch, group, device, cfg.protect)
    protection = build_protection(refs, target, pitch, group, device, cfg.protect,
                                  ref_cores=ref_cores, target_core=cache[tk])
    out = estimate_background(target, refs, pitch, group, ref_offsets=ref_offs, target_offset=target_offset,
                              protection=protection, cfg=cfg, device=device)
    out["diagnostics"]["clip_id"] = clip_rows[0]["clip_id"]
    out["diagnostics"]["excluded_offsets"] = ex_offs
    out["diagnostics"]["cache_key"] = cache_key(clip_rows, target_offset, cfg)
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Estimate seq12 static/POD backgrounds for one clip/target")
    ap.add_argument("--frames12", type=Path, required=True)
    ap.add_argument("--clip", required=True)
    ap.add_argument("--target-offset", type=int, required=True)
    ap.add_argument("--rank", type=int, default=2)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    rows = load_clip_rows(a.frames12, a.clip)[a.clip]
    res = background_for_clip_rows(rows, a.target_offset, cfg=BGConfig(rank=a.rank), device=a.device)
    print(json.dumps(res["diagnostics"], ensure_ascii=False, indent=2))
