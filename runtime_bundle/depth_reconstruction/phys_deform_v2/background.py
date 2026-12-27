"""Self-contained 12-frame observed-only static + POD background estimator for phys_deform_v2."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import torch
from torch.nn import functional as F

from a2_support import svd6ica1 as _svd
from pod_attention_inference import RIM
from pod_temporal import transfer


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
            padded[..., pad + dy : pad + dy + h, pad + dx : pad + dx + w]
            + padded[..., pad - dy : pad - dy + h, pad - dx : pad - dx + w]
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
    """Observed-frame focal proposal mask in {0, 51, 255} for reference-frame protection."""
    h, w = raw_gray.shape
    raw_f = torch.as_tensor(raw_gray, dtype=torch.float32, device=device)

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
    scales = ((3, 5, 11, 7, 3), (5, 8, 16, 11, 4), (9, 14, 24, 17, 6))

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


@dataclass(frozen=True)
class ProtectConfig:
    border: int = 8
    sat_lo: float = 4.0
    sat_hi: float = 254.5
    min_support: int = 4
    ref_ring_um: float = 40.0
    transient_ref_ring_um: float = 0.0
    probe_ring_um: float = 0.0
    include_soft: bool = True
    slow_core: bool = True


@dataclass(frozen=True)
class BGConfig:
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


def _dilate_bool(mask: torch.Tensor, radius: int) -> torch.Tensor:
    if radius <= 0:
        return mask
    return F.max_pool2d(mask.float()[None, None], 2 * radius + 1, stride=1, padding=radius)[0, 0] > 0


def _border_mask(h: int, w: int, b: int, device) -> torch.Tensor:
    border = torch.ones((h, w), dtype=torch.bool, device=device)
    if b > 0:
        border[:b, :] = border[-b:, :] = border[:, :b] = border[:, -b:] = False
    return border


def frame_focal_core(image: np.ndarray, pitch_um: float, group: str, device: torch.device, cfg: ProtectConfig) -> torch.Tensor:
    wmap = physics_v3_native_mask(image, None, group, float(pitch_um), device)
    return torch.as_tensor(wmap < 255, device=device) if cfg.include_soft else torch.as_tensor(wmap == 0, device=device)


def build_protection(
    ref_images: list[np.ndarray],
    target_image: np.ndarray,
    pitch_um: float,
    group: str,
    device: torch.device,
    cfg: ProtectConfig,
    *,
    ref_cores: list[torch.Tensor] | None = None,
    target_core: torch.Tensor | None = None,
) -> dict:
    R = len(ref_images)
    h, w = target_image.shape
    if ref_cores is None:
        ref_cores = [frame_focal_core(im, pitch_um, group, device, cfg) for im in ref_images]
    if target_core is None:
        target_core = frame_focal_core(target_image, pitch_um, group, device, cfg)

    ring_px = int(round(cfg.ref_ring_um / float(pitch_um))) if cfg.ref_ring_um > 0 else 0
    trans_px = int(round(cfg.transient_ref_ring_um / float(pitch_um))) if cfg.transient_ref_ring_um > 0 else 0
    probe_px = int(round(cfg.probe_ring_um / float(pitch_um))) if cfg.probe_ring_um > 0 else 0
    border = _border_mask(h, w, int(cfg.border), device)
    tgt_t = torch.as_tensor(target_image, dtype=torch.float32, device=device)
    sat_ok_t = (tgt_t > cfg.sat_lo) & (tgt_t < cfg.sat_hi)

    if cfg.slow_core and R >= 3:
        med = torch.stack([torch.as_tensor(im, dtype=torch.float32, device=device) for im in ref_images]).median(dim=0).values
        med_u8 = torch.clamp(torch.round(med), 0, 255).to(torch.uint8).cpu().numpy()
        slow_core = frame_focal_core(med_u8, pitch_um, group, device, cfg)
    else:
        slow_core = torch.zeros((h, w), dtype=torch.bool, device=device)
    slow_fp = _dilate_bool(slow_core, ring_px)
    protect_refs = [slow_fp | _dilate_bool(c, trans_px) for c in ref_cores]
    prot_target = _dilate_bool(target_core, probe_px) | slow_fp
    return dict(
        ref_protect=protect_refs,
        target_protect=prot_target,
        sat_ok_target=sat_ok_t,
        border=border,
    )


def _safe_median_over_valid(vals: torch.Tensor, valid: torch.Tensor):
    R, h, w = vals.shape
    N = h * w
    v, m = vals.reshape(R, N), valid.reshape(R, N)
    cnt = m.sum(0)
    inf = torch.full((R, N), float("inf"), device=vals.device, dtype=torch.float32)
    sv, _ = torch.where(m, v, inf).sort(dim=0)
    lo, hi = ((cnt - 1) // 2).clamp_min(0), (cnt // 2).clamp_min(0)
    ar = torch.arange(N, device=vals.device)
    med = torch.where(cnt > 0, 0.5 * (sv[lo, ar] + sv[hi, ar]), torch.zeros(N, device=vals.device))
    d = torch.where(m, (v - med[None]).abs(), inf)
    ds, _ = d.sort(dim=0)
    mad = torch.where(cnt > 0, (0.5 * (ds[lo, ar] + ds[hi, ar]) * 1.4826).clamp_min(0.5), torch.ones(N, device=vals.device))
    return med.reshape(h, w), mad.reshape(h, w), cnt.reshape(h, w)


def _spatial_heal(field: torch.Tensor, support: torch.Tensor) -> torch.Tensor:
    f = field[None, None]
    w = support[None, None].float()
    num33 = F.avg_pool2d(f * w, 33, 1, 16)
    den33 = F.avg_pool2d(w, 33, 1, 16)
    num97 = F.avg_pool2d(f * w, 97, 1, 48)
    den97 = F.avg_pool2d(w, 97, 1, 48)
    glob = (f * w).sum() / w.sum().clamp_min(1.0)
    fill = torch.where(
        den33 > 0.05, num33 / den33.clamp_min(0.05),
        torch.where(den97 > 0.02, num97 / den97.clamp_min(0.02), glob),
    )
    return torch.where(support[None, None], f, fill)[0, 0]


def _trimmed_mean(vals, valid, med, mad, cnt, trim_k: float, min_support: int):
    clipped = (vals - med[None]).clamp(-trim_k * mad[None], trim_k * mad[None])
    trimmed = med + (torch.where(valid, clipped, torch.zeros_like(clipped))).sum(0) / cnt.clamp_min(1)
    return torch.where(cnt >= min_support, trimmed, med)


def _robust_ridge_fit(x: torch.Tensor, y: torch.Tensor, ridge: float, rounds: int):
    _, k = x.shape
    w = torch.ones_like(y)
    pen = torch.eye(k, device=x.device, dtype=torch.float32) * ridge
    pen[0, 0] = min(1e-6, ridge)
    beta = torch.zeros(k, device=x.device, dtype=torch.float32)
    for _ in range(rounds):
        beta = torch.linalg.solve(x.T @ (x * w[:, None]) + pen, x.T @ (y * w))
        res = y - x @ beta
        scale = (res.abs().median() * 1.4826).clamp_min(0.7)
        u = (res / (4.685 * scale)).clamp(-1.0, 1.0)
        w = (1.0 - u * u).square()
    return beta


@torch.no_grad()
def estimate_background(
    target: np.ndarray,
    references: list[np.ndarray],
    pitch_um: float,
    group: str,
    *,
    ref_cores: list[torch.Tensor] | None = None,
    target_core: torch.Tensor | None = None,
    cfg: BGConfig | None = None,
    device: torch.device | str = "cuda:0",
) -> dict:
    """Estimate dual static + POD backgrounds, reliability maps, and res4 tensors on GPU."""
    cfg = cfg or BGConfig()
    device = torch.device(device)
    if len(references) < 4:
        raise ValueError("phys_deform_v2 background needs at least 4 references")
    h, w = target.shape
    R = len(references)
    tgt = torch.as_tensor(target, dtype=torch.float32, device=device)
    stack = torch.stack([torch.as_tensor(r, dtype=torch.float32, device=device) for r in references])
    protection = build_protection(references, target, pitch_um, group, device, cfg.protect, ref_cores=ref_cores, target_core=target_core)

    pm = torch.stack(protection["ref_protect"])
    valid = (stack > cfg.protect.sat_lo) & (stack < cfg.protect.sat_hi) & (~pm) & protection["border"][None]
    n_eff = valid.sum(0)

    med, mad, cnt = _safe_median_over_valid(stack, valid)
    tmean = _trimmed_mean(stack.reshape(R, -1), valid.reshape(R, -1), med.reshape(-1), mad.reshape(-1), cnt.reshape(-1), cfg.trim_k, cfg.min_support).reshape(h, w)
    healed_mean = _spatial_heal(tmean, n_eff > 0)

    sat_ok_t = protection["sat_ok_target"]
    probe_base = (~protection["target_protect"]) & sat_ok_t & protection["border"] & (n_eff >= cfg.min_support)
    probe_all = probe_base
    if cfg.probe_use_stability and int(probe_base.sum().item()) >= cfg.min_probes:
        mad_q = mad[probe_base].quantile(cfg.probe_stable_quantile)
        agree = (tgt - healed_mean).abs() <= (cfg.probe_agree_k * mad + cfg.probe_agree_floor_dn)
        stable = probe_base & (mad <= mad_q) & agree
        probe_all = stable if int(stable.sum().item()) >= cfg.min_probes else (probe_base & agree)

    stride = cfg.probe_stride if int(probe_all[:: cfg.probe_stride, :: cfg.probe_stride].sum()) >= cfg.min_probes else 2
    probe = torch.zeros_like(probe_all)
    probe[::stride, ::stride] = probe_all[::stride, ::stride]
    n_probes = int(probe.sum().item())
    if n_probes < cfg.min_probes:
        probe = probe_all
        n_probes = int(probe.sum().item())

    if n_probes >= cfg.min_probes:
        static_offset = float((tgt - healed_mean)[probe].median().item())
        static_status = "static"
    else:
        static_offset = 0.0
        static_status = "raw_fallback_low_probes"
    bg_static = torch.clamp(healed_mean + static_offset, 0.0, 255.0)

    ne = n_eff.float()
    low_static = torch.where(
        ne >= cfg.min_support, torch.ones_like(ne),
        torch.where(ne >= 1, cfg.static_low_rel + (1.0 - cfg.static_low_rel) * (ne - 1) / max(1, cfg.min_support - 1), torch.zeros_like(ne)),
    )
    rel_static = torch.where(sat_ok_t, low_static, torch.zeros_like(low_static))
    if static_status != "static":
        rel_static = torch.zeros_like(rel_static)

    pod_status = "raw_fallback_low_probes"
    if n_probes >= cfg.min_probes and cfg.rank > 0:
        Rr, N = R, h * w
        mean_flat = healed_mean.reshape(-1)
        valid_flat = valid.reshape(Rr, N)
        stack_flat = stack.reshape(Rr, N)
        cf = torch.where(valid_flat, stack_flat - mean_flat[None], torch.zeros((Rr, N), device=device))
        for _ in range(max(0, int(cfg.svd_iters))):
            modes_i, coeff_i, _ = _svd._gram_svd(cf, cfg.rank)
            cf = torch.where(valid_flat, stack_flat - mean_flat[None], coeff_i @ modes_i)
        modes_f, _, _ = _svd._gram_svd(cf, cfg.rank)
        modes = modes_f.reshape(cfg.rank, h, w)
        pidx = probe.reshape(-1)
        x = torch.cat([torch.ones((int(pidx.sum()), 1), device=device), modes_f[:, pidx].T], dim=1)
        y = tgt.reshape(-1)[pidx] - mean_flat[pidx]
        beta = _robust_ridge_fit(x, y, cfg.ridge, cfg.robust_rounds)
        pred = x[:, 1:] @ beta[1:]
        y_std = float(y.std().clamp_min(1.0).item())
        if bool(torch.isfinite(beta).all()) and float(pred.std().item()) <= cfg.max_coeff_ratio * y_std:
            bg_pod = torch.clamp(healed_mean + float(beta[0]) + torch.einsum("k,khw->hw", beta[1:], modes), 0.0, 255.0)
            pod_status = f"pod_rank{cfg.rank}"
        else:
            bg_pod = bg_static
            pod_status = "pod_fallback_static_coeff"
    elif n_probes >= cfg.min_probes:
        bg_pod = bg_static
        pod_status = "pod_rank0_static"
    else:
        bg_pod = bg_static

    low_pod = torch.where(
        ne >= cfg.min_support, torch.ones_like(ne),
        torch.where(ne >= 1, cfg.pod_low_rel + (1.0 - cfg.pod_low_rel) * (ne - 1) / max(1, cfg.min_support - 1), torch.full_like(ne, cfg.pod_floor_rel)),
    )
    rel_pod = torch.where(sat_ok_t, low_pod, torch.zeros_like(low_pod))
    if pod_status.startswith("raw_fallback"):
        rel_pod = torch.zeros_like(rel_pod)
    elif pod_status.startswith("pod_fallback_static"):
        rel_pod = rel_static

    def _res4(bg_t: torch.Tensor, rel_t: torch.Tensor) -> torch.Tensor:
        denom = torch.clamp(bg_t - 20.0, min=12.0)
        signed = torch.where(rel_t > 0, (tgt - bg_t) / denom, torch.zeros_like(tgt))
        return torch.stack((torch.clamp(-signed, min=0.0), torch.clamp(signed, min=0.0), rel_t, (rel_t > 0).float()), dim=0).to(torch.float16)

    return {
        "static": {"status": static_status, "bg": bg_static, "reliability": rel_static, "res4": _res4(bg_static, rel_static)},
        "pod": {"status": pod_status, "bg": bg_pod, "reliability": rel_pod, "res4": _res4(bg_pod, rel_pod)},
        "n_probes": n_probes,
    }
