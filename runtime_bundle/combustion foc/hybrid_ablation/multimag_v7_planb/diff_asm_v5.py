"""Plan B (Phase B0): Slab-Checkpointed Differentiable Complex ASM (`v5` Exact Mirror).

Provides exact forward parity with frozen `v5_features.py::propagation_residual_v5_gpu`
while allowing exact 3D detection gradients `dL / dB*` to backpropagate through all
200 Fresnel/ASM planes with only ~0.3-0.5 GB extra VRAM via per-slab checkpointing.
"""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Optional, Tuple

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as _torch_ckpt

PLANB_DIR = Path(__file__).resolve().parent
ABL_DIR = PLANB_DIR.parent
V5_DIR = ABL_DIR / "multimag_v5_phys"
DEPTH_DIR = ABL_DIR.parents[1] / "depth reconstruction"
for _p in (str(V5_DIR), str(ABL_DIR), str(DEPTH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import math  # noqa: E402
from multimag_v3_features import RIM, _edge_kernels  # noqa: E402
from overlap3d_v2.features import NUM_SLABS_V2  # noqa: E402
from v5_features import (  # noqa: E402
    _chunk_transfer_cos_sin,
    _get_phase_and_sr,
    _get_ridge_and_strip_kernels,
    _hessian_ridge_and_strip,
    _poly_unshuffle_1slab,
    default_pps_for_band,
)


def _res4_diff(tgt: torch.Tensor, bg_t: torch.Tensor, rel_t: torch.Tensor) -> torch.Tensor:
    denom = torch.clamp(bg_t - 20.0, min=12.0)
    signed = torch.where(rel_t > 0, (tgt - bg_t) / denom, torch.zeros_like(tgt))
    pos = torch.clamp(signed, min=0.0)
    neg = torch.clamp(-signed, min=0.0)
    avail = (rel_t > 0).float()
    return torch.stack((neg, pos, rel_t, avail), dim=0)


def _box_lowpass_px_diff(img_t: torch.Tensor, k_px: int) -> torch.Tensor:
    H, W = img_t.shape
    k_px = max(3, int(k_px) | 1)
    if k_px <= 35:
        return F.avg_pool2d(img_t[None, None], k_px, 1, k_px // 2)[0, 0]
    ds = max(2, int(math.ceil(k_px / 31.0)))
    small = F.avg_pool2d(img_t[None, None], ds, stride=ds, ceil_mode=True)
    k_sub = max(3, int(round(k_px / ds)) | 1)
    lp_sub = F.avg_pool2d(small, k_sub, 1, k_sub // 2)
    return F.interpolate(lp_sub, size=(H, W), mode="bilinear", align_corners=False)[0, 0]


def _huge_safe_lowpass_diff(img_t: torch.Tensor, pitch_um: float) -> torch.Tensor:
    k_mid = max(int(round(300.0 / pitch_um)), 115)
    k_broad = max(int(round(900.0 / pitch_um)), 285)
    return 0.25 * _box_lowpass_px_diff(img_t, k_mid) + 0.75 * _box_lowpass_px_diff(img_t, k_broad)


def _slab_main_fn(
    spec_ri: torch.Tensor,
    hc: torch.Tensor,
    hs: torch.Tensor,
    pad_hw: Tuple[int, int],
    gauss_k: torch.Tensor,
    sobel_xy: torch.Tensor,
    hess_k: torch.Tensor,
    strip_k: torch.Tensor,
):
    spec = torch.view_as_complex(spec_ri.contiguous())
    re_p = torch.fft.irfft2(spec * hc, s=pad_hw)[:, RIM:-RIM, RIM:-RIM]
    im_p = torch.fft.irfft2(spec * hs, s=pad_hw)[:, RIM:-RIM, RIM:-RIM]

    pos_p = torch.clamp(re_p, min=0.0)
    neg_p = torch.clamp(-re_p, min=0.0)
    pos_slab_max = pos_p.max(dim=0, keepdim=True).values
    dark_s = F.max_pool2d(pos_slab_max, 2)
    poly_dark_s = _poly_unshuffle_1slab(pos_slab_max)
    pos_avg3 = F.avg_pool2d(F.pad(pos_slab_max.unsqueeze(1), (1, 1, 1, 1), mode="replicate"), 3, 1, 0)[:, 0]
    poly_lap_s = _poly_unshuffle_1slab(pos_slab_max - pos_avg3)
    bright_s = F.max_pool2d(neg_p.max(dim=0, keepdim=True).values, 2)

    p4 = re_p.unsqueeze(1)
    blur4 = F.conv2d(F.pad(p4, (1, 1, 1, 1), mode="replicate"), gauss_k)
    gxy = F.conv2d(F.pad(blur4, (1, 1, 1, 1), mode="replicate"), sobel_xy)
    tg = torch.sqrt(gxy[:, 0].square() + gxy[:, 1].square() + 1e-8)
    grad_s = F.max_pool2d(tg.max(dim=0, keepdim=True).values, 2)

    a_cpx = pos_p / (1.0 + 1.8 * im_p.abs())
    a_max, a_idx = a_cpx.max(dim=0, keepdim=True)
    im_pk = im_p.abs().gather(0, a_idx)
    re_pk = re_p.abs().gather(0, a_idx)
    im_ratio = im_pk / (re_pk + 0.15)
    ridge, strip_c = _hessian_ridge_and_strip(a_max, hess_k, strip_k)
    cpx_abs_s = F.max_pool2d(a_max, 2)
    cpx_imr_s = F.avg_pool2d(im_ratio, 2)
    cpx_ridge_s = F.max_pool2d(ridge, 2)
    cpx_strip_s = F.max_pool2d(strip_c, 2)

    pos_sum_s = pos_p.sum(dim=0)
    pos_max_s, pos_arg_s = pos_p.max(dim=0)
    return (
        dark_s, bright_s, grad_s, poly_dark_s, poly_lap_s,
        cpx_abs_s, cpx_imr_s, cpx_ridge_s, cpx_strip_s,
        pos_sum_s, pos_max_s, pos_arg_s.detach().to(torch.float32),
    )


def _slab_peel_fn(spec_ri: torch.Tensor, hc: torch.Tensor, pad_hw: Tuple[int, int]):
    spec = torch.view_as_complex(spec_ri.contiguous())
    pl = torch.clamp(torch.fft.irfft2(spec * hc, s=pad_hw)[:, RIM:-RIM, RIM:-RIM], min=0.0)
    p_max_s = pl.max(dim=0).values
    p_sum_s = pl.sum(dim=0)
    p_slab_s = F.max_pool2d(p_max_s.unsqueeze(0), 2)
    return p_slab_s, p_sum_s, p_max_s


def propagation_residual_v5_diff_gpu(
    image_hw: torch.Tensor,
    bg_t: torch.Tensor,
    reliability_t: torch.Tensor,
    group: str,
    pitch_um: float,
    device: torch.device,
    *,
    z_min_mm: float = 0.0,
    z_max_mm: float = 100.0,
    pps_override: Optional[int] = None,
    use_band_limit: bool = False,
    use_checkpoint: bool = True,
    use_peel: bool = True,
    output_dtype: Optional[torch.dtype] = None,
    alpha_s2_override: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable mirror of `v5_features.py::propagation_residual_v5_gpu`."""
    img_t = image_hw.to(device=device, dtype=torch.float32)
    bg_f = bg_t.to(device=device, dtype=torch.float32)
    rel_f = reliability_t.to(device=device, dtype=torch.float32)
    h, w = img_t.shape

    rel_pos = (rel_f.detach() > 0).float()
    illum_w = ((bg_f - 12.0) / 14.0).clamp(0.15, 1.0) * rel_pos
    vst_denom = 2.2 * torch.sqrt(torch.clamp(bg_f - 12.0, min=9.0))
    pert = (((bg_f - img_t) / vst_denom) * illum_w).clamp(-1.25, 1.65)
    signal = (pert - _huge_safe_lowpass_diff(pert, pitch_um)) * rel_pos

    padded = F.pad(signal, (RIM, RIM, RIM, RIM))
    pad_hw = padded.shape
    spec_ri = torch.view_as_real(torch.fft.rfft2(padded))
    pps = int(pps_override) if pps_override is not None else default_pps_for_band(pitch_um, z_min_mm, z_max_mm)
    phase_1, sr_eff = _get_phase_and_sr(*pad_hw, pitch_um, device)
    n_planes_total = NUM_SLABS_V2 * pps
    dz = (float(z_max_mm) - float(z_min_mm)) / float(n_planes_total)
    z_all = float(z_min_mm) + (torch.arange(n_planes_total, device=device, dtype=torch.float32) + 0.5) * dz
    gauss_k, sobel_xy = _edge_kernels(str(device))
    hess_k, strip_k = _get_ridge_and_strip_kernels(str(device))

    do_ckpt = bool(use_checkpoint and torch.is_grad_enabled() and spec_ri.requires_grad)

    dark_slabs, bright_slabs, grad_slabs, poly_dark_list, poly_lap_list = [], [], [], [], []
    cpx_abs_list, cpx_imr_list, cpx_ridge_list, cpx_strip_list = [], [], [], []
    global_max = torch.full((h, w), -1e4, dtype=torch.float32, device=device)
    global_arg = torch.zeros((h, w), dtype=torch.int64, device=device)
    plane_sum = torch.zeros((h, w), dtype=torch.float32, device=device)

    for s_i in range(NUM_SLABS_V2):
        p0, p1 = s_i * pps, (s_i + 1) * pps
        with torch.no_grad():
            hc, hs = _chunk_transfer_cos_sin(z_all[p0:p1], phase_1, sr_eff, use_band_limit)
        if do_ckpt:
            outs = _torch_ckpt(
                _slab_main_fn, spec_ri, hc, hs, pad_hw, gauss_k, sobel_xy, hess_k, strip_k,
                use_reentrant=False,
            )
        else:
            outs = _slab_main_fn(spec_ri, hc, hs, pad_hw, gauss_k, sobel_xy, hess_k, strip_k)
        (ds, bs, gs, pds, pls, cas, cis, crs, css, psum, pmax, parg_f) = outs
        dark_slabs.append(ds)
        bright_slabs.append(bs)
        grad_slabs.append(gs)
        poly_dark_list.append(pds)
        poly_lap_list.append(pls)
        cpx_abs_list.append(cas)
        cpx_imr_list.append(cis)
        cpx_ridge_list.append(crs)
        cpx_strip_list.append(css)
        plane_sum = plane_sum + psum
        with torch.no_grad():
            better_ng = pmax.detach() > global_max.detach()
            global_arg = torch.where(better_ng, p0 + parg_f.long(), global_arg)
        global_max = torch.where(better_ng, pmax, global_max)

    dark_20 = torch.cat(dark_slabs, dim=0)
    bright_20 = torch.cat(bright_slabs, dim=0)
    grad_20 = torch.cat(grad_slabs, dim=0)

    plane_mean = plane_sum / float(max(n_planes_total, 1))
    axial_gain_full = torch.clamp(global_max - 0.55 * plane_mean, min=0.0)
    axial_gain_s2 = F.max_pool2d(axial_gain_full[None, None], 2)[0, 0]
    norm_depth_s2 = F.avg_pool2d(
        (global_arg.float() / float(max(1, n_planes_total - 1)) - 0.5)[None, None], 2
    )[0, 0]

    illum_rel = rel_f * ((bg_f.detach() > 24.0).float() * 0.85 + 0.15)
    rel_s2 = F.avg_pool2d(rel_f[None, None], 2)[0, 0]
    ring_rel_s2 = F.avg_pool2d(F.avg_pool2d(illum_rel[None, None], 2), 21, 1, 10)[0, 0]
    rel_aperture_s2 = torch.maximum(rel_s2, 0.85 * ring_rel_s2).clamp(0.0, 1.0)
    if alpha_s2_override is not None:
        a2 = alpha_s2_override.to(device=device, dtype=torch.float32)
        if a2.ndim == 4:
            a2 = a2[0, 0]
        elif a2.ndim == 3:
            a2 = a2[0]
        rel_aperture_s2 = (rel_aperture_s2 * a2).clamp(0.05, 1.0)

    peeled_20 = dark_20
    peel_gain_s2 = axial_gain_s2
    hidden_gain_s2 = torch.zeros_like(axial_gain_s2)

    if use_peel:
        with torch.no_grad():
            ag_ng = axial_gain_full.detach()
            valid_vals = ag_ng[rel_f.detach() > 0]
            med = valid_vals.median() if valid_vals.numel() > 100 else ag_ng.new_zeros(())
            mad = (
                (valid_vals - med).abs().median().clamp_min(1e-4) * 1.4826
                if valid_vals.numel() > 100
                else ag_ng.new_tensor(0.02)
            )
            strong_thr = torch.clamp(med + 7.0 * mad, min=0.22)
            is_peak = ag_ng == F.max_pool2d(ag_ng[None, None], 7, 1, 3)[0, 0]
            strong_seeds = is_peak & (ag_ng >= strong_thr)
            has_seeds = bool(strong_seeds.any())
            if has_seeds:
                strong_region = F.max_pool2d(strong_seeds[None, None].float(), 5, 1, 2)[0, 0] > 0
                planes_per_shell = max(1, n_planes_total // 10)
                core_shell = global_arg // planes_per_shell
                active_shells = torch.unique(core_shell[strong_seeds]).tolist()
                protect = strong_region

        if has_seeds:
            shell_cores, shell_kerns = [], []
            core_amp = torch.where(strong_region, global_max, torch.zeros_like(global_max))
            for sh in active_shells:
                sh_i = int(sh)
                m_sh = strong_region & (core_shell == sh_i)
                if bool(m_sh.any()):
                    shell_cores.append(F.pad(torch.where(m_sh, core_amp, torch.zeros_like(core_amp)), (RIM, RIM, RIM, RIM)))
                    with torch.no_grad():
                        mid_idx = min(n_planes_total - 1, sh_i * planes_per_shell + planes_per_shell // 2)
                        hc_sh, _ = _chunk_transfer_cos_sin(z_all[mid_idx : mid_idx + 1], phase_1, sr_eff, use_band_limit)
                    shell_kerns.append(hc_sh[0])
            if shell_cores:
                halo_est = torch.fft.irfft2(
                    torch.fft.rfft2(torch.stack(shell_cores, 0)) * torch.stack(shell_kerns, 0), s=pad_hw
                )[:, RIM:-RIM, RIM:-RIM].sum(dim=0)
                halo_rings = torch.where(protect, torch.zeros_like(halo_est), halo_est)
                sig_peel = (signal - 0.65 * halo_rings) * rel_pos
                spec_p_ri = torch.view_as_real(torch.fft.rfft2(F.pad(sig_peel, (RIM, RIM, RIM, RIM))))
                p_slabs = []
                p_max_full = torch.full((h, w), -1e4, dtype=torch.float32, device=device)
                p_sum_full = torch.zeros((h, w), dtype=torch.float32, device=device)
                for s_i in range(NUM_SLABS_V2):
                    p0, p1 = s_i * pps, (s_i + 1) * pps
                    with torch.no_grad():
                        hc, _ = _chunk_transfer_cos_sin(z_all[p0:p1], phase_1, sr_eff, use_band_limit)
                    if do_ckpt:
                        ps, psum_p, pmax_p = _torch_ckpt(_slab_peel_fn, spec_p_ri, hc, pad_hw, use_reentrant=False)
                    else:
                        ps, psum_p, pmax_p = _slab_peel_fn(spec_p_ri, hc, pad_hw)
                    p_slabs.append(ps)
                    p_sum_full = p_sum_full + psum_p
                    p_max_full = torch.maximum(p_max_full, pmax_p)
                peeled_20 = torch.cat(p_slabs, dim=0)
                peel_gain_full = torch.clamp(p_max_full - 0.55 * (p_sum_full / float(max(n_planes_total, 1))), min=0.0)
                peel_gain_s2 = F.max_pool2d(peel_gain_full[None, None], 2)[0, 0]
                hidden_gain_s2 = F.max_pool2d(torch.clamp(p_max_full - 0.88 * global_max, min=0.0)[None, None], 2)[0, 0]

    peel_plus_bright_20 = torch.maximum(peeled_20, 0.45 * bright_20)
    prom_20 = dark_20 - dark_20.mean(dim=0, keepdim=True)
    grad_prom_20 = grad_20 - grad_20.mean(dim=0, keepdim=True)

    prop_vol_s2 = torch.stack((dark_20, peel_plus_bright_20, prom_20, grad_20, grad_prom_20), dim=0)
    prop_2d = torch.stack((axial_gain_s2, norm_depth_s2, peel_gain_s2, hidden_gain_s2, rel_aperture_s2), dim=0)

    poly_dark_20 = torch.cat(poly_dark_list, dim=1)
    poly_lap_20 = torch.cat(poly_lap_list, dim=1)
    poly_lap_prom_20 = poly_lap_20 - poly_lap_20.mean(dim=1, keepdim=True)
    prop_poly_s2 = torch.cat((poly_dark_20, poly_lap_prom_20), dim=0)

    cpx_abs_20 = torch.cat(cpx_abs_list, dim=0)
    cpx_imr_20 = torch.cat(cpx_imr_list, dim=0)
    cpx_ridge_20 = torch.cat(cpx_ridge_list, dim=0)
    cpx_strip_20 = torch.cat(cpx_strip_list, dim=0)
    prop_cpx_s2 = torch.stack((cpx_abs_20, cpx_imr_20, cpx_ridge_20, cpx_strip_20), dim=0)

    if output_dtype is not None:
        return prop_vol_s2.to(output_dtype), prop_2d.to(output_dtype), prop_poly_s2.to(output_dtype), prop_cpx_s2.to(output_dtype)
    if not bg_t.requires_grad and not reliability_t.requires_grad:
        return prop_vol_s2.to(torch.float16), prop_2d.to(torch.float16), prop_poly_s2.to(torch.float16), prop_cpx_s2.to(torch.float16)
    return prop_vol_s2, prop_2d, prop_poly_s2, prop_cpx_s2


__all__ = ["_res4_diff", "propagation_residual_v5_diff_gpu"]
