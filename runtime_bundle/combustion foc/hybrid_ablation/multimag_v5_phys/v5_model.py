"""HoloResNet v5 (`MultiMagPhysV5Net`): Movable 5 cm Band + Complex/Ridge Fusion + D4 Strip Conv.

Zero-initialized residual upgrade on top of frozen `v4_dual_pga` (`488/488` exact transfer, `0 BN`):
  1. Dynamic Depth-Band PE & zero-init `range_pe_{s2,s8,s16}` for arbitrary `[z_min, z_max]`.
  2. Zero-init D4-equivariant `ComplexRidgeStem3D` / `GatedComplexRidgeRes3D` consuming 4-ch `cpx_s2`.
  3. Zero-init D4-equivariant orthogonal `StripRes3D` (`1x7 + 7x1` symmetric shared kernel) at `s2` & `s4`.
  4. `decode_phys_v5`: dynamic `[z_min, z_max]` depth mapping + optional `vote_boost` CCV peak rescue.
  5. `stitch_two_band_detections`: clean overlap deduplication across `[0, 50] + [50, 100] mm`.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

V5_DIR = Path(__file__).resolve().parent
ABL_DIR = V5_DIR.parent
V4_DIR = ABL_DIR / "multimag_v4_phys"
DEPTH_DIR = ABL_DIR.parents[1] / "depth reconstruction"
for _p in (str(V4_DIR), str(ABL_DIR), str(DEPTH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from overlap3d_v2.features import NUM_SLABS_V2  # noqa: E402
from phys_deform_v2.model import decode_phys_deform_v2  # noqa: E402
from v4_model import _ckpt, _conv3d_gn_silu, _gn, optics_phys_vector, to_fast_device  # noqa: E402
from v4_slot_attn import (  # noqa: E402
    MultiMagPhysV4SlotAttnNet,
    PhysDeformSlab20HeadV4SlotAttn,
    _D4SymDWConv3d,
)


class ComplexRidgeStem3D(nn.Module):
    """D4-equivariant zero-init stem for 4-ch complex phase-quiescent & anisotropic ridge volume."""

    def __init__(self, in_ch: int = 4, c_out: int = 24, c_mid: int = 16, use_optics: bool = True):
        super().__init__()
        self.use_optics = bool(use_optics)
        self.proj_in = _conv3d_gn_silu(in_ch, c_mid, kernel=(1, 1, 1))
        if self.use_optics:
            self.film = nn.Sequential(
                nn.Linear(5, 24),
                nn.SiLU(inplace=True),
                nn.Linear(24, 2 * c_mid),
            )
            nn.init.zeros_(self.film[-1].weight)
            nn.init.zeros_(self.film[-1].bias)
        self.dw = _D4SymDWConv3d(c_mid, padding=1)
        self.norm = _gn(c_mid)
        self.act = nn.SiLU(inplace=True)
        self.proj_out = nn.Conv3d(c_mid, c_out, kernel_size=(1, 1, 1), bias=True)
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)

    def forward(self, x_cpx: torch.Tensor, optics: Optional[torch.Tensor] = None) -> torch.Tensor:
        dt = self.proj_in[0].weight.dtype
        h = self.proj_in(x_cpx.to(dtype=dt))
        if self.use_optics and optics is not None:
            if optics.ndim == 1:
                optics = optics.unsqueeze(0).expand(h.shape[0], -1)
            gb = self.film(optics.to(device=h.device, dtype=h.dtype))
            gamma, beta = gb.chunk(2, dim=-1)
            h = h * (1.0 + gamma[:, :, None, None, None]) + beta[:, :, None, None, None]
        h = self.act(self.norm(self.dw(h)))
        return self.proj_out(h).to(dtype=x_cpx.dtype)


class GatedComplexRidgeRes3D(nn.Module):
    """Strictly zero-slot-invariant gated complex/ridge residual for `static` / `pod` slots."""

    def __init__(self, in_ch: int = 4, c_out: int = 24, c_mid: int = 16):
        super().__init__()
        self.stem = ComplexRidgeStem3D(in_ch=in_ch, c_out=c_out, c_mid=c_mid, use_optics=False)
        self.gate = nn.Conv3d(2 * c_out, 1, kernel_size=(3, 3, 3), padding=1)
        nn.init.constant_(self.gate.bias, -1.5)

    def forward(self, vol: torch.Tensor, x_cpx: torch.Tensor, rel5d: torch.Tensor) -> torch.Tensor:
        rel_f = rel5d.to(dtype=vol.dtype)
        delta = self.stem(x_cpx).to(dtype=vol.dtype) * rel_f
        g = torch.sigmoid(self.gate(torch.cat((vol, delta), dim=1))) * rel_f
        return torch.where(rel_f > 0, vol + g * delta, vol)


class StripRes3D(nn.Module):
    """Exact D4-equivariant orthogonal strip residual (`1x7 + 7x1` mirrored shared depthwise kernel)."""

    def __init__(self, channels: int, k: int = 7):
        super().__init__()
        self.channels = channels
        self.k = k
        self.pad = k // 2
        self.weight_1d = nn.Parameter(torch.empty(channels, 1, 1, k))
        nn.init.kaiming_uniform_(self.weight_1d, a=math.sqrt(5))
        self.norm = _gn(channels)
        self.act = nn.SiLU(inplace=True)
        self.proj_out = nn.Conv3d(channels, channels, kernel_size=(1, 1, 1), bias=True)
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)

    def forward(self, vol: torch.Tensor) -> torch.Tensor:
        # Exact mirror + H/V transpose symmetry guarantees D4 equivariance
        w_sym = 0.5 * (self.weight_1d + self.weight_1d.flip(-1))
        w_h = w_sym.unsqueeze(2)                        # (C, 1, 1, 1, k)
        w_v = w_sym.transpose(-2, -1).unsqueeze(2)      # (C, 1, 1, k, 1)
        fh = F.conv3d(vol, w_h.to(dtype=vol.dtype), None, padding=(0, 0, self.pad), groups=self.channels)
        fv = F.conv3d(vol, w_v.to(dtype=vol.dtype), None, padding=(0, self.pad, 0), groups=self.channels)
        h = self.act(self.norm(0.5 * (fh + fv)))
        return vol + self.proj_out(h)


class RangePEAdapter(nn.Module):
    """Zero-init depth-band adapter encoding `[z_min/100, span/100, log2(slab_mm/5)]`."""

    def __init__(self, c_out: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 16),
            nn.SiLU(inplace=True),
            nn.Linear(16, c_out),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, range_feat: torch.Tensor) -> torch.Tensor:
        return self.net(range_feat)


class PhysDeformSlab20HeadV5(PhysDeformSlab20HeadV4SlotAttn):
    """Extends v4 SlotAttn head with dynamic `[z_min, z_max]` PE, complex/ridge stems & D4 StripRes3D."""

    def __init__(self, c2: int = 24, c4: int = 40, c8: int = 80, c16: int = 96, num_slabs: int = NUM_SLABS_V2):
        super().__init__(c2=c2, c4=c4, c8=c8, c16=c16, num_slabs=num_slabs)
        self.range_pe_s2 = RangePEAdapter(c2)
        self.range_pe_s8 = RangePEAdapter(c8)
        self.range_pe_s16 = RangePEAdapter(c16)

        self.cpx_raw_stem = ComplexRidgeStem3D(in_ch=4, c_out=c2, c_mid=16, use_optics=True)
        self.cpx_static_stem = GatedComplexRidgeRes3D(in_ch=4, c_out=c2, c_mid=16)
        self.cpx_pod_stem = GatedComplexRidgeRes3D(in_ch=4, c_out=c2, c_mid=16)

        self.strip_res_s2 = StripRes3D(c2, k=7)
        self.strip_res_s4 = StripRes3D(c4, k=7)

    def _range_feat(self, z_range: Optional[torch.Tensor], B: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if z_range is None:
            zr = torch.tensor([[0.0, 100.0]], device=device, dtype=torch.float32).expand(B, -1)
        elif z_range.ndim == 1:
            zr = z_range.to(device=device, dtype=torch.float32).unsqueeze(0).expand(B, -1)
        else:
            zr = z_range.to(device=device, dtype=torch.float32)
        z_min = zr[:, 0:1]
        span = (zr[:, 1:2] - zr[:, 0:1]).clamp_min(1.0)
        slab_mm = span / float(self.num_slabs)
        return torch.cat((z_min / 100.0, span / 100.0, torch.log2(slab_mm / 5.0)), dim=-1).to(dtype=dtype)

    def _pe_tensor_v5(
        self,
        pe_mlp: nn.Module,
        range_mlp: nn.Module,
        optics: torch.Tensor,
        z_range: Optional[torch.Tensor],
    ) -> torch.Tensor:
        B = optics.shape[0]
        if z_range is None:
            z_col = self.z_norm.view(1, self.num_slabs, 1).expand(B, -1, 1).to(device=optics.device, dtype=optics.dtype)
        else:
            zr = z_range.to(device=optics.device, dtype=torch.float32)
            if zr.ndim == 1:
                zr = zr.unsqueeze(0).expand(B, -1)
            idx = (torch.arange(self.num_slabs, device=optics.device, dtype=torch.float32) + 0.5) / float(self.num_slabs)
            z_col = ((zr[:, 0:1] + (zr[:, 1:2] - zr[:, 0:1]) * idx[None]) / 100.0).unsqueeze(-1).to(dtype=optics.dtype)
        s_col = optics[:, 1:2].view(B, 1, 1).expand(-1, self.num_slabs, 1)
        f_col = optics[:, 3:4].view(B, 1, 1).expand(-1, self.num_slabs, 1)
        pe = pe_mlp(torch.cat((z_col, s_col, f_col), dim=-1))
        rf = self._range_feat(z_range, B, optics.device, optics.dtype)
        pe = pe + range_mlp(rf).unsqueeze(1)
        return pe.permute(0, 2, 1).unsqueeze(-1).unsqueeze(-1)

    def _base_vol_core_v5(self, u2, raw_vol_s2, optics, z_range):
        sp = self.spatial_proj_s2(u2).unsqueeze(2)
        rv = self.raw_slab_proj(raw_vol_s2)
        return sp + rv + self._pe_tensor_v5(self.slab_pe_s2, self.range_pe_s2, optics, z_range)

    def _cpx_raw_stage(self, vol, raw_cpx_s2, optics):
        return vol + self.cpx_raw_stem(raw_cpx_s2, optics).to(dtype=vol.dtype)

    def _apply_res_v5(self, vol, slot, r_feat, rel5d, dg_slot, ppoly, pcpx):
        out = self._apply_res_with_dg(vol, slot, r_feat, rel5d, dg_slot, ppoly)
        if pcpx is not None:
            cpx_fn = self.cpx_static_stem if slot == "static" else self.cpx_pod_stem
            out = cpx_fn(out, pcpx, rel5d)
        return out

    def _res_static_v5(self, vol, rf, rel5d, dg, ppoly, pcpx):
        return self._apply_res_v5(vol, "static", rf, rel5d, dg, ppoly, pcpx)

    def _res_pod_v5(self, vol, rf, rel5d, dg, ppoly, pcpx):
        return self._apply_res_v5(vol, "pod", rf, rel5d, dg, ppoly, pcpx)

    def _coarse_s8_down_v5(self, vol_s2, u4, u8, optics, z_range):
        vol_s4 = self.down_s2_to_s4(vol_s2) + self.spd_s2_to_s4(vol_s2) + self.u4_proj(u4).unsqueeze(2)
        vol_s8 = (
            self.down_s4_to_s8(vol_s4) + self.spd_s4_to_s8(vol_s4) + self.u8_proj(u8).unsqueeze(2)
            + self._pe_tensor_v5(self.slab_pe_s8, self.range_pe_s8, optics, z_range)
        )
        return vol_s4, vol_s8

    def _coarse_s16_v5(self, vol_s8, f16, optics, z_range):
        vol_s16 = (
            self.down_s8_to_s16(vol_s8) + self.f16_proj(f16).unsqueeze(2)
            + self._pe_tensor_v5(self.slab_pe_s16, self.range_pe_s16, optics, z_range)
        )
        B, C16, K, H16, W16 = vol_s16.shape
        v16_2d = self.deform_s16(vol_s16.permute(0, 2, 1, 3, 4).reshape(B * K, C16, H16, W16))
        v16_2d = self.ring_mix_s16(v16_2d, optics)
        vol_s16 = v16_2d.view(B, K, C16, H16, W16).permute(0, 2, 1, 3, 4).contiguous()
        return self.axial_s16(vol_s16)

    def _fine_s2_v5(self, vol_s2):
        return self.strip_res_s2(vol_s2 + self.fine_s2_block(vol_s2))

    def _fuse_s4_v5(self, vol_s4, vol_s8):
        vol_s4 = vol_s4 + self._upsample_proj(vol_s8, self.up8to4_proj, vol_s4.shape[-2:])
        return self.strip_res_s4(self.axial_s4(vol_s4))

    def forward(
        self,
        u2: torch.Tensor,
        u4: torch.Tensor,
        u8: torch.Tensor,
        f16: torch.Tensor,
        raw_vol_s2: torch.Tensor,
        optics: torch.Tensor,
        raw_poly_s2: Optional[torch.Tensor] = None,
        raw_cpx_s2: Optional[torch.Tensor] = None,
        res_slots: Optional[list] = None,
        static_phys_s2: Optional[torch.Tensor] = None,
        pod_phys_s2: Optional[torch.Tensor] = None,
        z_range: Optional[torch.Tensor] = None,
        use_cross_slot: bool = True,
        return_slot_weights: bool = False,
    ):
        res_slots = list(res_slots) if res_slots else []
        use_ckpt = self.training and torch.is_grad_enabled()

        vol_s2 = _ckpt(self._base_vol_core_v5, u2, raw_vol_s2, optics, z_range) if use_ckpt else self._base_vol_core_v5(u2, raw_vol_s2, optics, z_range)
        if raw_poly_s2 is not None:
            vol_s2 = _ckpt(self._poly_raw_stage, vol_s2, raw_poly_s2, optics) if use_ckpt else self._poly_raw_stage(vol_s2, raw_poly_s2, optics)
        if raw_cpx_s2 is not None:
            vol_s2 = _ckpt(self._cpx_raw_stage, vol_s2, raw_cpx_s2, optics) if use_ckpt else self._cpx_raw_stage(vol_s2, raw_cpx_s2, optics)

        slot_weights_3d = None
        if res_slots and use_cross_slot and (static_phys_s2 is not None or pod_phys_s2 is not None):
            B, _, H2, W2 = u2.shape
            dev, dt = vol_s2.device, vol_s2.dtype
            zero_f = None
            zero_r = torch.zeros((B, 1, 1, H2, W2), device=dev, dtype=dt)
            zero_p = torch.zeros((B, 4, H2, W2), device=dev, dtype=dt)
            feat_map = {}
            for slot, pv, p2, er, ppoly, pcpx in res_slots:
                rf, rel5d = self._slot_rfeat(slot, pv, p2, er)
                feat_map[slot] = (rf, rel5d, ppoly, pcpx)
                if zero_f is None:
                    zero_f = torch.zeros_like(rf)
            f_st, rel_st, _, _ = feat_map.get("static", (zero_f, zero_r, None, None))
            f_pd, rel_pd, _, _ = feat_map.get("pod", (zero_f, zero_r, None, None))
            p_st = static_phys_s2 if static_phys_s2 is not None else zero_p
            p_pd = pod_phys_s2 if pod_phys_s2 is not None else zero_p
            if use_ckpt:
                dg_s, dg_p, slot_weights_3d = _ckpt(self.cross_slot_attn3d, vol_s2, f_st, f_pd, p_st, p_pd, rel_st, rel_pd, optics)
            else:
                dg_s, dg_p, slot_weights_3d = self.cross_slot_attn3d(vol_s2, f_st, f_pd, p_st, p_pd, rel_st, rel_pd, optics)
            for slot, _, _, _, _, _ in res_slots:
                rf, rel5d, ppoly, pcpx = feat_map[slot]
                dg_cur = dg_s if slot == "static" else dg_p
                fn = self._res_static_v5 if slot == "static" else self._res_pod_v5
                vol_s2 = _ckpt(fn, vol_s2, rf, rel5d, dg_cur, ppoly, pcpx) if use_ckpt else fn(vol_s2, rf, rel5d, dg_cur, ppoly, pcpx)
        else:
            for slot, pv, p2, er, ppoly, pcpx in res_slots:
                rf, rel5d = self._slot_rfeat(slot, pv, p2, er)
                fn = self._res_static_v5 if slot == "static" else self._res_pod_v5
                vol_s2 = _ckpt(fn, vol_s2, rf, rel5d, None, ppoly, pcpx) if use_ckpt else fn(vol_s2, rf, rel5d, None, ppoly, pcpx)

        vol_s2_fine = _ckpt(self._fine_s2_v5, vol_s2) if use_ckpt else self._fine_s2_v5(vol_s2)
        vol_s4, vol_s8 = _ckpt(self._coarse_s8_down_v5, vol_s2, u4, u8, optics, z_range) if use_ckpt else self._coarse_s8_down_v5(vol_s2, u4, u8, optics, z_range)
        vol_s16 = _ckpt(self._coarse_s16_v5, vol_s8, f16, optics, z_range) if use_ckpt else self._coarse_s16_v5(vol_s8, f16, optics, z_range)
        vol_s8 = _ckpt(self._fuse_s8_deform_stage, vol_s8, vol_s16) if use_ckpt else self._fuse_s8_deform_stage(vol_s8, vol_s16)
        vol_s8 = _ckpt(self._fuse_s8_ring_axial_stage, vol_s8, optics) if use_ckpt else self._fuse_s8_ring_axial_stage(vol_s8, optics)
        vol_s4 = _ckpt(self._fuse_s4_v5, vol_s4, vol_s8) if use_ckpt else self._fuse_s4_v5(vol_s4, vol_s8)
        fused_s2 = _ckpt(self._out_fuse_stage, vol_s2_fine, vol_s4) if use_ckpt else self._out_fuse_stage(vol_s2_fine, vol_s4)
        head8 = self.out_head(fused_s2)
        scale1, vote3 = _ckpt(self._ccv_head_stage, fused_s2) if use_ckpt else self._ccv_head_stage(fused_s2)
        if return_slot_weights:
            return head8, scale1, vote3, slot_weights_3d
        return head8, scale1, vote3


class MultiMagPhysV5Net(MultiMagPhysV4SlotAttnNet):
    """HoloResNet v5: Movable-band + Complex `Re/Im` + Anisotropic Ridge + D4 Strip Conv (`0 BN`)."""

    def __init__(self, seed: int = 20261227, use_level2_cross_slot: bool = True):
        super().__init__(seed=seed, use_level2_cross_slot=use_level2_cross_slot)
        self.version = "multimag_phys_v5"
        self.slab20_head = PhysDeformSlab20HeadV5(c2=24, c4=40, c8=80, c16=96, num_slabs=20)

    def is_new_v5_param(self, name: str) -> bool:
        return any(tok in name for tok in ("range_pe_", "cpx_", "strip_res_"))

    def forward(
        self,
        raw_base: torch.Tensor,
        raw_vol_s2: torch.Tensor,
        *,
        raw_poly_s2: Optional[torch.Tensor] = None,
        raw_cpx_s2: Optional[torch.Tensor] = None,
        static_res_4ch: Optional[torch.Tensor] = None,
        static_prop_vol_s2: Optional[torch.Tensor] = None,
        static_prop_2d_s2: Optional[torch.Tensor] = None,
        static_prop_poly_s2: Optional[torch.Tensor] = None,
        static_prop_cpx_s2: Optional[torch.Tensor] = None,
        static_phys_s2: Optional[torch.Tensor] = None,
        pod_res_4ch: Optional[torch.Tensor] = None,
        pod_prop_vol_s2: Optional[torch.Tensor] = None,
        pod_prop_2d_s2: Optional[torch.Tensor] = None,
        pod_prop_poly_s2: Optional[torch.Tensor] = None,
        pod_prop_cpx_s2: Optional[torch.Tensor] = None,
        pod_phys_s2: Optional[torch.Tensor] = None,
        optics: Optional[torch.Tensor] = None,
        z_range: Optional[torch.Tensor] = None,
        return_aux: bool = False,
        return_gate_maps: bool = False,
    ):
        B = raw_vol_s2.shape[0]
        if optics is None:
            optics = optics_phys_vector(5.0, 4.0, 532.0, device=raw_base.device).unsqueeze(0).expand(B, -1)
        elif optics.ndim == 1:
            optics = optics.unsqueeze(0).expand(B, -1)
        optics = optics.to(device=raw_base.device, dtype=raw_base.dtype)

        use_ckpt = self.training and torch.is_grad_enabled()
        film = self.optics_mlp(optics)
        gamma, beta = film.chunk(2, dim=-1)
        g2, g4, g8, g16 = gamma.split((48, 80, 128, 176), dim=-1)
        b2, b4, b8, b16 = beta.split((48, 80, 128, 176), dim=-1)

        if use_ckpt:
            f2, f4, f8, f16 = _ckpt(self._encode_trunk, raw_base, raw_vol_s2, g2, b2, g4, b4, g8, b8, g16, b16)
        else:
            f2, f4, f8, f16 = self._encode_trunk(raw_base, raw_vol_s2, g2, b2, g4, b4, g8, b8, g16, b16)

        if return_aux:
            u2_r, u4_r, u8_r = _ckpt(self._decode_2d, f2, f4, f8, f16) if use_ckpt else self._decode_2d(f2, f4, f8, f16)
            h8_a, s1_a, v3_a = self.slab20_head(
                u2_r, u4_r, u8_r, f16, raw_vol_s2, optics,
                raw_poly_s2=raw_poly_s2, raw_cpx_s2=raw_cpx_s2,
                res_slots=None, z_range=z_range,
            )
            aux = {"3d_20": h8_a, "scale_20": s1_a, "vote_20": v3_a}
        else:
            aux = None

        active_slots = []
        alpha_maps: Dict[str, Optional[torch.Tensor]] = {"alpha_static": None, "alpha_pod": None}
        for slot_name, r4c, pv, p2d, ppoly, pcpx, phys_s2 in (
            ("static", static_res_4ch, static_prop_vol_s2, static_prop_2d_s2, static_prop_poly_s2, static_prop_cpx_s2, static_phys_s2),
            ("pod", pod_res_4ch, pod_prop_vol_s2, pod_prop_2d_s2, pod_prop_poly_s2, pod_prop_cpx_s2, pod_phys_s2),
        ):
            eff_s2 = self._eff_rel(r4c, p2d, pv)
            if eff_s2 is not None:
                if phys_s2 is not None:
                    gate_mod = self.phys_rel_static if slot_name == "static" else self.phys_rel_pod
                    eff_s2 = gate_mod(phys_s2, eff_s2, optics)
                    alpha_maps[f"alpha_{slot_name}"] = eff_s2
                side_fn = self._run_side_static if slot_name == "static" else self._run_side_pod
                r2, r4, r8, es2, es4, es8 = _ckpt(side_fn, r4c, pv, p2d, eff_s2) if use_ckpt else side_fn(r4c, pv, p2d, eff_s2)
                active_slots.append((slot_name, r2, r4, r8, es2, es4, es8, pv, p2d, ppoly, pcpx))

        if not active_slots:
            u2_r, u4_r, u8_r = _ckpt(self._decode_2d, f2, f4, f8, f16) if use_ckpt else self._decode_2d(f2, f4, f8, f16)
            h8, s1, v3 = self.slab20_head(
                u2_r, u4_r, u8_r, f16, raw_vol_s2, optics,
                raw_poly_s2=raw_poly_s2, raw_cpx_s2=raw_cpx_s2,
                res_slots=None, z_range=z_range,
            )
            out = {"3d_20": h8, "scale_20": s1, "vote_20": v3}
            if return_gate_maps:
                out["gate_maps"] = {"alpha_static": None, "alpha_pod": None, "slot_weights_3d": None}
            return (out, None) if return_aux else out

        f8_m, f4_m, f2_m = f8, f4, f2
        for slot_name, r2, r4, r8, es2, es4, es8, _, _, _, _ in active_slots:
            _, _, _, d8, g8_fn, d4, g4_fn, d2, g2_fn = self._side_layers(slot_name)
            f8_m = self._apply_gate(f8_m, r8, es8, d8, g8_fn)
            f4_m = self._apply_gate(f4_m, r4, es4, d4, g4_fn)
            f2_m = self._apply_gate(f2_m, r2, es2, d2, g2_fn)

        u2, u4, u8 = _ckpt(self._decode_2d, f2_m, f4_m, f8_m, f16) if use_ckpt else self._decode_2d(f2_m, f4_m, f8_m, f16)
        res_slots = [(sn, pv, p2d, es2, ppoly, pcpx) for sn, _, _, _, es2, _, _, pv, p2d, ppoly, pcpx in active_slots]
        if return_gate_maps:
            h8, s1, v3, slot_w = self.slab20_head(
                u2, u4, u8, f16, raw_vol_s2, optics,
                raw_poly_s2=raw_poly_s2, raw_cpx_s2=raw_cpx_s2,
                res_slots=res_slots, static_phys_s2=static_phys_s2, pod_phys_s2=pod_phys_s2,
                z_range=z_range, use_cross_slot=self.use_level2_cross_slot, return_slot_weights=True,
            )
            out = {
                "3d_20": h8, "scale_20": s1, "vote_20": v3,
                "gate_maps": {
                    "alpha_static": alpha_maps["alpha_static"],
                    "alpha_pod": alpha_maps["alpha_pod"],
                    "slot_weights_3d": slot_w,
                },
            }
        else:
            h8, s1, v3 = self.slab20_head(
                u2, u4, u8, f16, raw_vol_s2, optics,
                raw_poly_s2=raw_poly_s2, raw_cpx_s2=raw_cpx_s2,
                res_slots=res_slots, static_phys_s2=static_phys_s2, pod_phys_s2=pod_phys_s2,
                z_range=z_range, use_cross_slot=self.use_level2_cross_slot, return_slot_weights=False,
            )
            out = {"3d_20": h8, "scale_20": s1, "vote_20": v3}
        return (out, aux) if return_aux else out


def load_v4_pga_into_v5(model_v5: MultiMagPhysV5Net, ckpt_path: Path) -> Tuple[List[str], List[str]]:
    """Warm-start all 488 tensors from `v4_dual_pga_step400_ema.pt` into `MultiMagPhysV5Net`."""
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = state["ema"] if "ema" in state else state
    missing, unexpected = model_v5.load_state_dict(sd, strict=False)
    assert len(unexpected) == 0, f"Unexpected keys loading v4_pga -> v5: {unexpected[:10]}"
    bad_miss = [k for k in missing if not model_v5.is_new_v5_param(k)]
    assert len(bad_miss) == 0, f"Non-v5 keys missing in warm-start: {bad_miss[:10]}"
    return list(missing), list(unexpected)


@torch.no_grad()
def decode_phys_v5(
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
) -> np.ndarray:
    """Decode `v5` outputs mapping slab indices linearly onto `[z_min_mm, z_max_mm]` with optional CCV vote boost."""
    if vote_boost > 0.0 and "vote_20" in out_dict:
        head = out_dict["3d_20"].clone()
        vote = out_dict["vote_20"][0].float()  # (3, K, H2, W2)
        p_fg = torch.sigmoid(head[0, 0].float())
        # Sparse foreground splatting along inward (vx, vy) vectors
        fg_mask = p_fg >= 0.25
        if bool(fg_mask.any()):
            K, H2, W2 = p_fg.shape
            kk, yy, xx = fg_mask.nonzero(as_tuple=True)
            w_fg = p_fg[kk, yy, xx]
            tx = (xx.float() + vote[1, kk, yy, xx] * 16.0).round().long().clamp(0, W2 - 1)
            ty = (yy.float() + vote[2, kk, yy, xx] * 16.0).round().long().clamp(0, H2 - 1)
            flat_idx = (kk * (H2 * W2) + ty * W2 + tx)
            vote_map = torch.zeros(K * H2 * W2, device=head.device, dtype=torch.float32)
            vote_map.scatter_add_(0, flat_idx, w_fg)
            vote_map = torch.tanh(vote_map.view(K, H2, W2) / 3.0)
            p_3d = torch.sigmoid(head[0, 0].float())
            p_new = (p_3d + float(vote_boost) * vote_map * (1.0 - p_3d)).clamp(1e-5, 1.0 - 1e-5)
            head[0, 0] = torch.logit(p_new).to(dtype=head.dtype)
        dec_in = {**out_dict, "3d_20": head}
    else:
        dec_in = out_dict

    cands = decode_phys_deform_v2(
        dec_in, raw_vol_s2=raw_vol_s2, prop_vol_s2=prop_vol_s2,
        pitch_um=pitch_um, limit=limit, halo_dedup=halo_dedup,
    )
    if len(cands) and (abs(float(z_min_mm)) > 1e-6 or abs(float(z_max_mm) - 100.0) > 1e-6):
        span = float(z_max_mm) - float(z_min_mm)
        cands = cands.copy()
        cands[:, 3] = float(z_min_mm) + (cands[:, 3] / 100.0) * span
    return cands


def stitch_two_band_detections(
    cands_lo: np.ndarray,
    cands_hi: np.ndarray,
    *,
    limit: int = 600,
    seam_dz_mm: float = 3.5,
    seam_dxy_px: float = 6.0,
) -> np.ndarray:
    """Stitch `[0, 50]` and `[50, 100]` detections `(x, y, score, z)` with overlap seam dedup."""
    if len(cands_lo) == 0:
        return cands_hi[:limit]
    if len(cands_hi) == 0:
        return cands_lo[:limit]
    all_c = np.vstack((cands_lo, cands_hi))
    order = np.argsort(-all_c[:, 2], kind="stable")
    all_c = all_c[order]
    kept = []
    for row in all_c:
        x, y, sc, z = float(row[0]), float(row[1]), float(row[2]), float(row[3])
        if 44.0 <= z <= 56.0 and kept:
            k_arr = np.asarray(kept, dtype=np.float64)
            dxy = np.hypot(k_arr[:, 0] - x, k_arr[:, 1] - y)
            dz = np.abs(k_arr[:, 3] - z)
            if bool(((dxy <= seam_dxy_px) & (dz <= seam_dz_mm)).any()):
                continue
        kept.append(row)
        if len(kept) >= limit:
            break
    return np.asarray(kept, dtype=all_c.dtype) if kept else np.zeros((0, 4), dtype=all_c.dtype)


__all__ = [
    "ComplexRidgeStem3D",
    "GatedComplexRidgeRes3D",
    "StripRes3D",
    "RangePEAdapter",
    "PhysDeformSlab20HeadV5",
    "MultiMagPhysV5Net",
    "load_v4_pga_into_v5",
    "decode_phys_v5",
    "stitch_two_band_detections",
    "optics_phys_vector",
    "to_fast_device",
]
