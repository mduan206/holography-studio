"""Physics-Guided Learnable Reliability Gate + Cross-Slot Depth Attention for HoloResNet v4.

Isolated extension preserving frozen `v4_model.py` and `v4_loss.py`:
  1. `build_bg_phys_4ch_s2`: online GPU 4-channel physical quality map `(1, 4, H/2, W/2)`
     [bg_dn/255, log1p(mad/5)/3, n_eff_frac, local_snr_tanh], computed AFTER augmentation.
  2. `PhysReliabilityGate2D` (Level 1): D4-equivariant, 0-BN, optics-conditioned residual logit gate
     initialized at the B6 (12-35 DN) soft prior so step 0 starts smoothly and training breaks
     through the 1D DN Pareto curve using temporal MAD, effective reference count, SNR & optics.
  3. `CrossSlotSlabAttention3D` (Level 2): D4-equivariant, 0-BN, lightweight (c_mid=8) 3D
     competition attention across (Raw, Static, POD) outputting per-voxel gate logit deltas
     `dg_static`, `dg_pod` (exact 0.0 at step 0) and interpretable `slot_weights_3d`.
  4. `MultiMagPhysV4SlotAttnNet`: inherits `MultiMagPhysV4Net`, supports 396/396 warm start from
     v3 `B6 Step 600 EMA` (or 482/482 from `v4`), strict bitwise zero-slot invariance, and
     `return_gate_maps=True` for interpretability diagnostics.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from v4_model import (
    MultiMagPhysV4Net,
    PhysDeformSlab20HeadV4,
    _ckpt,
    _conv2d_gn_silu,
    _gn,
    load_v3_ema_into_v4,
    optics_phys_vector,
    to_fast_device,
)


def _sym_d4_spatial(w: torch.Tensor) -> torch.Tensor:
    """Exact dihedral D4 symmetrization over the last two spatial axes."""
    a = 0.25 * (w + w.flip(-1) + w.flip(-2) + w.flip((-2, -1)))
    return 0.5 * (a + a.transpose(-2, -1))


class _D4SymDWConv2d(nn.Conv2d):
    """Depthwise 3x3 Conv2d with exact D4-equivariant spatial kernel."""

    def __init__(self, channels: int, padding: int = 1, dilation: int = 1):
        super().__init__(channels, channels, kernel_size=3, padding=padding, dilation=dilation, groups=channels, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, _sym_d4_spatial(self.weight), None, self.stride, self.padding, self.dilation, self.groups)


class _D4SymDWConv3d(nn.Conv3d):
    """Depthwise (3,3,3) Conv3d with exact D4-equivariant (H, W) spatial kernel."""

    def __init__(self, channels: int, padding: int = 1):
        super().__init__(channels, channels, kernel_size=(3, 3, 3), padding=padding, groups=channels, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv3d(x, _sym_d4_spatial(self.weight), None, self.stride, self.padding, self.dilation, self.groups)


def build_bg_phys_4ch_s2(
    tgt_hw: torch.Tensor,
    bg_hw: torch.Tensor,
    mad_hw: torch.Tensor,
    neff_hw: torch.Tensor,
) -> torch.Tensor:
    """Build `(1, 4, H/2, W/2)` float32 physical quality map on GPU after augmentation."""
    tgt_f = tgt_hw.float()
    bg_c = bg_hw.float().clamp(0.0, 255.0)
    mad_c = mad_hw.float().clamp(0.0, 255.0)
    ch_bg = bg_c / 255.0
    ch_mad = torch.log1p(mad_c / 5.0) / 3.0
    ch_neff = neff_hw.float().clamp(0.0, 1.0)
    noise_floor = (mad_c + torch.sqrt(bg_c + 12.0)).clamp_min(1.0)
    ch_snr = torch.tanh((tgt_f - bg_c).abs() / noise_floor)
    phys = torch.stack((ch_bg, ch_mad, ch_neff, ch_snr), dim=0).unsqueeze(0)
    return F.avg_pool2d(phys, kernel_size=2, stride=2)


class PhysReliabilityGate2D(nn.Module):
    """Level 1: Learnable pixel-wise reliability gate conditioned on `(bg_phys_4ch, optics)`."""

    def __init__(self, in_ch: int = 4, hidden: int = 16, prior_lo: float = 12.0, prior_hi: float = 35.0):
        super().__init__()
        self.prior_lo = float(prior_lo)
        self.prior_span = float(max(prior_hi - prior_lo, 1.0))

        self.in_proj = _conv2d_gn_silu(in_ch, hidden, kernel=1)
        self.opt_film = nn.Sequential(
            nn.Linear(5, 24),
            nn.SiLU(inplace=True),
            nn.Linear(24, 2 * hidden),
        )
        nn.init.zeros_(self.opt_film[-1].weight)
        nn.init.zeros_(self.opt_film[-1].bias)

        # Strictly D4-equivariant symmetric multi-scale depthwise convolutions
        self.dw_local = _D4SymDWConv2d(hidden, padding=1, dilation=1)
        self.dw_ctx = _D4SymDWConv2d(hidden, padding=2, dilation=2)
        self.norm = _gn(hidden)
        self.act = nn.SiLU(inplace=True)

        # Zero-init output: delta_logit == 0 at step 0 -> exact B6 soft prior
        self.out_logit = nn.Conv2d(hidden, 1, kernel_size=1, bias=True)
        nn.init.zeros_(self.out_logit.weight)
        nn.init.zeros_(self.out_logit.bias)

    def _prior_prob(self, bg_norm_s2: torch.Tensor) -> torch.Tensor:
        bg_dn = bg_norm_s2.float() * 255.0
        p = ((bg_dn - self.prior_lo) / self.prior_span).clamp(0.0, 1.0).pow(1.5)
        return p.clamp(0.03, 0.97)

    def forward(
        self,
        bg_phys_s2: torch.Tensor,
        hard_rel_s2: torch.Tensor,
        optics: torch.Tensor,
    ) -> torch.Tensor:
        h = self.in_proj(bg_phys_s2.to(dtype=self.in_proj[0].weight.dtype))
        if optics.ndim == 1:
            optics = optics.unsqueeze(0).expand(h.shape[0], -1)
        gb = self.opt_film(optics.to(device=h.device, dtype=h.dtype))
        gamma, beta = gb.chunk(2, dim=-1)
        h = h * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        h = self.act(self.norm(self.dw_local(h) + self.dw_ctx(h)))
        delta = self.out_logit(h).float().clamp(-6.0, 6.0)

        prior_l = torch.logit(self._prior_prob(bg_phys_s2[:, 0:1]))
        hard_f = hard_rel_s2.float()
        alpha = torch.sigmoid(prior_l + delta) * hard_f
        out = torch.where(hard_f > 0, alpha, torch.zeros_like(alpha))
        return out.to(dtype=hard_rel_s2.dtype)


class CrossSlotSlabAttention3D(nn.Module):
    """Level 2: Lightweight D4-equivariant 3D cross-slot competition attention (Raw / Static / POD)."""

    def __init__(self, c_vol: int = 24, c_mid: int = 8, phys_ch: int = 4):
        super().__init__()
        self.proj_raw = nn.Conv3d(c_vol, c_mid, kernel_size=1, bias=False)
        self.proj_static = nn.Conv3d(c_vol, c_mid, kernel_size=1, bias=False)
        self.proj_pod = nn.Conv3d(c_vol, c_mid, kernel_size=1, bias=False)
        self.proj_phys = nn.Conv2d(phys_ch * 2, c_mid, kernel_size=1, bias=False)

        in_tot = c_mid * 4
        self.fuse = nn.Sequential(
            nn.Conv3d(in_tot, c_mid * 2, kernel_size=1, bias=False),
            _gn(c_mid * 2),
            nn.SiLU(inplace=True),
            _D4SymDWConv3d(c_mid * 2, padding=1),
            _gn(c_mid * 2),
            nn.SiLU(inplace=True),
        )
        self.opt_film = nn.Sequential(
            nn.Linear(5, 24),
            nn.SiLU(inplace=True),
            nn.Linear(24, c_mid * 4),
        )
        nn.init.zeros_(self.opt_film[-1].weight)
        nn.init.zeros_(self.opt_film[-1].bias)

        self.slot_head = nn.Conv3d(c_mid * 2, 3, kernel_size=1, bias=True)
        nn.init.zeros_(self.slot_head.weight)
        nn.init.zeros_(self.slot_head.bias)

    def forward(
        self,
        vol_raw: torch.Tensor,
        f_static: torch.Tensor,
        f_pod: torch.Tensor,
        phys_static_s2: torch.Tensor,
        phys_pod_s2: torch.Tensor,
        rel_s_5d: torch.Tensor,
        rel_p_5d: torch.Tensor,
        optics: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        K = vol_raw.shape[2]
        dt = self.proj_raw.weight.dtype
        p_in = torch.cat((phys_static_s2, phys_pod_s2), dim=1).to(dtype=dt)
        p_feat = self.proj_phys(p_in).unsqueeze(2).expand(-1, -1, K, -1, -1)
        x = torch.cat((
            self.proj_raw(vol_raw.to(dtype=dt)),
            self.proj_static(f_static.to(dtype=dt)) * rel_s_5d.to(dtype=dt),
            self.proj_pod(f_pod.to(dtype=dt)) * rel_p_5d.to(dtype=dt),
            p_feat,
        ), dim=1)
        h = self.fuse(x)
        if optics.ndim == 1:
            optics = optics.unsqueeze(0).expand(h.shape[0], -1)
        gb = self.opt_film(optics.to(device=h.device, dtype=h.dtype))
        gamma, beta = gb.chunk(2, dim=-1)
        h = h * (1.0 + gamma[:, :, None, None, None]) + beta[:, :, None, None, None]

        logits = self.slot_head(h).float().clamp(-4.0, 4.0)
        neg_inf = torch.tensor(-1e4, device=logits.device, dtype=torch.float32)
        has_s = rel_s_5d.float() > 0
        has_p = rel_p_5d.float() > 0
        l_raw = logits[:, 0:1]
        l_st = torch.where(has_s, logits[:, 1:2], neg_inf)
        l_pd = torch.where(has_p, logits[:, 2:3], neg_inf)
        slot_w = torch.softmax(torch.cat((l_raw, l_st, l_pd), dim=1), dim=1)

        dg_static = (l_st - l_raw) * has_s.to(torch.float32)
        dg_pod = (l_pd - l_raw) * has_p.to(torch.float32)
        return dg_static.to(dtype=vol_raw.dtype), dg_pod.to(dtype=vol_raw.dtype), slot_w


class PhysDeformSlab20HeadV4SlotAttn(PhysDeformSlab20HeadV4):
    """Extends `PhysDeformSlab20HeadV4` with optional Level-2 3D Cross-Slot Attention."""

    def __init__(self, c2: int = 24, c4: int = 40, c8: int = 80, c16: int = 96, num_slabs: int = 20):
        super().__init__(c2=c2, c4=c4, c8=c8, c16=c16, num_slabs=num_slabs)
        self.cross_slot_attn3d = CrossSlotSlabAttention3D(c_vol=c2, c_mid=8, phys_ch=4)

    def _slot_rfeat(self, slot: str, pv: torch.Tensor, p2: torch.Tensor, er: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        proj = self.res_slab_proj if slot == "static" else self.pod_res_slab_proj
        gain_p = p2[:, 1:2].unsqueeze(2).expand(-1, -1, self.num_slabs, -1, -1)
        gain_h = p2[:, 2:3].unsqueeze(2).expand(-1, -1, self.num_slabs, -1, -1)
        r_in = torch.cat((pv, gain_p, gain_h), dim=1)
        rel5d = er.unsqueeze(2)
        return proj(r_in) * rel5d, rel5d

    def _apply_res_with_dg(
        self,
        vol: torch.Tensor,
        slot: str,
        r_feat: torch.Tensor,
        rel5d: torch.Tensor,
        dg_slot: Optional[torch.Tensor],
        ppoly: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if slot == "static":
            delta, gate, poly_fn = self.res_slab_delta, self.res_slab_gate, self.poly_static_stem
        else:
            delta, gate, poly_fn = self.pod_res_slab_delta, self.pod_res_slab_gate, self.poly_pod_stem
        r_delta = delta(r_feat)
        g_logit = gate(torch.cat((vol, r_feat), dim=1))
        if dg_slot is not None:
            g_logit = g_logit + dg_slot.to(dtype=g_logit.dtype)
        g = torch.sigmoid(g_logit) * rel5d
        out = torch.where(rel5d > 0, vol + g * r_delta, vol)
        if ppoly is not None:
            out = poly_fn(out, ppoly, rel5d)
        return out

    def _res_static_dg(self, vol, r_feat, rel5d, dg_slot, ppoly):
        return self._apply_res_with_dg(vol, "static", r_feat, rel5d, dg_slot, ppoly)

    def _res_pod_dg(self, vol, r_feat, rel5d, dg_slot, ppoly):
        return self._apply_res_with_dg(vol, "pod", r_feat, rel5d, dg_slot, ppoly)

    def forward(
        self,
        u2: torch.Tensor,
        u4: torch.Tensor,
        u8: torch.Tensor,
        f16: torch.Tensor,
        raw_vol_s2: torch.Tensor,
        optics: torch.Tensor,
        raw_poly_s2: Optional[torch.Tensor] = None,
        res_slots: Optional[list] = None,
        static_phys_s2: Optional[torch.Tensor] = None,
        pod_phys_s2: Optional[torch.Tensor] = None,
        use_cross_slot: bool = True,
        return_slot_weights: bool = False,
    ):
        res_slots = list(res_slots) if res_slots else []
        use_ckpt = self.training and torch.is_grad_enabled()

        vol_s2 = (
            _ckpt(self._base_vol_core, u2, raw_vol_s2, optics)
            if use_ckpt else self._base_vol_core(u2, raw_vol_s2, optics)
        )
        if raw_poly_s2 is not None:
            vol_s2 = (
                _ckpt(self._poly_raw_stage, vol_s2, raw_poly_s2, optics)
                if use_ckpt else self._poly_raw_stage(vol_s2, raw_poly_s2, optics)
            )

        slot_weights_3d = None
        if res_slots and use_cross_slot and (static_phys_s2 is not None or pod_phys_s2 is not None):
            B, _, H2, W2 = u2.shape
            dev, dt = vol_s2.device, vol_s2.dtype
            zero_f = None
            zero_r = torch.zeros((B, 1, 1, H2, W2), device=dev, dtype=dt)
            zero_p = torch.zeros((B, 4, H2, W2), device=dev, dtype=dt)

            feat_map: Dict[str, Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]] = {}
            for slot, pv, p2, er, ppoly in res_slots:
                rf, rel5d = self._slot_rfeat(slot, pv, p2, er)
                feat_map[slot] = (rf, rel5d, ppoly)
                if zero_f is None:
                    zero_f = torch.zeros_like(rf)

            f_st, rel_st, _ = feat_map.get("static", (zero_f, zero_r, None))
            f_pd, rel_pd, _ = feat_map.get("pod", (zero_f, zero_r, None))
            p_st = static_phys_s2 if static_phys_s2 is not None else zero_p
            p_pd = pod_phys_s2 if pod_phys_s2 is not None else zero_p

            if use_ckpt:
                dg_s, dg_p, slot_weights_3d = _ckpt(
                    self.cross_slot_attn3d, vol_s2, f_st, f_pd, p_st, p_pd, rel_st, rel_pd, optics
                )
            else:
                dg_s, dg_p, slot_weights_3d = self.cross_slot_attn3d(
                    vol_s2, f_st, f_pd, p_st, p_pd, rel_st, rel_pd, optics
                )
            for slot, _, _, _, _ in res_slots:
                rf, rel5d, ppoly = feat_map[slot]
                dg_cur = dg_s if slot == "static" else dg_p
                fn = self._res_static_dg if slot == "static" else self._res_pod_dg
                vol_s2 = _ckpt(fn, vol_s2, rf, rel5d, dg_cur, ppoly) if use_ckpt else fn(vol_s2, rf, rel5d, dg_cur, ppoly)
        else:
            for slot, pv, p2, er, ppoly in res_slots:
                fn = self._res_static if slot == "static" else self._res_pod
                vol_s2 = _ckpt(fn, vol_s2, pv, p2, er, ppoly) if use_ckpt else fn(vol_s2, pv, p2, er, ppoly)

        vol_s2_fine = _ckpt(self._fine_s2_stage, vol_s2) if use_ckpt else self._fine_s2_stage(vol_s2)
        vol_s4, vol_s8 = (
            _ckpt(self._coarse_s8_down_stage, vol_s2, u4, u8, optics)
            if use_ckpt else self._coarse_s8_down_stage(vol_s2, u4, u8, optics)
        )
        vol_s16 = (
            _ckpt(self._coarse_s16_stage, vol_s8, f16, optics)
            if use_ckpt else self._coarse_s16_stage(vol_s8, f16, optics)
        )
        vol_s8 = (
            _ckpt(self._fuse_s8_deform_stage, vol_s8, vol_s16)
            if use_ckpt else self._fuse_s8_deform_stage(vol_s8, vol_s16)
        )
        vol_s8 = (
            _ckpt(self._fuse_s8_ring_axial_stage, vol_s8, optics)
            if use_ckpt else self._fuse_s8_ring_axial_stage(vol_s8, optics)
        )
        vol_s4 = _ckpt(self._fuse_s4_stage, vol_s4, vol_s8) if use_ckpt else self._fuse_s4_stage(vol_s4, vol_s8)
        fused_s2 = (
            _ckpt(self._out_fuse_stage, vol_s2_fine, vol_s4)
            if use_ckpt else self._out_fuse_stage(vol_s2_fine, vol_s4)
        )
        head8 = self.out_head(fused_s2)
        scale1, vote3 = _ckpt(self._ccv_head_stage, fused_s2) if use_ckpt else self._ccv_head_stage(fused_s2)
        if return_slot_weights:
            return head8, scale1, vote3, slot_weights_3d
        return head8, scale1, vote3


class MultiMagPhysV4SlotAttnNet(MultiMagPhysV4Net):
    """HoloResNet v4 + Level-1 PhysReliabilityGate2D + Level-2 CrossSlotSlabAttention3D."""

    def __init__(self, seed: int = 20261223, use_level2_cross_slot: bool = True):
        super().__init__(seed=seed)
        self.version = "multimag_phys_v4_slot_attn"
        self.use_level2_cross_slot = bool(use_level2_cross_slot)
        self.phys_rel_static = PhysReliabilityGate2D(in_ch=4, hidden=16, prior_lo=12.0, prior_hi=35.0)
        self.phys_rel_pod = PhysReliabilityGate2D(in_ch=4, hidden=16, prior_lo=12.0, prior_hi=35.0)
        self.slab20_head = PhysDeformSlab20HeadV4SlotAttn(c2=24, c4=40, c8=80, c16=96, num_slabs=20)

    def is_new_v4_param(self, name: str) -> bool:
        return super().is_new_v4_param(name) or any(
            tok in name for tok in ("phys_rel_", "cross_slot_attn3d")
        )

    def forward(
        self,
        raw_base: torch.Tensor,
        raw_vol_s2: torch.Tensor,
        *,
        raw_poly_s2: Optional[torch.Tensor] = None,
        static_res_4ch: Optional[torch.Tensor] = None,
        static_prop_vol_s2: Optional[torch.Tensor] = None,
        static_prop_2d_s2: Optional[torch.Tensor] = None,
        static_prop_poly_s2: Optional[torch.Tensor] = None,
        static_phys_s2: Optional[torch.Tensor] = None,
        pod_res_4ch: Optional[torch.Tensor] = None,
        pod_prop_vol_s2: Optional[torch.Tensor] = None,
        pod_prop_2d_s2: Optional[torch.Tensor] = None,
        pod_prop_poly_s2: Optional[torch.Tensor] = None,
        pod_phys_s2: Optional[torch.Tensor] = None,
        optics: Optional[torch.Tensor] = None,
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
            h8_a, s1_a, v3_a = self.slab20_head(u2_r, u4_r, u8_r, f16, raw_vol_s2, optics, raw_poly_s2=raw_poly_s2, res_slots=None)
            aux = {"3d_20": h8_a, "scale_20": s1_a, "vote_20": v3_a}
        else:
            aux = None

        active_slots = []
        alpha_maps: Dict[str, Optional[torch.Tensor]] = {"alpha_static": None, "alpha_pod": None}
        for slot_name, r4c, pv, p2d, ppoly, phys_s2 in (
            ("static", static_res_4ch, static_prop_vol_s2, static_prop_2d_s2, static_prop_poly_s2, static_phys_s2),
            ("pod", pod_res_4ch, pod_prop_vol_s2, pod_prop_2d_s2, pod_prop_poly_s2, pod_phys_s2),
        ):
            eff_s2 = self._eff_rel(r4c, p2d, pv)
            if eff_s2 is not None:
                if phys_s2 is not None:
                    gate_mod = self.phys_rel_static if slot_name == "static" else self.phys_rel_pod
                    eff_s2 = gate_mod(phys_s2, eff_s2, optics)
                    alpha_maps[f"alpha_{slot_name}"] = eff_s2
                side_fn = self._run_side_static if slot_name == "static" else self._run_side_pod
                r2, r4, r8, es2, es4, es8 = _ckpt(side_fn, r4c, pv, p2d, eff_s2) if use_ckpt else side_fn(r4c, pv, p2d, eff_s2)
                active_slots.append((slot_name, r2, r4, r8, es2, es4, es8, pv, p2d, ppoly))

        if not active_slots:
            u2_r, u4_r, u8_r = _ckpt(self._decode_2d, f2, f4, f8, f16) if use_ckpt else self._decode_2d(f2, f4, f8, f16)
            h8, s1, v3 = self.slab20_head(u2_r, u4_r, u8_r, f16, raw_vol_s2, optics, raw_poly_s2=raw_poly_s2, res_slots=None)
            out = {"3d_20": h8, "scale_20": s1, "vote_20": v3}
            if return_gate_maps:
                out["gate_maps"] = {"alpha_static": None, "alpha_pod": None, "slot_weights_3d": None}
            return (out, None) if return_aux else out

        f8_m, f4_m, f2_m = f8, f4, f2
        for slot_name, r2, r4, r8, es2, es4, es8, _, _, _ in active_slots:
            _, _, _, d8, g8_fn, d4, g4_fn, d2, g2_fn = self._side_layers(slot_name)
            f8_m = self._apply_gate(f8_m, r8, es8, d8, g8_fn)
            f4_m = self._apply_gate(f4_m, r4, es4, d4, g4_fn)
            f2_m = self._apply_gate(f2_m, r2, es2, d2, g2_fn)

        u2, u4, u8 = _ckpt(self._decode_2d, f2_m, f4_m, f8_m, f16) if use_ckpt else self._decode_2d(f2_m, f4_m, f8_m, f16)
        res_slots = [(sn, pv, p2d, es2, ppoly) for sn, _, _, _, es2, _, _, pv, p2d, ppoly in active_slots]
        if return_gate_maps:
            h8, s1, v3, slot_w = self.slab20_head(
                u2, u4, u8, f16, raw_vol_s2, optics,
                raw_poly_s2=raw_poly_s2, res_slots=res_slots,
                static_phys_s2=static_phys_s2, pod_phys_s2=pod_phys_s2,
                use_cross_slot=self.use_level2_cross_slot,
                return_slot_weights=True,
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
                raw_poly_s2=raw_poly_s2, res_slots=res_slots,
                static_phys_s2=static_phys_s2, pod_phys_s2=pod_phys_s2,
                use_cross_slot=self.use_level2_cross_slot,
                return_slot_weights=False,
            )
            out = {"3d_20": h8, "scale_20": s1, "vote_20": v3}
        return (out, aux) if return_aux else out


def load_v3_ema_into_v4_pga(model_pga: MultiMagPhysV4SlotAttnNet, ckpt_path: Path) -> Tuple[List[str], List[str]]:
    """Warm-start all 396 v3 EMA tensors into `MultiMagPhysV4SlotAttnNet`."""
    return load_v3_ema_into_v4(model_pga, ckpt_path)


__all__ = [
    "build_bg_phys_4ch_s2",
    "PhysReliabilityGate2D",
    "CrossSlotSlabAttention3D",
    "PhysDeformSlab20HeadV4SlotAttn",
    "MultiMagPhysV4SlotAttnNet",
    "load_v3_ema_into_v4_pga",
    "optics_phys_vector",
    "to_fast_device",
]
