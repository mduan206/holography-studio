"""Plan A (TRAIN-009): HoloResNet v5 with Orthogonal 7-ch Competitive Cross-Slot Routing.

Strictly isolated extension inheriting `MultiMagPhysV5Net` (leaves frozen `v5_model.py`,
`v4_slot_attn.py`, and `v4_model.py` completely untouched):
  1. `OrthoPhysReliabilityGate2D` (7-ch, D4-equivariant, 0 BN, smooth prior >= 0.15).
  2. `CompetitiveCrossSlotRouter3D` (14-ch contrastive phys, D4-equivariant, 0 BN,
     learnable temperature `tau = exp(log_tau).clamp(0.35, 2.0)`, exact sum-to-1 simplex).
  3. `PhysDeformSlab20HeadV5Ortho`: exact convex simplex mixing over `(vol_raw, vol_static, vol_pod)`
     where each slot's candidate 3D volume is computed independently from `vol_raw`.
  4. `load_v5_into_v5_ortho`: exact warm-start from `v5_best_ema.pt` expanding only the new
     contrastive channels (zero-init) and resetting `slot_head` / `log_tau`.
  5. `physics_routing_guidance_loss`: gentle margin-deadzone hinge guidance when all 3 slots active.
"""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

ORTHO_DIR = Path(__file__).resolve().parent
ABL_DIR = ORTHO_DIR.parent
V5_DIR = ABL_DIR / "multimag_v5_phys"
V4_DIR = ABL_DIR / "multimag_v4_phys"
DEPTH_DIR = ABL_DIR.parents[1] / "depth reconstruction"
for _p in (str(V5_DIR), str(V4_DIR), str(ABL_DIR), str(DEPTH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from v4_model import _ckpt, _conv2d_gn_silu, _gn  # noqa: E402
from v4_slot_attn import _D4SymDWConv2d, _D4SymDWConv3d  # noqa: E402
from v5_model import MultiMagPhysV5Net, PhysDeformSlab20HeadV5  # noqa: E402


class OrthoPhysReliabilityGate2D(nn.Module):
    """Level 1: D4-equivariant 7-ch physical reliability gate with smooth dark-zone prior."""

    def __init__(self, in_ch: int = 7, hidden: int = 16, prior_lo: float = 10.0, prior_hi: float = 35.0):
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

        self.dw_local = _D4SymDWConv2d(hidden, padding=1, dilation=1)
        self.dw_ctx = _D4SymDWConv2d(hidden, padding=2, dilation=2)
        self.norm = _gn(hidden)
        self.act = nn.SiLU(inplace=True)

        self.out_logit = nn.Conv2d(hidden, 1, kernel_size=1, bias=True)
        nn.init.zeros_(self.out_logit.weight)
        nn.init.zeros_(self.out_logit.bias)

    def _prior_prob(self, bg_norm_s2: torch.Tensor) -> torch.Tensor:
        bg_dn = bg_norm_s2.float() * 255.0
        p = (bg_dn - self.prior_lo) / self.prior_span
        return p.clamp(0.15, 0.97)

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


class CompetitiveCrossSlotRouter3D(nn.Module):
    """Level 2: D4-equivariant 3D competitive simplex router over (Raw, Static, POD)."""

    def __init__(self, c_vol: int = 24, c_mid: int = 8, phys_ch: int = 7):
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
        with torch.no_grad():
            self.slot_head.bias.copy_(torch.tensor([-0.5, 0.25, 0.25], dtype=torch.float32))
        self.log_tau = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    def current_tau(self) -> float:
        return float(self.log_tau.detach().float().exp().clamp(0.35, 2.0).item())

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
    ) -> torch.Tensor:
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

        tau = self.log_tau.float().exp().clamp(0.35, 2.0)
        logits = self.slot_head(h).float().clamp(-6.0, 6.0) / tau
        neg_inf = torch.tensor(-1e4, device=logits.device, dtype=torch.float32)
        has_s = rel_s_5d.float() > 0
        has_p = rel_p_5d.float() > 0
        l_raw = logits[:, 0:1]
        l_st = torch.where(has_s, logits[:, 1:2], neg_inf)
        l_pd = torch.where(has_p, logits[:, 2:3], neg_inf)
        slot_w = torch.softmax(torch.cat((l_raw, l_st, l_pd), dim=1), dim=1)
        return slot_w


class PhysDeformSlab20HeadV5Ortho(PhysDeformSlab20HeadV5):
    """Extends `PhysDeformSlab20HeadV5` with exact convex simplex competitive slot mixing."""

    def __init__(self, c2: int = 24, c4: int = 40, c8: int = 80, c16: int = 96, num_slabs: int = 20):
        super().__init__(c2=c2, c4=c4, c8=c8, c16=c16, num_slabs=num_slabs)
        self.cross_slot_attn3d = CompetitiveCrossSlotRouter3D(c_vol=c2, c_mid=8, phys_ch=7)

    def _res_static_v5_nodg(self, vol, rf, rel5d, ppoly, pcpx):
        return self._apply_res_v5(vol, "static", rf, rel5d, None, ppoly, pcpx)

    def _res_pod_v5_nodg(self, vol, rf, rel5d, ppoly, pcpx):
        return self._apply_res_v5(vol, "pod", rf, rel5d, None, ppoly, pcpx)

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
            vol_raw = vol_s2
            B, _, H2, W2 = u2.shape
            dev, dt = vol_raw.device, vol_raw.dtype
            zero_f = None
            zero_r = torch.zeros((B, 1, 1, H2, W2), device=dev, dtype=dt)
            zero_p = torch.zeros((B, 7, H2, W2), device=dev, dtype=dt)

            feat_map: Dict[str, Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]] = {}
            cand_vols: Dict[str, torch.Tensor] = {}
            for slot, pv, p2, er, ppoly, pcpx in res_slots:
                rf, rel5d = self._slot_rfeat(slot, pv, p2, er)
                feat_map[slot] = (rf, rel5d, ppoly, pcpx)
                if zero_f is None:
                    zero_f = torch.zeros_like(rf)
                # Compute each slot's full standalone candidate 3D volume directly from vol_raw
                fn = self._res_static_v5_nodg if slot == "static" else self._res_pod_v5_nodg
                cand_vols[slot] = _ckpt(fn, vol_raw, rf, rel5d, ppoly, pcpx) if use_ckpt else fn(vol_raw, rf, rel5d, ppoly, pcpx)

            f_st, rel_st, _, _ = feat_map.get("static", (zero_f, zero_r, None, None))
            f_pd, rel_pd, _, _ = feat_map.get("pod", (zero_f, zero_r, None, None))
            p_st = static_phys_s2 if static_phys_s2 is not None else zero_p
            p_pd = pod_phys_s2 if pod_phys_s2 is not None else zero_p

            if use_ckpt:
                slot_weights_3d = _ckpt(self.cross_slot_attn3d, vol_raw, f_st, f_pd, p_st, p_pd, rel_st, rel_pd, optics)
            else:
                slot_weights_3d = self.cross_slot_attn3d(vol_raw, f_st, f_pd, p_st, p_pd, rel_st, rel_pd, optics)

            # Exact convex simplex combination: w_raw + w_static + w_pod == 1.0 over active slots
            w_raw = slot_weights_3d[:, 0:1].to(dtype=dt)
            vol_s2 = w_raw * vol_raw
            if "static" in cand_vols:
                vol_s2 = vol_s2 + slot_weights_3d[:, 1:2].to(dtype=dt) * cand_vols["static"]
            if "pod" in cand_vols:
                vol_s2 = vol_s2 + slot_weights_3d[:, 2:3].to(dtype=dt) * cand_vols["pod"]
        else:
            for slot, pv, p2, er, ppoly, pcpx in res_slots:
                rf, rel5d = self._slot_rfeat(slot, pv, p2, er)
                fn = self._res_static_v5_nodg if slot == "static" else self._res_pod_v5_nodg
                vol_s2 = _ckpt(fn, vol_s2, rf, rel5d, ppoly, pcpx) if use_ckpt else fn(vol_s2, rf, rel5d, ppoly, pcpx)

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


class MultiMagPhysV5OrthoNet(MultiMagPhysV5Net):
    """HoloResNet v5 + 7-ch OrthoPhysReliabilityGate2D + CompetitiveCrossSlotRouter3D."""

    def __init__(self, seed: int = 20261229, use_level2_cross_slot: bool = True):
        super().__init__(seed=seed, use_level2_cross_slot=use_level2_cross_slot)
        self.version = "multimag_phys_v5_ortho"
        self.phys_rel_static = OrthoPhysReliabilityGate2D(in_ch=7, hidden=16, prior_lo=10.0, prior_hi=35.0)
        self.phys_rel_pod = OrthoPhysReliabilityGate2D(in_ch=7, hidden=16, prior_lo=10.0, prior_hi=35.0)
        self.slab20_head = PhysDeformSlab20HeadV5Ortho(c2=24, c4=40, c8=80, c16=96, num_slabs=20)

    def is_router_param(self, name: str) -> bool:
        return ("phys_rel_" in name) or ("cross_slot_attn3d" in name)


def load_v5_into_v5_ortho(model: MultiMagPhysV5OrthoNet, ckpt_path: Path) -> Dict[str, int]:
    """Warm-start `MultiMagPhysV5OrthoNet` from `v5_best_ema.pt` with exact channel mapping."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    src = ck["ema"] if "ema" in ck else ck
    dst_shapes = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    new_sd: Dict[str, torch.Tensor] = {}

    fresh_skip = {
        "slab20_head.cross_slot_attn3d.log_tau",
        "slab20_head.cross_slot_attn3d.slot_head.weight",
        "slab20_head.cross_slot_attn3d.slot_head.bias",
    }
    expanded = 0
    copied = 0
    for k, v in src.items():
        if k in fresh_skip:
            continue
        if k in ("phys_rel_static.in_proj.0.weight", "phys_rel_pod.in_proj.0.weight"):
            # (16, 4, 1, 1) -> (16, 7, 1, 1), zero-init contrastive channels 4..6
            w_new = torch.zeros(dst_shapes[k], dtype=v.dtype)
            w_new[:, :4] = v
            new_sd[k] = w_new
            expanded += 1
        elif k == "slab20_head.cross_slot_attn3d.proj_phys.weight":
            # (8, 8, 1, 1) -> (8, 14, 1, 1): static[0:4] -> [0:4], pod[4:8] -> [7:11]
            w_new = torch.zeros(dst_shapes[k], dtype=v.dtype)
            w_new[:, 0:4] = v[:, 0:4]
            w_new[:, 7:11] = v[:, 4:8]
            new_sd[k] = w_new
            expanded += 1
        else:
            new_sd[k] = v
            copied += 1

    missing, unexpected = model.load_state_dict(new_sd, strict=False)
    assert len(unexpected) == 0, f"Unexpected keys loading v5 -> v5_ortho: {unexpected}"
    bad_miss = [k for k in missing if k not in fresh_skip]
    assert len(bad_miss) == 0, f"Unexpected missing keys loading v5 -> v5_ortho: {bad_miss}"
    assert expanded == 3, f"Expected 3 expanded tensors, got {expanded}"
    return {"copied": copied, "expanded": expanded, "fresh_reset": len(missing)}


def physics_routing_guidance_loss(slot_weights_3d: torch.Tensor, route_aux_s2: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Gentle hinge-margin physics routing loss (active ONLY when all 3 slots are active)."""
    w_2d = slot_weights_3d.float().mean(dim=2)  # (B, 3, H2, W2)
    w_raw = w_2d[:, 0:1]
    w_st = w_2d[:, 1:2]
    w_pd = w_2d[:, 2:3]

    g = route_aux_s2["gain_p_over_s"].float().to(device=w_2d.device)
    sr = route_aux_s2["stat_risk"].float().to(device=w_2d.device)

    m_pod = (g > 0.15).float()
    l_pod = (F.relu(0.10 - (w_pd - w_st)) * m_pod).sum() / m_pod.sum().clamp_min(1.0)
    m_st = (g < -0.15).float()
    l_st = (F.relu(0.10 - (w_st - w_pd)) * m_st).sum() / m_st.sum().clamp_min(1.0)
    m_raw = (sr > 0.45).float()
    l_raw = (F.relu(0.25 - w_raw) * m_raw).sum() / m_raw.sum().clamp_min(1.0)
    return l_pod + l_st + 0.5 * l_raw


__all__ = [
    "OrthoPhysReliabilityGate2D",
    "CompetitiveCrossSlotRouter3D",
    "PhysDeformSlab20HeadV5Ortho",
    "MultiMagPhysV5OrthoNet",
    "load_v5_into_v5_ortho",
    "physics_routing_guidance_loss",
]
