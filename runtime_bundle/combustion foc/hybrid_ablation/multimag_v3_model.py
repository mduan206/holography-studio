"""Next-gen (v3) Multi-Mag Backbone: MultiMagPhysDeformV3Net.

Upgrades over MultiMagPhysDeformNet (v2) for simultaneous 2 px tiny filaments AND 60-175 px huge particles:
1. Preserves all v2 invariants: 100% GroupNorm/LayerNorm (zero BatchNorm), dual `static + pod` gated
   residual slots with strict zero-slot invariance (`torch.equal`), and 5-dim Fresnel optics FiLM.
2. Upgrades PhysDeformSlab20HeadV3 from 3-scale (s2+s4+s8) to 4-scale (s2+s4+s8+s16) 3D pyramid:
   - Stride-2 fine branch (c2=24): preserves 2-6 px sub-resolution droplets and thin filaments;
   - Stride-4 branch (c4=40): 20-slab AxialSlabTransformer;
   - Stride-8 branch (c8=80): wider RadialDeformAttn2d (radii 8..72 px init, max 128 px) + AxialSlabTransformer;
   - NEW Stride-16 Giant-Scale 3D Branch (c16=96, 64x64 grid): injects encoder f16 (176ch) into the
     3D volume, runs RadialDeformAttn2d (radii 24, 48, 88, 144 px init, learnable up to 224 px radius /
     448 px diameter!) + AxialSlabTransformer across all 20 depth slabs, then fuses top-down s16 -> s8 -> s4 -> s2.
"""
from __future__ import annotations

from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

ABL_DIR = Path(__file__).resolve().parent
DEPTH_DIR = ABL_DIR.parents[1] / "depth reconstruction"
for p in (str(ABL_DIR), str(DEPTH_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from multimag_phys_deform_model import (  # noqa: E402
    AxialSlabTransformer,
    RadialDeformAttn2d,
    _DilatedContext2dGN,
    _block2d_gn,
    _ckpt,
    _conv2d_gn_silu,
    _conv3d_gn_silu,
    optics_phys_vector,
    to_fast_device,
)
from overlap3d_v2.features import NUM_SLABS_V2  # noqa: E402


class PhysDeformSlab20HeadV3(nn.Module):
    """4-Scale Physics-Guided 20-Slab 3D Head (`s2 + s4 + s8 + s16`) for 2..175 px Multi-Scale Detection."""

    def __init__(self, c2: int = 24, c4: int = 40, c8: int = 80, c16: int = 96, num_slabs: int = NUM_SLABS_V2):
        super().__init__()
        self.num_slabs = num_slabs
        self.c2 = c2
        self.c4 = c4
        self.c8 = c8
        self.c16 = c16

        self.spatial_proj_s2 = _conv2d_gn_silu(48, c2, 1)
        self.raw_slab_proj = _conv3d_gn_silu(4, c2, kernel=(1, 1, 1))
        self.slab_pe_s2 = nn.Sequential(nn.Linear(3, 32), nn.SiLU(inplace=True), nn.Linear(32, c2))
        self.slab_pe_s8 = nn.Sequential(nn.Linear(3, 32), nn.SiLU(inplace=True), nn.Linear(32, c8))
        self.slab_pe_s16 = nn.Sequential(nn.Linear(3, 32), nn.SiLU(inplace=True), nn.Linear(32, c16))

        z_centers = torch.arange(2.5, 100.0, 5.0, dtype=torch.float32) / 100.0
        self.register_buffer("z_norm", z_centers, persistent=False)

        # Dual 3D gated residual slots (`static` & `pod`)
        self.res_slab_proj = _conv3d_gn_silu(7, c2, kernel=(1, 1, 1))
        self.res_slab_delta = _conv3d_gn_silu(c2, c2, kernel=(3, 3, 3))
        self.res_slab_gate = nn.Conv3d(2 * c2, 1, kernel_size=(3, 3, 3), padding=1)
        nn.init.constant_(self.res_slab_gate.bias, -1.0)

        self.pod_res_slab_proj = _conv3d_gn_silu(7, c2, kernel=(1, 1, 1))
        self.pod_res_slab_delta = _conv3d_gn_silu(c2, c2, kernel=(3, 3, 3))
        self.pod_res_slab_gate = nn.Conv3d(2 * c2, 1, kernel_size=(3, 3, 3), padding=1)
        nn.init.constant_(self.pod_res_slab_gate.bias, -1.0)

        # Fine Stride-2 branch (preserves 2-6 px droplets & thin ligaments)
        self.fine_s2_block = nn.Sequential(
            _conv3d_gn_silu(c2, c2, kernel=(3, 3, 3), groups=c2),
            _conv3d_gn_silu(c2, c2, kernel=(1, 1, 1)),
            _conv3d_gn_silu(c2, c2, kernel=(3, 3, 3), groups=c2),
            _conv3d_gn_silu(c2, c2, kernel=(1, 1, 1)),
        )

        # Coarse pyramid down & 2D projections
        self.down_s2_to_s4 = _conv3d_gn_silu(c2, c4, kernel=(1, 3, 3), stride=(1, 2, 2))
        self.u4_proj = _conv2d_gn_silu(80, c4, 1)
        self.down_s4_to_s8 = _conv3d_gn_silu(c4, c8, kernel=(1, 3, 3), stride=(1, 2, 2))
        self.u8_proj = _conv2d_gn_silu(128, c8, 1)
        self.down_s8_to_s16 = _conv3d_gn_silu(c8, c16, kernel=(1, 3, 3), stride=(1, 2, 2))
        self.f16_proj = _conv2d_gn_silu(176, c16, 1)

        # Stride-16 Giant-Particle Deformable Attention (radii 24, 48, 88, 144 px init, max 224 px) + Axial
        self.deform_s16 = RadialDeformAttn2d(
            dim=c16, num_heads=4, num_points=8, radii=(1.5, 3.0, 5.5, 9.0), max_offset=14.0
        )
        self.axial_s16 = AxialSlabTransformer(dim=c16, num_heads=4)
        self.up16to8_proj = _conv3d_gn_silu(c16, c8, kernel=(1, 1, 1))

        # Stride-8 Mid/Large Deformable Attention (radii 8, 20, 40, 72 px init, max 128 px) + Axial
        self.deform_s8 = RadialDeformAttn2d(
            dim=c8, num_heads=4, num_points=8, radii=(1.0, 2.5, 5.0, 9.0), max_offset=16.0
        )
        self.axial_s8 = AxialSlabTransformer(dim=c8, num_heads=4)
        self.up8to4_proj = _conv3d_gn_silu(c8, c4, kernel=(1, 1, 1))

        self.axial_s4 = AxialSlabTransformer(dim=c4, num_heads=4)
        self.up4to2_proj = _conv3d_gn_silu(c4, c2, kernel=(1, 1, 1))

        self.out_refine = nn.Sequential(
            _conv3d_gn_silu(c2, c2, kernel=(3, 3, 3), groups=c2),
            _conv3d_gn_silu(c2, c2, kernel=(1, 1, 1)),
        )
        self.out_head = nn.Conv3d(c2, 8, kernel_size=(1, 1, 1))
        nn.init.normal_(self.out_head.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.out_head.bias[0], -3.2)
        nn.init.constant_(self.out_head.bias[4], -4.2)

    def _pe_tensor(self, pe_mlp: nn.Module, optics: torch.Tensor) -> torch.Tensor:
        B = optics.shape[0]
        z_col = self.z_norm.view(1, self.num_slabs, 1).expand(B, -1, 1)
        s_col = optics[:, 1:2].view(B, 1, 1).expand(-1, self.num_slabs, 1)
        f_col = optics[:, 3:4].view(B, 1, 1).expand(-1, self.num_slabs, 1)
        pe = pe_mlp(torch.cat((z_col, s_col, f_col), dim=-1))
        return pe.permute(0, 2, 1).unsqueeze(-1).unsqueeze(-1)

    def _base_vol_core(self, u2: torch.Tensor, raw_vol_s2: torch.Tensor, optics: torch.Tensor) -> torch.Tensor:
        sp = self.spatial_proj_s2(u2).unsqueeze(2)
        rv = self.raw_slab_proj(raw_vol_s2)
        return sp + rv + self._pe_tensor(self.slab_pe_s2, optics)

    def _res_core(self, vol: torch.Tensor, slot: str, pv: torch.Tensor, p2: torch.Tensor, er: torch.Tensor) -> torch.Tensor:
        if slot == "static":
            proj, delta, gate = self.res_slab_proj, self.res_slab_delta, self.res_slab_gate
        else:
            proj, delta, gate = self.pod_res_slab_proj, self.pod_res_slab_delta, self.pod_res_slab_gate
        gain_p = p2[:, 1:2].unsqueeze(2).expand(-1, -1, self.num_slabs, -1, -1)
        gain_h = p2[:, 2:3].unsqueeze(2).expand(-1, -1, self.num_slabs, -1, -1)
        r_in = torch.cat((pv, gain_p, gain_h), dim=1)
        rel5d = er.unsqueeze(2)
        r_feat = proj(r_in) * rel5d
        r_delta = delta(r_feat)
        g = torch.sigmoid(gate(torch.cat((vol, r_feat), dim=1))) * rel5d
        return torch.where(rel5d > 0, vol + g * r_delta, vol)

    def _res_static(self, vol: torch.Tensor, pv: torch.Tensor, p2: torch.Tensor, er: torch.Tensor) -> torch.Tensor:
        return self._res_core(vol, "static", pv, p2, er)

    def _res_pod(self, vol: torch.Tensor, pv: torch.Tensor, p2: torch.Tensor, er: torch.Tensor) -> torch.Tensor:
        return self._res_core(vol, "pod", pv, p2, er)

    def _fine_s2_stage(self, vol_s2: torch.Tensor) -> torch.Tensor:
        return vol_s2 + self.fine_s2_block(vol_s2)

    def _upsample_proj(self, v_coarse: torch.Tensor, proj_fn: nn.Module, target_hw: tuple[int, int]) -> torch.Tensor:
        p = proj_fn(v_coarse)
        B, C, K, Hc, Wc = p.shape
        p2d = p.permute(0, 2, 1, 3, 4).reshape(B * K, C, Hc, Wc)
        up = F.interpolate(p2d, size=target_hw, mode="bilinear", align_corners=False)
        return up.view(B, K, C, target_hw[0], target_hw[1]).permute(0, 2, 1, 3, 4).contiguous()

    def _coarse_s8_down_stage(self, vol_s2: torch.Tensor, u4: torch.Tensor, u8: torch.Tensor, optics: torch.Tensor):
        vol_s4 = self.down_s2_to_s4(vol_s2) + self.u4_proj(u4).unsqueeze(2)
        vol_s8 = self.down_s4_to_s8(vol_s4) + self.u8_proj(u8).unsqueeze(2) + self._pe_tensor(self.slab_pe_s8, optics)
        return vol_s4, vol_s8

    def _coarse_s16_stage(self, vol_s8: torch.Tensor, f16: torch.Tensor, optics: torch.Tensor) -> torch.Tensor:
        vol_s16 = self.down_s8_to_s16(vol_s8) + self.f16_proj(f16).unsqueeze(2) + self._pe_tensor(self.slab_pe_s16, optics)
        B, C16, K, H16, W16 = vol_s16.shape
        v16_2d = self.deform_s16(vol_s16.permute(0, 2, 1, 3, 4).reshape(B * K, C16, H16, W16))
        vol_s16 = v16_2d.view(B, K, C16, H16, W16).permute(0, 2, 1, 3, 4).contiguous()
        return self.axial_s16(vol_s16)

    def _fuse_s8_stage(self, vol_s8: torch.Tensor, vol_s16: torch.Tensor) -> torch.Tensor:
        vol_s8 = vol_s8 + self._upsample_proj(vol_s16, self.up16to8_proj, vol_s8.shape[-2:])
        B, C8, K, H8, W8 = vol_s8.shape
        v8_2d = self.deform_s8(vol_s8.permute(0, 2, 1, 3, 4).reshape(B * K, C8, H8, W8))
        vol_s8 = v8_2d.view(B, K, C8, H8, W8).permute(0, 2, 1, 3, 4).contiguous()
        return self.axial_s8(vol_s8)

    def _fuse_s4_stage(self, vol_s4: torch.Tensor, vol_s8: torch.Tensor) -> torch.Tensor:
        vol_s4 = vol_s4 + self._upsample_proj(vol_s8, self.up8to4_proj, vol_s4.shape[-2:])
        return self.axial_s4(vol_s4)

    def _out_stage(self, vol_s2_fine: torch.Tensor, vol_s4: torch.Tensor) -> torch.Tensor:
        fused_s2 = vol_s2_fine + self._upsample_proj(vol_s4, self.up4to2_proj, vol_s2_fine.shape[-2:])
        fused_s2 = fused_s2 + self.out_refine(fused_s2)
        return self.out_head(fused_s2)

    def forward(
        self,
        u2: torch.Tensor,
        u4: torch.Tensor,
        u8: torch.Tensor,
        f16: torch.Tensor,
        raw_vol_s2: torch.Tensor,
        optics: torch.Tensor,
        res_slots: list | None = None,
    ) -> torch.Tensor:
        res_slots = list(res_slots) if res_slots else []
        use_ckpt = self.training and torch.is_grad_enabled()

        vol_s2 = _ckpt(self._base_vol_core, u2, raw_vol_s2, optics) if use_ckpt else self._base_vol_core(u2, raw_vol_s2, optics)
        for slot, pv, p2, er in res_slots:
            fn = self._res_static if slot == "static" else self._res_pod
            vol_s2 = _ckpt(fn, vol_s2, pv, p2, er) if use_ckpt else fn(vol_s2, pv, p2, er)

        vol_s2_fine = _ckpt(self._fine_s2_stage, vol_s2) if use_ckpt else self._fine_s2_stage(vol_s2)
        vol_s4, vol_s8 = (
            _ckpt(self._coarse_s8_down_stage, vol_s2, u4, u8, optics)
            if use_ckpt else self._coarse_s8_down_stage(vol_s2, u4, u8, optics)
        )
        vol_s16 = (
            _ckpt(self._coarse_s16_stage, vol_s8, f16, optics)
            if use_ckpt else self._coarse_s16_stage(vol_s8, f16, optics)
        )
        vol_s8 = _ckpt(self._fuse_s8_stage, vol_s8, vol_s16) if use_ckpt else self._fuse_s8_stage(vol_s8, vol_s16)
        vol_s4 = _ckpt(self._fuse_s4_stage, vol_s4, vol_s8) if use_ckpt else self._fuse_s4_stage(vol_s4, vol_s8)
        return _ckpt(self._out_stage, vol_s2_fine, vol_s4) if use_ckpt else self._out_stage(vol_s2_fine, vol_s4)


class MultiMagPhysDeformV3Net(nn.Module):
    """Next-gen 4-Scale Physics-Guided Multi-Mag Dual-Slot Backbone (`s2 + s4 + s8 + s16`)."""

    def __init__(self, seed: int = 20261218):
        super().__init__()
        self.seed = int(seed)
        self.version = "multimag_phys_deform_v3"
        self.arm = "multimag_static_pod"
        torch.manual_seed(self.seed)

        self.unshuffle2 = nn.PixelUnshuffle(2)
        self.stem_s2 = nn.Sequential(_conv2d_gn_silu(100, 48, 1), _block2d_gn(48))
        self.down_s4 = _conv2d_gn_silu(48, 80, stride=2)
        self.enc_s4 = nn.Sequential(_block2d_gn(80), _DilatedContext2dGN(80))
        self.down_s8 = _conv2d_gn_silu(80, 128, stride=2)
        self.enc_s8 = nn.Sequential(_block2d_gn(128), _DilatedContext2dGN(128))
        self.down_s16 = _conv2d_gn_silu(128, 176, stride=2)
        self.enc_s16 = nn.Sequential(_block2d_gn(176), _DilatedContext2dGN(176))

        self.dec_s8 = nn.Sequential(_conv2d_gn_silu(128 + 176, 128, 1), _block2d_gn(128))
        self.dec_s4 = nn.Sequential(_conv2d_gn_silu(80 + 128, 80, 1), _block2d_gn(80))
        self.dec_s2 = nn.Sequential(_conv2d_gn_silu(48 + 80, 48, 1), _block2d_gn(48))

        film_ch = 48 + 80 + 128 + 176
        self.optics_mlp = nn.Sequential(
            nn.Linear(5, 48),
            nn.SiLU(inplace=True),
            nn.Linear(48, 2 * film_ch),
        )
        nn.init.zeros_(self.optics_mlp[-1].weight)
        nn.init.zeros_(self.optics_mlp[-1].bias)

        def _make_side():
            side_s2 = nn.Sequential(_conv2d_gn_silu(121, 32, 1), _block2d_gn(32))
            side_s4 = nn.Sequential(_conv2d_gn_silu(32, 48, stride=2), _block2d_gn(48))
            side_s8 = nn.Sequential(_conv2d_gn_silu(48, 64, stride=2), _block2d_gn(64))
            delta_s8 = _conv2d_gn_silu(64, 128, 1)
            gate_s8 = nn.Conv2d(128 + 64, 1, 3, padding=1)
            nn.init.constant_(gate_s8.bias, -1.0)
            delta_s4 = _conv2d_gn_silu(48, 80, 1)
            gate_s4 = nn.Conv2d(80 + 48, 1, 3, padding=1)
            nn.init.constant_(gate_s4.bias, -1.0)
            delta_s2 = _conv2d_gn_silu(32, 48, 1)
            gate_s2 = nn.Conv2d(48 + 32, 1, 3, padding=1)
            nn.init.constant_(gate_s2.bias, -1.0)
            return (side_s2, side_s4, side_s8, delta_s8, gate_s8, delta_s4, gate_s4, delta_s2, gate_s2)

        side_rng_state = torch.get_rng_state()
        (
            self.side_s2, self.side_s4, self.side_s8,
            self.delta_s8, self.gate_s8,
            self.delta_s4, self.gate_s4,
            self.delta_s2, self.gate_s2,
        ) = _make_side()

        torch.set_rng_state(side_rng_state)
        (
            self.pod_side_s2, self.pod_side_s4, self.pod_side_s8,
            self.pod_delta_s8, self.pod_gate_s8,
            self.pod_delta_s4, self.pod_gate_s4,
            self.pod_delta_s2, self.pod_gate_s2,
        ) = _make_side()

        self.slab20_head = PhysDeformSlab20HeadV3(c2=24, c4=40, c8=80, c16=96, num_slabs=NUM_SLABS_V2)

    def param_groups(self, lr_base: float, weight_decay: float = 4e-4, offset_lr_mult: float = 0.2) -> list[dict]:
        base_params, offset_params = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if "offset_proj" in name:
                offset_params.append(p)
            else:
                base_params.append(p)
        return [
            {"params": base_params, "lr": lr_base, "weight_decay": weight_decay, "lr_mult": 1.0},
            {"params": offset_params, "lr": lr_base * offset_lr_mult, "weight_decay": 0.0, "lr_mult": offset_lr_mult},
        ]

    def _side_layers(self, slot: str):
        if slot == "static":
            return (self.side_s2, self.side_s4, self.side_s8, self.delta_s8, self.gate_s8, self.delta_s4, self.gate_s4, self.delta_s2, self.gate_s2)
        return (self.pod_side_s2, self.pod_side_s4, self.pod_side_s8, self.pod_delta_s8, self.pod_gate_s8, self.pod_delta_s4, self.pod_gate_s4, self.pod_delta_s2, self.pod_gate_s2)

    @staticmethod
    def _eff_rel(res_4ch: torch.Tensor | None, prop_2d_s2: torch.Tensor | None, prop_vol_s2: torch.Tensor | None):
        if res_4ch is None or prop_2d_s2 is None or prop_vol_s2 is None:
            return None
        frame_avail = (res_4ch[:, 2].amax(dim=(-2, -1)) > 0).view(-1, 1, 1, 1).to(prop_2d_s2.dtype)
        eff_s2 = (prop_2d_s2[:, 4:5] * frame_avail).to(prop_2d_s2.dtype)
        if not bool((eff_s2 > 0).any()):
            return None
        return eff_s2

    def _run_side(self, slot: str, res_4ch: torch.Tensor, prop_vol_s2: torch.Tensor, prop_2d_s2: torch.Tensor, eff_s2: torch.Tensor):
        side_s2, side_s4, side_s8, *_ = self._side_layers(slot)
        B, C_pv, K, H2, W2 = prop_vol_s2.shape
        x_in = torch.cat((self.unshuffle2(res_4ch), prop_vol_s2.reshape(B, C_pv * K, H2, W2), prop_2d_s2), dim=1)
        r2 = side_s2(x_in) * eff_s2
        eff_s4 = F.avg_pool2d(eff_s2, 2)
        r4 = side_s4(r2) * eff_s4
        eff_s8 = F.avg_pool2d(eff_s4, 2)
        r8 = side_s8(r4) * eff_s8
        return r2, r4, r8, eff_s2, eff_s4, eff_s8

    def _run_side_static(self, res_4ch: torch.Tensor, prop_vol_s2: torch.Tensor, prop_2d_s2: torch.Tensor, eff_s2: torch.Tensor):
        return self._run_side("static", res_4ch, prop_vol_s2, prop_2d_s2, eff_s2)

    def _run_side_pod(self, res_4ch: torch.Tensor, prop_vol_s2: torch.Tensor, prop_2d_s2: torch.Tensor, eff_s2: torch.Tensor):
        return self._run_side("pod", res_4ch, prop_vol_s2, prop_2d_s2, eff_s2)

    def _encode_trunk(self, raw_base: torch.Tensor, raw_vol_s2: torch.Tensor, g2, b2, g4, b4, g8, b8, g16, b16):
        B, C_rv, K, H2, W2 = raw_vol_s2.shape
        x_s2 = torch.cat((self.unshuffle2(raw_base), raw_vol_s2.reshape(B, C_rv * K, H2, W2)), dim=1)
        f2 = self.stem_s2(x_s2) * (1.0 + g2[:, :, None, None]) + b2[:, :, None, None]
        f4 = self.enc_s4(self.down_s4(f2)) * (1.0 + g4[:, :, None, None]) + b4[:, :, None, None]
        f8 = self.enc_s8(self.down_s8(f4)) * (1.0 + g8[:, :, None, None]) + b8[:, :, None, None]
        f16 = self.enc_s16(self.down_s16(f8)) * (1.0 + g16[:, :, None, None]) + b16[:, :, None, None]
        return f2, f4, f8, f16

    @staticmethod
    def _apply_gate(feat: torch.Tensor, r_feat: torch.Tensor, eff: torch.Tensor, delta_fn, gate_fn) -> torch.Tensor:
        g = torch.sigmoid(gate_fn(torch.cat((feat, r_feat), dim=1))) * eff
        return torch.where(eff > 0, feat + g * delta_fn(r_feat), feat)

    def _decode_2d(self, f2: torch.Tensor, f4: torch.Tensor, f8: torch.Tensor, f16: torch.Tensor):
        u8 = self.dec_s8(torch.cat((f8, F.interpolate(f16, size=f8.shape[-2:], mode="bilinear", align_corners=False)), dim=1))
        u4 = self.dec_s4(torch.cat((f4, F.interpolate(u8, size=f4.shape[-2:], mode="bilinear", align_corners=False)), dim=1))
        u2 = self.dec_s2(torch.cat((f2, F.interpolate(u4, size=f2.shape[-2:], mode="bilinear", align_corners=False)), dim=1))
        return u2, u4, u8

    def forward(
        self,
        raw_base: torch.Tensor,
        raw_vol_s2: torch.Tensor,
        *,
        static_res_4ch: torch.Tensor | None = None,
        static_prop_vol_s2: torch.Tensor | None = None,
        static_prop_2d_s2: torch.Tensor | None = None,
        pod_res_4ch: torch.Tensor | None = None,
        pod_prop_vol_s2: torch.Tensor | None = None,
        pod_prop_2d_s2: torch.Tensor | None = None,
        optics: torch.Tensor | None = None,
        return_aux: bool = False,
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
            aux = {"3d_20": self.slab20_head(u2_r, u4_r, u8_r, f16, raw_vol_s2, optics, res_slots=None)}
        else:
            aux = None

        active_slots = []
        for slot_name, r4c, pv, p2d in (
            ("static", static_res_4ch, static_prop_vol_s2, static_prop_2d_s2),
            ("pod", pod_res_4ch, pod_prop_vol_s2, pod_prop_2d_s2),
        ):
            eff_s2 = self._eff_rel(r4c, p2d, pv)
            if eff_s2 is not None:
                side_fn = self._run_side_static if slot_name == "static" else self._run_side_pod
                r2, r4, r8, es2, es4, es8 = _ckpt(side_fn, r4c, pv, p2d, eff_s2) if use_ckpt else side_fn(r4c, pv, p2d, eff_s2)
                active_slots.append((slot_name, r2, r4, r8, es2, es4, es8, pv, p2d))

        if not active_slots:
            u2_r, u4_r, u8_r = _ckpt(self._decode_2d, f2, f4, f8, f16) if use_ckpt else self._decode_2d(f2, f4, f8, f16)
            out = {"3d_20": self.slab20_head(u2_r, u4_r, u8_r, f16, raw_vol_s2, optics, res_slots=None)}
            return (out, None) if return_aux else out

        f8_m, f4_m, f2_m = f8, f4, f2
        for slot_name, r2, r4, r8, es2, es4, es8, _, _ in active_slots:
            _, _, _, d8, g8_fn, d4, g4_fn, d2, g2_fn = self._side_layers(slot_name)
            f8_m = self._apply_gate(f8_m, r8, es8, d8, g8_fn)
            f4_m = self._apply_gate(f4_m, r4, es4, d4, g4_fn)
            f2_m = self._apply_gate(f2_m, r2, es2, d2, g2_fn)

        u2, u4, u8 = _ckpt(self._decode_2d, f2_m, f4_m, f8_m, f16) if use_ckpt else self._decode_2d(f2_m, f4_m, f8_m, f16)
        res_slots = [(sn, pv, p2d, es2) for sn, _, _, _, es2, _, _, pv, p2d in active_slots]
        out = {"3d_20": self.slab20_head(u2, u4, u8, f16, raw_vol_s2, optics, res_slots=res_slots)}
        return (out, aux) if return_aux else out
