"""Standalone MultiMagPhysDeformNet inference model and high-mag halo-dedup decoder."""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from overlap3d_v2.features import NUM_SLABS_V2
from overlap3d_v2.model import decode_overlap3d_v2


def to_fast_device(model: nn.Module, device: torch.device) -> nn.Module:
    """Preserve standard contiguous NCHW/NCDHW layout for GroupNorm + Conv3d."""
    return model.to(device=device)


def optics_phys_vector(
    pitch_um: float,
    mag: float,
    wavelength_nm: float = 532.0,
    device=None,
) -> torch.Tensor:
    """5-dim dimensionless Fresnel optics conditioning vector centered around (10 um, 2x, 532 nm)."""
    wl_mm = float(wavelength_nm) * 1e-6
    dx_mm = max(float(pitch_um), 0.5) * 1e-3
    fresnel_step = (wl_mm * 5.0) / (dx_mm * dx_mm)
    return torch.tensor(
        [
            math.log2(max(float(mag), 0.25) / 2.0),
            math.log2(max(float(pitch_um), 0.5) / 10.0),
            (float(wavelength_nm) - 532.0) / 100.0,
            math.log2(max(fresnel_step, 1e-3) / 26.6),
            5.0 / max(float(pitch_um), 1.0) - 1.0,
        ],
        dtype=torch.float32,
        device=device,
    )


def _gn(ch: int) -> nn.GroupNorm:
    groups = 8 if ch % 8 == 0 else (4 if ch % 4 == 0 else (2 if ch % 2 == 0 else 1))
    return nn.GroupNorm(groups, ch)


def _conv2d_gn_silu(cin: int, cout: int, kernel: int = 3, stride: int = 1, groups: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel, stride, kernel // 2, groups=groups, bias=False),
        _gn(cout),
        nn.SiLU(inplace=True),
    )


def _block2d_gn(width: int) -> nn.Sequential:
    return nn.Sequential(
        _conv2d_gn_silu(width, width, 3, groups=width),
        _conv2d_gn_silu(width, width, 1),
        _conv2d_gn_silu(width, width, 3, groups=width),
        _conv2d_gn_silu(width, width, 1),
    )


def _conv3d_gn_silu(cin: int, cout: int, kernel=(3, 3, 3), stride=(1, 1, 1), groups: int = 1) -> nn.Sequential:
    pad = tuple(k // 2 for k in kernel)
    return nn.Sequential(
        nn.Conv3d(cin, cout, kernel, stride=stride, padding=pad, groups=groups, bias=False),
        _gn(cout),
        nn.SiLU(inplace=True),
    )


class _DilatedContext2dGN(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.d1 = nn.Conv2d(ch, ch, 3, padding=1, dilation=1, groups=ch, bias=False)
        self.d2 = nn.Conv2d(ch, ch, 3, padding=2, dilation=2, groups=ch, bias=False)
        self.d4 = nn.Conv2d(ch, ch, 3, padding=4, dilation=4, groups=ch, bias=False)
        self.proj = nn.Sequential(
            nn.Conv2d(ch * 3, ch, 1, bias=False),
            _gn(ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.proj(torch.cat((self.d1(x), self.d2(x), self.d4(x)), dim=1))


class RadialDeformAttn2d(nn.Module):
    def __init__(
        self,
        dim: int = 80,
        num_heads: int = 4,
        num_points: int = 8,
        radii: tuple[float, ...] = (1.0, 2.0, 4.0, 7.0),
        max_offset: float = 12.0,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.num_points = num_points
        self.max_offset = float(max_offset)

        self.norm1 = _gn(dim)
        self.value_proj = nn.Conv2d(dim, dim, 1, bias=True)
        self.offset_proj = nn.Conv2d(dim, num_heads * num_points * 2, 3, padding=1, bias=True)
        self.attn_proj = nn.Conv2d(dim, num_heads * num_points, 3, padding=1, bias=True)
        self.out_proj = nn.Conv2d(dim, dim, 1, bias=True)

        self.norm2 = _gn(dim)
        self.ffn = nn.Sequential(
            nn.Conv2d(dim, dim * 2, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(dim * 2, dim, 1, bias=True),
        )

        nn.init.zeros_(self.offset_proj.weight)
        bias_init = torch.zeros(num_heads, num_points, 2, dtype=torch.float32)
        for h, r in enumerate(radii):
            for p in range(num_points):
                theta = (2.0 * math.pi * p) / float(num_points)
                bias_init[h, p, 0] = float(r) * math.cos(theta)
                bias_init[h, p, 1] = float(r) * math.sin(theta)
        with torch.no_grad():
            self.offset_proj.bias.copy_(bias_init.reshape(-1))
        nn.init.zeros_(self.attn_proj.weight)
        nn.init.zeros_(self.attn_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        H_h, P, D_h = self.num_heads, self.num_points, self.head_dim
        xn = self.norm1(x)
        v = self.value_proj(xn).reshape(N * H_h, D_h, H, W).float()
        offsets = self.offset_proj(xn).clamp(-self.max_offset, self.max_offset)
        offsets = offsets.view(N, H_h, P, 2, H, W).permute(0, 1, 2, 4, 5, 3).float()
        attn = F.softmax(self.attn_proj(xn).view(N, H_h, P, H, W).float(), dim=2)

        gy = torch.arange(H, device=x.device, dtype=torch.float32) + 0.5
        gx = torch.arange(W, device=x.device, dtype=torch.float32) + 0.5
        yy, xx = torch.meshgrid(gy, gx, indexing="ij")
        base_xy = torch.stack((xx, yy), dim=-1).view(1, 1, 1, H, W, 2)
        sample_xy = base_xy + offsets
        norm_x = (2.0 * sample_xy[..., 0] / float(W)) - 1.0
        norm_y = (2.0 * sample_xy[..., 1] / float(H)) - 1.0
        grid = torch.stack((norm_x, norm_y), dim=-1).reshape(N * H_h, P * H, W, 2)

        sampled = F.grid_sample(v, grid, mode="bilinear", padding_mode="border", align_corners=False)
        sampled = sampled.view(N, H_h, D_h, P, H, W)
        agg = (sampled * attn.unsqueeze(2)).sum(dim=3).reshape(N, C, H, W).to(x.dtype)
        x = x + self.out_proj(agg)
        x = x + self.ffn(self.norm2(x))
        return x


class AxialSlabTransformer(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2, bias=True),
            nn.SiLU(inplace=True),
            nn.Linear(dim * 2, dim, bias=True),
        )

    def forward(self, vol: torch.Tensor) -> torch.Tensor:
        B, C, K, H, W = vol.shape
        tok = vol.permute(0, 3, 4, 2, 1).reshape(B * H * W, K, C)
        h = self.norm1(tok)
        qkv = self.qkv(h).view(B * H * W, K, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attn_out = F.scaled_dot_product_attention(q, k, v)
        attn_out = attn_out.permute(0, 2, 1, 3).reshape(B * H * W, K, C)
        tok = tok + self.proj(attn_out)
        tok = tok + self.ffn(self.norm2(tok))
        return tok.view(B, H, W, K, C).permute(0, 4, 3, 1, 2).contiguous()


class PhysDeformSlab20Head(nn.Module):
    """4-Scale Physics-Guided 20-Slab 3D Head (`s2 + s4 + s8 + s16`) for 2..175 px Multi-Scale Detection."""

    def __init__(self, c2: int = 24, c4: int = 40, c8: int = 80, c16: int = 96, num_slabs: int = NUM_SLABS_V2):
        super().__init__()
        self.num_slabs = num_slabs
        self.c2, self.c4, self.c8, self.c16 = c2, c4, c8, c16

        self.spatial_proj_s2 = _conv2d_gn_silu(48, c2, 1)
        self.raw_slab_proj = _conv3d_gn_silu(4, c2, kernel=(1, 1, 1))
        self.slab_pe_s2 = nn.Sequential(nn.Linear(3, 32), nn.SiLU(inplace=True), nn.Linear(32, c2))
        self.slab_pe_s8 = nn.Sequential(nn.Linear(3, 32), nn.SiLU(inplace=True), nn.Linear(32, c8))
        self.slab_pe_s16 = nn.Sequential(nn.Linear(3, 32), nn.SiLU(inplace=True), nn.Linear(32, c16))
        z_centers = torch.arange(2.5, 100.0, 5.0, dtype=torch.float32) / 100.0
        self.register_buffer("z_norm", z_centers, persistent=False)

        self.res_slab_proj = _conv3d_gn_silu(7, c2, kernel=(1, 1, 1))
        self.res_slab_delta = _conv3d_gn_silu(c2, c2, kernel=(3, 3, 3))
        self.res_slab_gate = nn.Conv3d(2 * c2, 1, kernel_size=(3, 3, 3), padding=1)
        nn.init.constant_(self.res_slab_gate.bias, -1.0)

        self.pod_res_slab_proj = _conv3d_gn_silu(7, c2, kernel=(1, 1, 1))
        self.pod_res_slab_delta = _conv3d_gn_silu(c2, c2, kernel=(3, 3, 3))
        self.pod_res_slab_gate = nn.Conv3d(2 * c2, 1, kernel_size=(3, 3, 3), padding=1)
        nn.init.constant_(self.pod_res_slab_gate.bias, -1.0)

        self.fine_s2_block = nn.Sequential(
            _conv3d_gn_silu(c2, c2, kernel=(3, 3, 3), groups=c2),
            _conv3d_gn_silu(c2, c2, kernel=(1, 1, 1)),
            _conv3d_gn_silu(c2, c2, kernel=(3, 3, 3), groups=c2),
            _conv3d_gn_silu(c2, c2, kernel=(1, 1, 1)),
        )

        self.down_s2_to_s4 = _conv3d_gn_silu(c2, c4, kernel=(1, 3, 3), stride=(1, 2, 2))
        self.u4_proj = _conv2d_gn_silu(80, c4, 1)
        self.down_s4_to_s8 = _conv3d_gn_silu(c4, c8, kernel=(1, 3, 3), stride=(1, 2, 2))
        self.u8_proj = _conv2d_gn_silu(128, c8, 1)
        self.down_s8_to_s16 = _conv3d_gn_silu(c8, c16, kernel=(1, 3, 3), stride=(1, 2, 2))
        self.f16_proj = _conv2d_gn_silu(176, c16, 1)

        self.deform_s16 = RadialDeformAttn2d(dim=c16, num_heads=4, num_points=8, radii=(1.5, 3.0, 5.5, 9.0), max_offset=14.0)
        self.axial_s16 = AxialSlabTransformer(dim=c16, num_heads=4)
        self.up16to8_proj = _conv3d_gn_silu(c16, c8, kernel=(1, 1, 1))

        self.deform_s8 = RadialDeformAttn2d(dim=c8, num_heads=4, num_points=8, radii=(1.0, 2.5, 5.0, 9.0), max_offset=16.0)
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
        return self.spatial_proj_s2(u2).unsqueeze(2) + self.raw_slab_proj(raw_vol_s2) + self._pe_tensor(self.slab_pe_s2, optics)

    def _res_core(self, vol: torch.Tensor, slot: str, prop_vol_s2: torch.Tensor, prop_2d_s2: torch.Tensor, eff_rel_s2: torch.Tensor) -> torch.Tensor:
        if slot == "static":
            proj, delta, gate = self.res_slab_proj, self.res_slab_delta, self.res_slab_gate
        else:
            proj, delta, gate = self.pod_res_slab_proj, self.pod_res_slab_delta, self.pod_res_slab_gate
        gain_p = prop_2d_s2[:, 1:2].unsqueeze(2).expand(-1, -1, self.num_slabs, -1, -1)
        gain_h = prop_2d_s2[:, 2:3].unsqueeze(2).expand(-1, -1, self.num_slabs, -1, -1)
        r_in = torch.cat((prop_vol_s2, gain_p, gain_h), dim=1)
        rel5d = eff_rel_s2.unsqueeze(2)
        r_feat = proj(r_in) * rel5d
        r_delta = delta(r_feat)
        g = torch.sigmoid(gate(torch.cat((vol, r_feat), dim=1))) * rel5d
        return torch.where(rel5d > 0, vol + g * r_delta, vol)

    @staticmethod
    def _apply_deform_axial(v: torch.Tensor, deform_fn: nn.Module, axial_fn: nn.Module) -> torch.Tensor:
        B, C, K, H, W = v.shape
        v_2d = deform_fn(v.permute(0, 2, 1, 3, 4).reshape(B * K, C, H, W))
        return axial_fn(v_2d.view(B, K, C, H, W).permute(0, 2, 1, 3, 4).contiguous())

    def _upsample_proj(self, v_coarse: torch.Tensor, proj_fn: nn.Module, target_hw: tuple[int, int]) -> torch.Tensor:
        p = proj_fn(v_coarse)
        B, C, K, Hc, Wc = p.shape
        up = F.interpolate(p.permute(0, 2, 1, 3, 4).reshape(B * K, C, Hc, Wc), size=target_hw, mode="bilinear", align_corners=False)
        return up.view(B, K, C, target_hw[0], target_hw[1]).permute(0, 2, 1, 3, 4).contiguous()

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
        vol_s2 = self._base_vol_core(u2, raw_vol_s2, optics)
        for slot, pv, p2, er in (res_slots or ()):
            vol_s2 = self._res_core(vol_s2, slot, pv, p2, er)
        vol_s2_fine = vol_s2 + self.fine_s2_block(vol_s2)
        vol_s4 = self.down_s2_to_s4(vol_s2) + self.u4_proj(u4).unsqueeze(2)
        vol_s8 = self.down_s4_to_s8(vol_s4) + self.u8_proj(u8).unsqueeze(2) + self._pe_tensor(self.slab_pe_s8, optics)
        vol_s16 = self.down_s8_to_s16(vol_s8) + self.f16_proj(f16).unsqueeze(2) + self._pe_tensor(self.slab_pe_s16, optics)
        vol_s16 = self._apply_deform_axial(vol_s16, self.deform_s16, self.axial_s16)
        vol_s8 = self._apply_deform_axial(
            vol_s8 + self._upsample_proj(vol_s16, self.up16to8_proj, vol_s8.shape[-2:]),
            self.deform_s8,
            self.axial_s8,
        )
        vol_s4 = self.axial_s4(vol_s4 + self._upsample_proj(vol_s8, self.up8to4_proj, vol_s4.shape[-2:]))
        fused_s2 = vol_s2_fine + self._upsample_proj(vol_s4, self.up4to2_proj, vol_s2_fine.shape[-2:])
        fused_s2 = fused_s2 + self.out_refine(fused_s2)
        return self.out_head(fused_s2)


class MultiMagPhysDeformNet(nn.Module):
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
        self.optics_mlp = nn.Sequential(nn.Linear(5, 48), nn.SiLU(inplace=True), nn.Linear(48, 2 * film_ch))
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

        self.slab20_head = PhysDeformSlab20Head(c2=24, c4=40, c8=80, c16=96, num_slabs=NUM_SLABS_V2)

    def _side_layers(self, slot: str):
        if slot == "static":
            return (self.side_s2, self.side_s4, self.side_s8, self.delta_s8, self.gate_s8, self.delta_s4, self.gate_s4, self.delta_s2, self.gate_s2)
        return (self.pod_side_s2, self.pod_side_s4, self.pod_side_s8, self.pod_delta_s8, self.pod_gate_s8, self.pod_delta_s4, self.pod_gate_s4, self.pod_delta_s2, self.pod_gate_s2)

    @staticmethod
    def _eff_rel(res_4ch, prop_2d_s2, prop_vol_s2):
        if res_4ch is None or prop_2d_s2 is None or prop_vol_s2 is None:
            return None
        frame_avail = (res_4ch[:, 2].amax(dim=(-2, -1)) > 0).view(-1, 1, 1, 1).to(prop_2d_s2.dtype)
        eff_s2 = (prop_2d_s2[:, 4:5] * frame_avail).to(prop_2d_s2.dtype)
        return eff_s2 if bool((eff_s2 > 0).any()) else None

    def _run_side(self, slot: str, res_4ch, prop_vol_s2, prop_2d_s2, eff_s2):
        side_s2, side_s4, side_s8, *_ = self._side_layers(slot)
        B, C_pv, K, H2, W2 = prop_vol_s2.shape
        x_in = torch.cat((self.unshuffle2(res_4ch), prop_vol_s2.reshape(B, C_pv * K, H2, W2), prop_2d_s2), dim=1)
        r2 = side_s2(x_in) * eff_s2
        eff_s4 = F.avg_pool2d(eff_s2, 2)
        r4 = side_s4(r2) * eff_s4
        eff_s8 = F.avg_pool2d(eff_s4, 2)
        r8 = side_s8(r4) * eff_s8
        return r2, r4, r8, eff_s2, eff_s4, eff_s8

    @staticmethod
    def _apply_gate(feat, r_feat, eff, delta_fn, gate_fn):
        g = torch.sigmoid(gate_fn(torch.cat((feat, r_feat), dim=1))) * eff
        return torch.where(eff > 0, feat + g * delta_fn(r_feat), feat)

    def _decode_2d(self, f2, f4, f8, f16):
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
        B, C_rv, K, H2, W2 = raw_vol_s2.shape
        if optics is None:
            optics = optics_phys_vector(5.0, 4.0, 532.0, device=raw_base.device).unsqueeze(0).expand(B, -1)
        elif optics.ndim == 1:
            optics = optics.unsqueeze(0).expand(B, -1)
        optics = optics.to(device=raw_base.device, dtype=raw_base.dtype)

        film = self.optics_mlp(optics)
        gamma, beta = film.chunk(2, dim=-1)
        g2, g4, g8, g16 = gamma.split((48, 80, 128, 176), dim=-1)
        b2, b4, b8, b16 = beta.split((48, 80, 128, 176), dim=-1)

        def _film(x, g, b):
            return x * (1.0 + g[:, :, None, None]) + b[:, :, None, None]

        x_s2 = torch.cat((self.unshuffle2(raw_base), raw_vol_s2.reshape(B, C_rv * K, H2, W2)), dim=1)
        f2 = _film(self.stem_s2(x_s2), g2, b2)
        f4 = _film(self.enc_s4(self.down_s4(f2)), g4, b4)
        f8 = _film(self.enc_s8(self.down_s8(f4)), g8, b8)
        f16 = _film(self.enc_s16(self.down_s16(f8)), g16, b16)

        if return_aux:
            u2_r, u4_r, u8_r = self._decode_2d(f2, f4, f8, f16)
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
                r2, r4, r8, es2, es4, es8 = self._run_side(slot_name, r4c, pv, p2d, eff_s2)
                active_slots.append((slot_name, r2, r4, r8, es2, es4, es8, pv, p2d))

        if not active_slots:
            u2_r, u4_r, u8_r = self._decode_2d(f2, f4, f8, f16)
            out = {"3d_20": self.slab20_head(u2_r, u4_r, u8_r, f16, raw_vol_s2, optics, res_slots=None)}
            return (out, None) if return_aux else out

        f8_m, f4_m, f2_m = f8, f4, f2
        for slot_name, r2, r4, r8, es2, es4, es8, _, _ in active_slots:
            _, _, _, d8, g8_fn, d4, g4_fn, d2, g2_fn = self._side_layers(slot_name)
            f8_m = self._apply_gate(f8_m, r8, es8, d8, g8_fn)
            f4_m = self._apply_gate(f4_m, r4, es4, d4, g4_fn)
            f2_m = self._apply_gate(f2_m, r2, es2, d2, g2_fn)

        u2, u4, u8 = self._decode_2d(f2_m, f4_m, f8_m, f16)
        res_slots = [(sn, pv, p2d, es2) for sn, _, _, _, es2, _, _, pv, p2d in active_slots]
        out = {"3d_20": self.slab20_head(u2, u4, u8, f16, raw_vol_s2, optics, res_slots=res_slots)}
        return (out, aux) if return_aux else out


MultiMagPhysDeformV3Net = MultiMagPhysDeformNet


@torch.no_grad()
def decode_phys_deform_v2(
    heads: dict,
    raw_vol_s2: torch.Tensor | None = None,
    prop_vol_s2: torch.Tensor | None = None,
    *,
    pitch_um: float,
    limit: int = 600,
    halo_dedup: bool = True,
) -> np.ndarray:
    """Decode candidates with overlap3d_v2 decoder plus optional high-mag large-particle halo dedup NMS."""
    cands = decode_overlap3d_v2(heads, raw_vol_s2=raw_vol_s2, prop_vol_s2=prop_vol_s2, limit=limit)
    if not halo_dedup or len(cands) <= 1 or float(pitch_um) > 5.0:
        return cands
    r_xy = min(10.0, 40.0 / max(float(pitch_um), 1.0))
    r_xy2 = r_xy * r_xy
    thr_hi = 0.65
    r_z = 7.5
    keep = np.ones(len(cands), dtype=bool)
    for i in range(len(cands)):
        if not keep[i] or cands[i, 2] < thr_hi:
            if cands[i, 2] < thr_hi:
                break
            continue
        dx = cands[i + 1 :, 0] - cands[i, 0]
        dy = cands[i + 1 :, 1] - cands[i, 1]
        dz = np.abs(cands[i + 1 :, 3] - cands[i, 3])
        dup = (dx * dx + dy * dy <= r_xy2) & (dz <= r_z)
        keep[i + 1 :][dup] = False
    return cands[keep]
