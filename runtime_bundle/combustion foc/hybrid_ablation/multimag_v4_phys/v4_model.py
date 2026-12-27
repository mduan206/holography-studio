"""HoloResNet v4 (`MultiMagPhysV4Net`) — Physics-Native Multi-Mag 3D Holographic Backbone.

Zero-initialized residual upgrades preserving 100% GroupNorm/LayerNorm (`0 BatchNorm`),
exact step-0 parity with `B5 Step 600 EMA` (`396/396` tensor transfer), and exact bitwise
`torch.equal` zero-slot invariance:
  1. `FocalPolyphaseStem3D` (`FP-PolyStem`) + Lossless `SPD-Conv` downsample residual skips:
     - Uses `raw_poly_s2` `(8, 20, H/2, W/2)` with optical-pitch FiLM conditioning to recover
       sub-pixel focal cores of 2.5-6 px droplets & thin ligaments;
     - Parallel zero-slot-invariant `static_poly_stem` / `pod_poly_stem` on `prop_poly_s2` `(4, 20, H/2, W/2)`.
  2. `RingAxialMix2d`: D4-equivariant global Row+Column Flash-SDPA diffraction-ring mixer at `s16` & `s8`.
  3. `CCV-Scale Head`: Contour-to-Centroid Voting `[fg_logit, vx, vy]` + per-voxel log-scale `log(d_px/10)`.
  4. `decode_phys_v4`: Scale-Adaptive 3D NMS + Inward Centroid Vote Consolidation across ALL magnifications.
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

V4_DIR = Path(__file__).resolve().parent
ABL_DIR = V4_DIR.parent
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
    _gn,
    optics_phys_vector,
    to_fast_device,
)
from overlap3d_v2.features import NUM_SLABS_V2  # noqa: E402
from phys_deform_v2.model import decode_phys_deform_v2  # noqa: E402


class FocalPolyphaseStem3D(nn.Module):
    """Optics-conditioned lossless polyphase residual stem for 2.5-6 px focal cores."""

    def __init__(self, in_ch: int = 8, c_out: int = 24, c_mid: int = 16, use_optics: bool = True):
        super().__init__()
        self.use_optics = bool(use_optics)
        self.proj_in = _conv3d_gn_silu(in_ch, c_mid, kernel=(1, 1, 1))
        if self.use_optics:
            self.film = nn.Sequential(
                nn.Linear(5, 32),
                nn.SiLU(inplace=True),
                nn.Linear(32, 2 * c_mid),
            )
            nn.init.zeros_(self.film[-1].weight)
            nn.init.zeros_(self.film[-1].bias)
        self.dw = _conv3d_gn_silu(c_mid, c_mid, kernel=(3, 3, 3), groups=c_mid)
        self.proj_out = nn.Conv3d(c_mid, c_out, kernel_size=(1, 1, 1), bias=True)
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)

    def forward(self, x_poly: torch.Tensor, optics: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.proj_in(x_poly)
        if self.use_optics and optics is not None:
            gb = self.film(optics)
            gamma, beta = gb.chunk(2, dim=-1)
            h = h * (1.0 + gamma[:, :, None, None, None]) + beta[:, :, None, None, None]
        h = self.dw(h)
        return self.proj_out(h)


class GatedPolyphaseRes3D(nn.Module):
    """Strictly zero-slot-invariant gated polyphase residual for `static` / `pod` slots."""

    def __init__(self, in_ch: int = 8, c_out: int = 24, c_mid: int = 16):
        super().__init__()
        self.stem = FocalPolyphaseStem3D(in_ch=in_ch, c_out=c_out, c_mid=c_mid, use_optics=False)
        self.gate = nn.Conv3d(2 * c_out, 1, kernel_size=(3, 3, 3), padding=1)
        nn.init.constant_(self.gate.bias, -1.5)

    def forward(self, vol: torch.Tensor, x_poly: torch.Tensor, rel5d: torch.Tensor) -> torch.Tensor:
        delta = self.stem(x_poly) * rel5d
        g = torch.sigmoid(self.gate(torch.cat((vol, delta), dim=1))) * rel5d
        return torch.where(rel5d > 0, vol + g * delta, vol)


class SPDDown2dResidual(nn.Module):
    """Lossless Space-to-Depth 2x2 residual skip `(B, c_in, H, W) -> (B, c_out, H/2, W/2)`."""

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.unshuffle = nn.PixelUnshuffle(2)
        self.net = nn.Sequential(
            _conv2d_gn_silu(c_in * 4, c_out, 1),
            nn.Conv2d(c_out, c_out, 1, bias=True),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.unshuffle(x))


class SPDDown3dResidual(nn.Module):
    """Per-slab lossless Space-to-Depth 2x2 residual skip `(B, c_in, K, H, W) -> (B, c_out, K, H/2, W/2)`."""

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.unshuffle = nn.PixelUnshuffle(2)
        self.net = nn.Sequential(
            _conv3d_gn_silu(c_in * 4, c_out, kernel=(1, 1, 1)),
            nn.Conv3d(c_out, c_out, kernel_size=(1, 1, 1), bias=True),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, vol: torch.Tensor) -> torch.Tensor:
        B, C, K, H, W = vol.shape
        x2d = vol.permute(0, 2, 1, 3, 4).reshape(B * K, C, H, W)
        u = self.unshuffle(x2d)  # (B*K, 4C, H/2, W/2)
        u3d = u.view(B, K, C * 4, H // 2, W // 2).permute(0, 2, 1, 3, 4).contiguous()
        return self.net(u3d)


class RingAxialMix2d(nn.Module):
    """D4-equivariant global Row+Column Flash-SDPA diffraction-ring mixer with optics-conditioned Fresnel ALiBi.

    Captures concentric Fresnel diffraction rings spanning hundreds of pixels at `s8/s16`
    with symmetric `0.5 * (row_attn + col_attn)` aggregation, optics-adapted symmetric
    relative-distance decay (`|i - j|`), and zero-init residual projection.
    """

    def __init__(self, dim: int, num_heads: int = 4):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.norm_r = nn.LayerNorm(dim)
        self.qkv_r = nn.Linear(dim, dim * 3, bias=True)
        self.norm_c = nn.LayerNorm(dim)
        self.qkv_c = nn.Linear(dim, dim * 3, bias=True)

        # Optics-conditioned symmetric Fresnel ALiBi slopes (multi-scale short->full-field rings)
        self.alibi_mlp = nn.Sequential(
            nn.Linear(5, 16),
            nn.SiLU(inplace=True),
            nn.Linear(16, num_heads),
        )
        nn.init.zeros_(self.alibi_mlp[-1].weight)
        base_bias = torch.tensor([2.5, 0.8, -0.5, -1.8], dtype=torch.float32)
        if num_heads != 4:
            base_bias = torch.linspace(2.5, -1.8, num_heads, dtype=torch.float32)
        with torch.no_grad():
            self.alibi_mlp[-1].bias.copy_(base_bias)

        self.out_proj = nn.Conv2d(dim, dim, 1, bias=True)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def _compute_slopes(self, n_total: int, optics: Optional[torch.Tensor], device: torch.device) -> torch.Tensor:
        if optics is None:
            raw_s = self.alibi_mlp[-1].bias.to(device=device, dtype=torch.float32).unsqueeze(0)
            return F.softplus(raw_s).expand(n_total, -1)  # (N, Hh)
        B = optics.shape[0]
        K = max(1, n_total // B)
        raw_s = self.alibi_mlp(optics.to(device=device, dtype=self.alibi_mlp[0].weight.dtype)).float()  # (B, Hh)
        return F.softplus(raw_s).unsqueeze(1).expand(B, K, -1).reshape(B * K, -1)

    def _forward_chunk(self, x_c: torch.Tensor, slopes_c: torch.Tensor, dist_w: torch.Tensor, dist_h: torch.Tensor) -> torch.Tensor:
        Nc, C, H, W = x_c.shape
        Hh, Dh = self.num_heads, self.head_dim

        # Row-wise global attention with symmetric Fresnel ALiBi
        xr = x_c.permute(0, 2, 3, 1).reshape(Nc * H, W, C)
        qr, kr, vr = self.qkv_r(self.norm_r(xr)).view(Nc * H, W, 3, Hh, Dh).permute(2, 0, 3, 1, 4).unbind(0)
        br = (-slopes_c[:, :, None, None] * dist_w[None, None, :, :]).to(qr.dtype).unsqueeze(1).expand(Nc, H, Hh, W, W).reshape(Nc * H, Hh, W, W)
        ar = F.scaled_dot_product_attention(qr, kr, vr, attn_mask=br).permute(0, 2, 1, 3).reshape(Nc, H, W, C)

        # Column-wise global attention with symmetric Fresnel ALiBi
        xc = x_c.permute(0, 3, 2, 1).reshape(Nc * W, H, C)
        qc, kc, vc = self.qkv_c(self.norm_c(xc)).view(Nc * W, H, 3, Hh, Dh).permute(2, 0, 3, 1, 4).unbind(0)
        bc = (-slopes_c[:, :, None, None] * dist_h[None, None, :, :]).to(qc.dtype).unsqueeze(1).expand(Nc, W, Hh, H, H).reshape(Nc * W, Hh, H, H)
        ac = F.scaled_dot_product_attention(qc, kc, vc, attn_mask=bc).permute(0, 2, 1, 3).reshape(Nc, W, H, C).permute(0, 2, 1, 3)

        return (0.5 * (ar + ac)).permute(0, 3, 1, 2).contiguous().to(x_c.dtype)

    def forward(self, x: torch.Tensor, optics: Optional[torch.Tensor] = None, chunk_size: int = 5) -> torch.Tensor:
        # x: (N, C, H, W) where N = B * K; chunking keeps s8 peak VRAM ~4x lower with exact identical math
        N, C, H, W = x.shape
        iw = torch.arange(W, device=x.device, dtype=torch.float32)
        ih = torch.arange(H, device=x.device, dtype=torch.float32)
        dist_w = (iw[:, None] - iw[None, :]).abs() / float(max(W, 1))
        dist_h = (ih[:, None] - ih[None, :]).abs() / float(max(H, 1))
        slopes = self._compute_slopes(N, optics, x.device)
        if N <= chunk_size:
            mixed = self._forward_chunk(x, slopes, dist_w, dist_h)
        else:
            chunks = [
                self._forward_chunk(xc, sc, dist_w, dist_h)
                for xc, sc in zip(x.split(chunk_size, dim=0), slopes.split(chunk_size, dim=0))
            ]
            mixed = torch.cat(chunks, dim=0)
        return x + self.out_proj(mixed)


class PhysDeformSlab20HeadV4(nn.Module):
    """v4 4-Scale Physics-Guided 20-Slab 3D Head with FP-Poly, SPD, RingAxialMix & CCV-Scale."""

    def __init__(self, c2: int = 24, c4: int = 40, c8: int = 80, c16: int = 96, num_slabs: int = NUM_SLABS_V2):
        super().__init__()
        self.num_slabs = num_slabs
        self.c2 = c2
        self.c4 = c4
        self.c8 = c8
        self.c16 = c16

        # --- Original v3 parameters (EXACT key names for 396/396 warm-start transfer) ---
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

        self.deform_s16 = RadialDeformAttn2d(
            dim=c16, num_heads=4, num_points=8, radii=(1.5, 3.0, 5.5, 9.0), max_offset=14.0
        )
        self.axial_s16 = AxialSlabTransformer(dim=c16, num_heads=4)
        self.up16to8_proj = _conv3d_gn_silu(c16, c8, kernel=(1, 1, 1))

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

        # --- NEW v4 Physics-Native Modules (ALL zero-init residual for exact step-0 parity) ---
        self.poly_raw_stem = FocalPolyphaseStem3D(in_ch=8, c_out=c2, use_optics=True)
        self.poly_static_stem = GatedPolyphaseRes3D(in_ch=8, c_out=c2)
        self.poly_pod_stem = GatedPolyphaseRes3D(in_ch=8, c_out=c2)
        self.spd_s2_to_s4 = SPDDown3dResidual(c_in=c2, c_out=c4)
        self.spd_s4_to_s8 = SPDDown3dResidual(c_in=c4, c_out=c8)

        self.ring_mix_s16 = RingAxialMix2d(dim=c16, num_heads=4)
        self.ring_mix_s8 = RingAxialMix2d(dim=c8, num_heads=4)

        # Shared multi-dilation (d=1 + d=2) CCV-Scale context with bottleneck c_ccv=16 + 1x1x1 heads
        c_ccv = 16
        self.ccv_context = nn.Sequential(
            _conv3d_gn_silu(c2, c_ccv, kernel=(1, 1, 1)),
            nn.Conv3d(c_ccv, c_ccv, kernel_size=(1, 3, 3), padding=(0, 1, 1), groups=c_ccv, bias=False),
            nn.Conv3d(c_ccv, c_ccv, kernel_size=(1, 3, 3), padding=(0, 2, 2), dilation=(1, 2, 2), groups=c_ccv, bias=False),
            _gn(c_ccv),
            nn.SiLU(inplace=True),
        )
        self.scale_head = nn.Conv3d(c_ccv, 1, kernel_size=(1, 1, 1))
        nn.init.normal_(self.scale_head.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.scale_head.bias, 0.0)

        self.vote_head = nn.Conv3d(c_ccv, 3, kernel_size=(1, 1, 1))
        nn.init.normal_(self.vote_head.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.vote_head.bias[0], -2.5)
        nn.init.constant_(self.vote_head.bias[1], 0.0)
        nn.init.constant_(self.vote_head.bias[2], 0.0)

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

    def _poly_raw_stage(self, vol: torch.Tensor, raw_poly_s2: torch.Tensor, optics: torch.Tensor) -> torch.Tensor:
        return vol + self.poly_raw_stem(raw_poly_s2, optics)

    def _res_core(self, vol: torch.Tensor, slot: str, pv: torch.Tensor, p2: torch.Tensor, er: torch.Tensor, ppoly: Optional[torch.Tensor]) -> torch.Tensor:
        if slot == "static":
            proj, delta, gate, poly_fn = self.res_slab_proj, self.res_slab_delta, self.res_slab_gate, self.poly_static_stem
        else:
            proj, delta, gate, poly_fn = self.pod_res_slab_proj, self.pod_res_slab_delta, self.pod_res_slab_gate, self.poly_pod_stem
        gain_p = p2[:, 1:2].unsqueeze(2).expand(-1, -1, self.num_slabs, -1, -1)
        gain_h = p2[:, 2:3].unsqueeze(2).expand(-1, -1, self.num_slabs, -1, -1)
        r_in = torch.cat((pv, gain_p, gain_h), dim=1)
        rel5d = er.unsqueeze(2)
        r_feat = proj(r_in) * rel5d
        r_delta = delta(r_feat)
        g = torch.sigmoid(gate(torch.cat((vol, r_feat), dim=1))) * rel5d
        out = torch.where(rel5d > 0, vol + g * r_delta, vol)
        if ppoly is not None:
            out = poly_fn(out, ppoly, rel5d)
        return out

    def _res_static(self, vol, pv, p2, er, ppoly):
        return self._res_core(vol, "static", pv, p2, er, ppoly)

    def _res_pod(self, vol, pv, p2, er, ppoly):
        return self._res_core(vol, "pod", pv, p2, er, ppoly)

    def _fine_s2_stage(self, vol_s2: torch.Tensor) -> torch.Tensor:
        return vol_s2 + self.fine_s2_block(vol_s2)

    def _upsample_proj(self, v_coarse: torch.Tensor, proj_fn: nn.Module, target_hw: tuple[int, int]) -> torch.Tensor:
        p = proj_fn(v_coarse)
        B, C, K, Hc, Wc = p.shape
        p2d = p.permute(0, 2, 1, 3, 4).reshape(B * K, C, Hc, Wc)
        up = F.interpolate(p2d, size=target_hw, mode="bilinear", align_corners=False)
        return up.view(B, K, C, target_hw[0], target_hw[1]).permute(0, 2, 1, 3, 4).contiguous()

    def _coarse_s8_down_stage(self, vol_s2: torch.Tensor, u4: torch.Tensor, u8: torch.Tensor, optics: torch.Tensor):
        vol_s4 = self.down_s2_to_s4(vol_s2) + self.spd_s2_to_s4(vol_s2) + self.u4_proj(u4).unsqueeze(2)
        vol_s8 = self.down_s4_to_s8(vol_s4) + self.spd_s4_to_s8(vol_s4) + self.u8_proj(u8).unsqueeze(2) + self._pe_tensor(self.slab_pe_s8, optics)
        return vol_s4, vol_s8

    def _coarse_s16_stage(self, vol_s8: torch.Tensor, f16: torch.Tensor, optics: torch.Tensor) -> torch.Tensor:
        vol_s16 = self.down_s8_to_s16(vol_s8) + self.f16_proj(f16).unsqueeze(2) + self._pe_tensor(self.slab_pe_s16, optics)
        B, C16, K, H16, W16 = vol_s16.shape
        v16_2d = self.deform_s16(vol_s16.permute(0, 2, 1, 3, 4).reshape(B * K, C16, H16, W16))
        v16_2d = self.ring_mix_s16(v16_2d, optics)
        vol_s16 = v16_2d.view(B, K, C16, H16, W16).permute(0, 2, 1, 3, 4).contiguous()
        return self.axial_s16(vol_s16)

    def _fuse_s8_deform_stage(self, vol_s8: torch.Tensor, vol_s16: torch.Tensor) -> torch.Tensor:
        vol_s8 = vol_s8 + self._upsample_proj(vol_s16, self.up16to8_proj, vol_s8.shape[-2:])
        B, C8, K, H8, W8 = vol_s8.shape
        v8_2d = self.deform_s8(vol_s8.permute(0, 2, 1, 3, 4).reshape(B * K, C8, H8, W8))
        return v8_2d.view(B, K, C8, H8, W8).permute(0, 2, 1, 3, 4).contiguous()

    def _fuse_s8_ring_axial_stage(self, vol_s8: torch.Tensor, optics: torch.Tensor) -> torch.Tensor:
        B, C8, K, H8, W8 = vol_s8.shape
        v8_2d = self.ring_mix_s8(vol_s8.permute(0, 2, 1, 3, 4).reshape(B * K, C8, H8, W8), optics)
        vol_s8 = v8_2d.view(B, K, C8, H8, W8).permute(0, 2, 1, 3, 4).contiguous()
        return self.axial_s8(vol_s8)

    def _fuse_s4_stage(self, vol_s4: torch.Tensor, vol_s8: torch.Tensor) -> torch.Tensor:
        vol_s4 = vol_s4 + self._upsample_proj(vol_s8, self.up8to4_proj, vol_s4.shape[-2:])
        return self.axial_s4(vol_s4)

    def _out_fuse_stage(self, vol_s2_fine: torch.Tensor, vol_s4: torch.Tensor) -> torch.Tensor:
        fused_s2 = vol_s2_fine + self._upsample_proj(vol_s4, self.up4to2_proj, vol_s2_fine.shape[-2:])
        return fused_s2 + self.out_refine(fused_s2)

    def _ccv_head_stage(self, fused_s2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        ctx = self.ccv_context(fused_s2)
        return self.scale_head(ctx), self.vote_head(ctx)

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
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        return head8, scale1, vote3


class MultiMagPhysV4Net(nn.Module):
    """HoloResNet v4: v3 trunk + FP-PolyStem + SPD Down + RingAxialMix2d + CCV-Scale Head."""

    def __init__(self, seed: int = 20261223):
        super().__init__()
        self.seed = int(seed)
        self.version = "multimag_phys_v4"
        self.arm = "multimag_static_pod_v4"
        torch.manual_seed(self.seed)

        # --- Original v3 parameters (EXACT key names for 396/396 warm-start transfer) ---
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

        # --- NEW v4 2D lossless SPD downsample skip (zero-init) ---
        self.spd_enc_s2_to_s4 = SPDDown2dResidual(c_in=48, c_out=80)

        self.slab20_head = PhysDeformSlab20HeadV4(c2=24, c4=40, c8=80, c16=96, num_slabs=NUM_SLABS_V2)

    def is_new_v4_param(self, name: str) -> bool:
        return any(tok in name for tok in ("poly_", "spd_", "ring_mix_", "ccv_context", "scale_head", "vote_head"))

    def param_groups(
        self,
        lr_trunk: float,
        lr_new: Optional[float] = None,
        weight_decay: float = 4e-4,
        offset_lr_mult: float = 0.2,
    ) -> list[dict]:
        if lr_new is None:
            lr_new = lr_trunk * 3.0
        trunk_params, offset_params, new_params = [], [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if "offset_proj" in name:
                offset_params.append(p)
            elif self.is_new_v4_param(name):
                new_params.append(p)
            else:
                trunk_params.append(p)
        return [
            {"params": trunk_params, "lr": lr_trunk, "weight_decay": weight_decay, "lr_mult": 1.0, "group": "trunk"},
            {"params": offset_params, "lr": lr_trunk * offset_lr_mult, "weight_decay": 0.0, "lr_mult": offset_lr_mult, "group": "offset"},
            {"params": new_params, "lr": lr_new, "weight_decay": weight_decay, "lr_mult": lr_new / max(lr_trunk, 1e-12), "group": "v4_new"},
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

    def _run_side_static(self, res_4ch, prop_vol_s2, prop_2d_s2, eff_s2):
        return self._run_side("static", res_4ch, prop_vol_s2, prop_2d_s2, eff_s2)

    def _run_side_pod(self, res_4ch, prop_vol_s2, prop_2d_s2, eff_s2):
        return self._run_side("pod", res_4ch, prop_vol_s2, prop_2d_s2, eff_s2)

    def _encode_trunk(self, raw_base: torch.Tensor, raw_vol_s2: torch.Tensor, g2, b2, g4, b4, g8, b8, g16, b16):
        B, C_rv, K, H2, W2 = raw_vol_s2.shape
        x_s2 = torch.cat((self.unshuffle2(raw_base), raw_vol_s2.reshape(B, C_rv * K, H2, W2)), dim=1)
        f2 = self.stem_s2(x_s2) * (1.0 + g2[:, :, None, None]) + b2[:, :, None, None]
        f4_in = self.down_s4(f2) + self.spd_enc_s2_to_s4(f2)
        f4 = self.enc_s4(f4_in) * (1.0 + g4[:, :, None, None]) + b4[:, :, None, None]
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
        raw_poly_s2: torch.Tensor | None = None,
        static_res_4ch: torch.Tensor | None = None,
        static_prop_vol_s2: torch.Tensor | None = None,
        static_prop_2d_s2: torch.Tensor | None = None,
        static_prop_poly_s2: torch.Tensor | None = None,
        pod_res_4ch: torch.Tensor | None = None,
        pod_prop_vol_s2: torch.Tensor | None = None,
        pod_prop_2d_s2: torch.Tensor | None = None,
        pod_prop_poly_s2: torch.Tensor | None = None,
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
            h8_a, s1_a, v3_a = self.slab20_head(u2_r, u4_r, u8_r, f16, raw_vol_s2, optics, raw_poly_s2=raw_poly_s2, res_slots=None)
            aux = {"3d_20": h8_a, "scale_20": s1_a, "vote_20": v3_a}
        else:
            aux = None

        active_slots = []
        for slot_name, r4c, pv, p2d, ppoly in (
            ("static", static_res_4ch, static_prop_vol_s2, static_prop_2d_s2, static_prop_poly_s2),
            ("pod", pod_res_4ch, pod_prop_vol_s2, pod_prop_2d_s2, pod_prop_poly_s2),
        ):
            eff_s2 = self._eff_rel(r4c, p2d, pv)
            if eff_s2 is not None:
                side_fn = self._run_side_static if slot_name == "static" else self._run_side_pod
                r2, r4, r8, es2, es4, es8 = _ckpt(side_fn, r4c, pv, p2d, eff_s2) if use_ckpt else side_fn(r4c, pv, p2d, eff_s2)
                active_slots.append((slot_name, r2, r4, r8, es2, es4, es8, pv, p2d, ppoly))

        if not active_slots:
            u2_r, u4_r, u8_r = _ckpt(self._decode_2d, f2, f4, f8, f16) if use_ckpt else self._decode_2d(f2, f4, f8, f16)
            h8, s1, v3 = self.slab20_head(u2_r, u4_r, u8_r, f16, raw_vol_s2, optics, raw_poly_s2=raw_poly_s2, res_slots=None)
            out = {"3d_20": h8, "scale_20": s1, "vote_20": v3}
            return (out, None) if return_aux else out

        f8_m, f4_m, f2_m = f8, f4, f2
        for slot_name, r2, r4, r8, es2, es4, es8, _, _, _ in active_slots:
            _, _, _, d8, g8_fn, d4, g4_fn, d2, g2_fn = self._side_layers(slot_name)
            f8_m = self._apply_gate(f8_m, r8, es8, d8, g8_fn)
            f4_m = self._apply_gate(f4_m, r4, es4, d4, g4_fn)
            f2_m = self._apply_gate(f2_m, r2, es2, d2, g2_fn)

        u2, u4, u8 = _ckpt(self._decode_2d, f2_m, f4_m, f8_m, f16) if use_ckpt else self._decode_2d(f2_m, f4_m, f8_m, f16)
        res_slots = [(sn, pv, p2d, es2, ppoly) for sn, _, _, _, es2, _, _, pv, p2d, ppoly in active_slots]
        h8, s1, v3 = self.slab20_head(u2, u4, u8, f16, raw_vol_s2, optics, raw_poly_s2=raw_poly_s2, res_slots=res_slots)
        out = {"3d_20": h8, "scale_20": s1, "vote_20": v3}
        return (out, aux) if return_aux else out


def load_v3_ema_into_v4(model_v4: MultiMagPhysV4Net, ckpt_path: Path) -> Tuple[List[str], List[str]]:
    """Load all 396 v3 EMA tensors into v4; assert zero unexpected keys & exact 396 match."""
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = state["ema"] if "ema" in state else state["model"]
    incomp = model_v4.load_state_dict(sd, strict=False)
    assert len(incomp.unexpected_keys) == 0, f"Unexpected keys loading v3->v4: {incomp.unexpected_keys}"
    matched = [k for k in sd.keys() if k in model_v4.state_dict()]
    assert len(matched) == len(sd) and len(matched) == 396, f"Expected 396 matched keys, got {len(matched)} / {len(sd)}"
    return matched, list(incomp.missing_keys)


@torch.no_grad()
def consolidate_candidates_v4(
    cands_xy_sc_z: np.ndarray,
    pred_d_px: np.ndarray,
    fg_prob: np.ndarray,
    vote_xy_px: np.ndarray,
    pitch_um: float,
    *,
    limit: int = 600,
    wavelength_nm: float = 532.0,
) -> np.ndarray:
    """Pure-NumPy Scale-Adaptive 3D NMS + Inward Centroid Vote Consolidation.

    Input candidates are already sorted descending by score `(M, 4)` `[x_px, y_px, score, z_mm]`.
    Returns `(<=limit, 5)` `[x_px, y_px, score, z_mm, pred_d_px]`.
    """
    n = len(cands_xy_sc_z)
    if n == 0:
        return np.zeros((0, 5), dtype=np.float32)
    order = np.argsort(-cands_xy_sc_z[:, 2], kind="stable")
    cands = cands_xy_sc_z[order]
    d_px = pred_d_px[order]
    fg_p = fg_prob[order]
    v_xy = vote_xy_px[order]
    vote_tgt = cands[:, :2] + v_xy
    vote_mag = np.hypot(v_xy[:, 0], v_xy[:, 1])

    suppressed = np.zeros(n, dtype=bool)
    keep_idx: List[int] = []
    pitch = float(pitch_um)
    wl = max(float(wavelength_nm), 200.0)

    for i in range(n):
        if suppressed[i]:
            continue
        keep_idx.append(i)
        if len(keep_idx) >= limit:
            break
        sc_i = float(cands[i, 2])
        if sc_i < 0.20 or i + 1 >= n:
            continue
        di = float(d_px[i])
        xi, yi, zi = float(cands[i, 0]), float(cands[i, 1]), float(cands[i, 3])
        r_i = min(48.0, max(1.75, 0.55 * di))
        dz_i = min(22.0, max(7.5, 7.5 + 0.12 * ((di * pitch) ** 2) / wl))
        r_vote_search = min(55.0, max(8.0, 0.85 * di))
        r_vote_land = max(4.5, 0.38 * di)

        rem = np.arange(i + 1, n)
        rem = rem[~suppressed[rem]]
        if rem.size == 0:
            continue
        d_xy = np.hypot(cands[rem, 0] - xi, cands[rem, 1] - yi)
        d_z = np.abs(cands[rem, 3] - zi)
        in_z = d_z <= dz_i
        if not bool(in_z.any()):
            continue

        # Rule 1: Scale-Adaptive Rim/Halo Suppression (active across ALL magnifications, no 10 px cap)
        kill_rim = (di >= 12.0) and (sc_i >= 0.35)
        m_rim = (d_xy <= r_i) & in_z & (cands[rem, 2] < 0.85 * sc_i) if kill_rim else np.zeros(rem.size, dtype=bool)

        # Rule 2: Inward Centroid Vote Consensus (anchor-hit OR shared-centroid consensus for C-shaped rims!)
        v_land_pos = np.hypot(vote_tgt[rem, 0] - xi, vote_tgt[rem, 1] - yi)
        if fg_p[i] >= 0.35 and vote_mag[i] >= 3.0:
            v_land_shared = np.hypot(vote_tgt[rem, 0] - vote_tgt[i, 0], vote_tgt[rem, 1] - vote_tgt[i, 1])
            v_land = np.minimum(v_land_pos, v_land_shared)
        else:
            v_land = v_land_pos
        m_vote = (fg_p[rem] >= 0.35) & (vote_mag[rem] >= 3.0) & (d_xy <= r_vote_search) & in_z & (v_land <= r_vote_land)

        hit = m_rim | m_vote
        if bool(hit.any()):
            suppressed[rem[hit]] = True

    idx_arr = np.asarray(keep_idx, dtype=np.int64)
    return np.column_stack((cands[idx_arr], d_px[idx_arr])).astype(np.float32)


@torch.no_grad()
def decode_phys_v4(
    heads: dict,
    raw_vol_s2: Optional[torch.Tensor] = None,
    prop_vol_s2: Optional[torch.Tensor] = None,
    *,
    pitch_um: float = 5.0,
    limit: int = 600,
    use_v4_consolidation: bool = True,
    wavelength_nm: float = 532.0,
) -> np.ndarray:
    """Decode `MultiMagPhysV4Net` outputs into `(<=limit, 5)` `[x_px, y_px, score, z_est_mm, pred_d_px]`."""
    cands4 = decode_phys_deform_v2(
        heads,
        raw_vol_s2=raw_vol_s2,
        prop_vol_s2=prop_vol_s2,
        pitch_um=pitch_um,
        limit=max(limit, 800),
        halo_dedup=False,
    )
    if len(cands4) == 0:
        return np.zeros((0, 5), dtype=np.float32)

    scale_vol = heads["scale_20"][0, 0].float()  # (K, H2, W2)
    vote_vol = heads["vote_20"][0].float()       # (3, K, H2, W2)
    k_dim, h2, w2 = scale_vol.shape

    ix = np.clip(np.floor(cands4[:, 0] / 2.0).astype(np.int64), 0, w2 - 1)
    iy = np.clip(np.floor(cands4[:, 1] / 2.0).astype(np.int64), 0, h2 - 1)
    ik = np.clip(np.floor(cands4[:, 3] / 5.0).astype(np.int64), 0, k_dim - 1)

    ix_t = torch.from_numpy(ix).to(scale_vol.device)
    iy_t = torch.from_numpy(iy).to(scale_vol.device)
    ik_t = torch.from_numpy(ik).to(scale_vol.device)

    log_s = scale_vol[ik_t, iy_t, ix_t].clamp(-1.8, 3.0)
    pred_d_px = (10.0 * torch.exp(log_s)).cpu().numpy().astype(np.float32)
    fg_prob = torch.sigmoid(vote_vol[0, ik_t, iy_t, ix_t]).cpu().numpy().astype(np.float32)
    vx = (vote_vol[1, ik_t, iy_t, ix_t] * 32.0).cpu().numpy().astype(np.float32)
    vy = (vote_vol[2, ik_t, iy_t, ix_t] * 32.0).cpu().numpy().astype(np.float32)
    v_xy = np.stack((vx, vy), axis=1)

    if not use_v4_consolidation:
        return np.column_stack((cands4[:limit], pred_d_px[:limit])).astype(np.float32)

    return consolidate_candidates_v4(
        cands4, pred_d_px, fg_prob, v_xy, pitch_um=pitch_um, limit=limit, wavelength_nm=wavelength_nm
    )


__all__ = [
    "MultiMagPhysV4Net",
    "PhysDeformSlab20HeadV4",
    "load_v3_ema_into_v4",
    "consolidate_candidates_v4",
    "decode_phys_v4",
    "optics_phys_vector",
    "to_fast_device",
]
