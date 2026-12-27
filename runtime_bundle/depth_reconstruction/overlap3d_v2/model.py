"""Frozen 3D20 neural head and decoder from the 2026-12-10 training run."""
from __future__ import annotations

from functools import lru_cache
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .features import NUM_SLABS_V2, SLAB_MM_V2

ARMS_V2 = ("v2_3d20_s2", "v2_3d20_s2_t3", "v2_3d20_s2_t3_hybrid")

def to_fast_device(model: nn.Module, device: torch.device) -> nn.Module:
    """Move mixed 2D/3D modules to `device` using channels_last for 4D weights and channels_last_3d for 5D weights."""
    model = model.to(device=device)
    for p in model.parameters():
        if p.ndim == 4:
            p.data = p.data.contiguous(memory_format=torch.channels_last)
        elif p.ndim == 5:
            p.data = p.data.contiguous(memory_format=torch.channels_last_3d)
    return model


def optics_vector(pitch_um: float, mag: float, wavelength_nm: float = 532.0, device=None) -> torch.Tensor:
    return torch.tensor(
        [math.log2(mag / 2.0), math.log2(pitch_um / 10.0), (wavelength_nm - 532.0) / 100.0],
        dtype=torch.float32,
        device=device,
    )


@lru_cache(maxsize=4)
def _gaussian_peel_psf(device_str: str, sigma: float = 0.65) -> torch.Tensor:
    """5x5 normalized Gaussian PSF (sigma=0.65 grid cells, matched to point-slot focal sharpness) for shoulder peeling."""
    device = torch.device(device_str)
    ax = torch.arange(-2, 3, dtype=torch.float32, device=device)
    yy, xx = torch.meshgrid(ax, ax, indexing="ij")
    psf = torch.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
    psf = psf / psf[2, 2]
    return psf[None, None]  # (1, 1, 5, 5)


def _conv2d_bn_silu(cin: int, cout: int, kernel: int = 3, stride: int = 1, groups: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel, stride, kernel // 2, groups=groups, bias=False),
        nn.BatchNorm2d(cout),
        nn.SiLU(inplace=True),
    )


def _block2d(width: int) -> nn.Sequential:
    return nn.Sequential(
        _conv2d_bn_silu(width, width, 3, groups=width),
        _conv2d_bn_silu(width, width, 1),
        _conv2d_bn_silu(width, width, 3, groups=width),
        _conv2d_bn_silu(width, width, 1),
    )


def _conv3d_bn_silu(cin: int, cout: int, kernel=(3, 3, 3), groups: int = 1) -> nn.Sequential:
    pad = tuple(k // 2 for k in kernel)
    return nn.Sequential(
        nn.Conv3d(cin, cout, kernel, padding=pad, groups=groups, bias=False),
        nn.BatchNorm3d(cout),
        nn.SiLU(inplace=True),
    )


def _ckpt_bn_safe(root_mod: nn.Module, fn, *args):
    """Run gradient checkpointing while keeping BatchNorm running stats identical to a single forward pass."""
    first_call = [True]
    bns = [m for m in root_mod.modules() if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm3d))]

    def _wrapped(*call_args):
        if first_call[0]:
            first_call[0] = False
            return fn(*call_args)
        old_m = [m.momentum for m in bns]
        old_n = [m.num_batches_tracked.clone() if m.num_batches_tracked is not None else None for m in bns]
        try:
            for m in bns:
                m.momentum = 0.0
            return fn(*call_args)
        finally:
            for m, om, on in zip(bns, old_m, old_n):
                m.momentum = om
                if on is not None:
                    m.num_batches_tracked.copy_(on)

    return checkpoint(_wrapped, *args, use_reentrant=False)


class Slab20Stride2Head(nn.Module):
    """20-Slab (5.0 mm/slab) x Stride-2 (2.0 px/cell) 3D Axial-Spatial Dual-Slot Overlap Head.

    Outputs `(B, 8, K=20, H/2, W/2)`:
      - 0..3: Primary particle slot `[logit_1, dx_1, dy_1, dz_1]`
      - 4..7: Companion close-overlap twin slot `[logit_2, rdx_2, rdy_2, rdz_2]` resolving `< 4 px & < 10 mm` pairs
              that fall inside the same or 1-step-adjacent `(5 mm, 2 px)` 3x3x3 Chebyshev neighborhood!
    """

    def __init__(self, in_ch: int = 48, width: int = 16, num_slabs: int = NUM_SLABS_V2, use_t3: bool = False):
        super().__init__()
        self.num_slabs = num_slabs
        self.use_t3 = use_t3

        self.spatial_proj = nn.Sequential(
            nn.Conv2d(in_ch, width, 1, bias=False),
            nn.BatchNorm2d(width),
            nn.SiLU(inplace=True),
        )
        self.raw_slab_proj = _conv3d_bn_silu(2, width, kernel=(1, 1, 1))
        self.slab_emb = nn.Parameter(torch.zeros(1, width, num_slabs, 1, 1))
        nn.init.normal_(self.slab_emb, mean=0.0, std=0.02)

        # 5 per-slab propagation channels: [dark_20, peel_plus_bright_20, prom_20, peel_gain, hidden_gain]
        self.res_slab_proj = _conv3d_bn_silu(5, width, kernel=(1, 1, 1))
        self.res_slab_delta = nn.Conv3d(width, width, 1)
        self.res_slab_gate = nn.Conv3d(2 * width, 1, 1)
        nn.init.normal_(self.res_slab_delta.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.res_slab_delta.bias)
        nn.init.zeros_(self.res_slab_gate.weight)
        nn.init.constant_(self.res_slab_gate.bias, -1.2)

        if use_t3:
            # 3 per-slab 3-frame channels: [t3_env_20, t3_motion_mean, t3_motion_min]
            self.t3_slab_proj = _conv3d_bn_silu(3, width, kernel=(1, 1, 1))
            self.t3_slab_delta = nn.Conv3d(width, width, 1)
            self.t3_slab_gate = nn.Conv3d(2 * width, 1, 1)
            nn.init.normal_(self.t3_slab_delta.weight, mean=0.0, std=1e-3)
            nn.init.zeros_(self.t3_slab_delta.bias)
            nn.init.zeros_(self.t3_slab_gate.weight)
            nn.init.constant_(self.t3_slab_gate.bias, -1.2)

        self.axial_spatial_block = nn.Sequential(
            _conv3d_bn_silu(width, width, kernel=(3, 3, 3), groups=width),
            _conv3d_bn_silu(width, width, kernel=(1, 1, 1)),
            _conv3d_bn_silu(width, width, kernel=(3, 3, 3), groups=width),
            _conv3d_bn_silu(width, width, kernel=(1, 1, 1)),
        )
        self.out_head = nn.Conv3d(width, 8, 1)
        with torch.no_grad():
            nn.init.normal_(self.out_head.weight, mean=0.0, std=0.01)
            self.out_head.bias.zero_()
            self.out_head.bias[0] = -4.5  # Primary prior (~1.1%)
            self.out_head.bias[4] = -5.5  # Companion overlap prior (~0.4%)

    def _forward_core(
        self,
        feat_s2: torch.Tensor,
        raw_vol_s2: torch.Tensor,
        prop_vol_s2: torch.Tensor | None = None,
        prop_2d_s2: torch.Tensor | None = None,
        eff_rel_s2: torch.Tensor | None = None,
        t3_motion_s2: torch.Tensor | None = None,
        t3_env_20: torch.Tensor | None = None,
        eff_t3_s2: torch.Tensor | None = None,
    ) -> torch.Tensor:
        base_vol = (
            self.spatial_proj(feat_s2)[:, :, None, :, :]
            + self.raw_slab_proj(raw_vol_s2.to(feat_s2.dtype))
            + self.slab_emb.to(feat_s2.dtype)
        )

        vol = base_vol
        if prop_vol_s2 is not None and prop_2d_s2 is not None and eff_rel_s2 is not None:
            peel_g = prop_2d_s2[:, 2:3][:, :, None].expand(-1, -1, self.num_slabs, -1, -1)
            hid_g = prop_2d_s2[:, 3:4][:, :, None].expand(-1, -1, self.num_slabs, -1, -1)
            res_in = torch.cat((prop_vol_s2, peel_g, hid_g), dim=1).to(base_vol.dtype)
            r_feat = self.res_slab_proj(res_in)
            r_delta = self.res_slab_delta(r_feat)
            rel5d = eff_rel_s2[:, :, None, :, :].to(base_vol.dtype)
            gate = torch.sigmoid(self.res_slab_gate(torch.cat((vol, r_feat), dim=1))) * rel5d
            vol = torch.where(rel5d > 0, vol + gate * r_delta, vol)

        if self.use_t3 and t3_motion_s2 is not None and t3_env_20 is not None and eff_t3_s2 is not None:
            m_exp = t3_motion_s2[:, :, None, :, :].expand(-1, -1, self.num_slabs, -1, -1)
            t3_in = torch.cat((t3_env_20, m_exp), dim=1).to(vol.dtype)
            t_feat = self.t3_slab_proj(t3_in)
            t_delta = self.t3_slab_delta(t_feat)
            t5d = eff_t3_s2[:, :, None, :, :].to(vol.dtype)
            t_gate = torch.sigmoid(self.t3_slab_gate(torch.cat((vol, t_feat), dim=1))) * t5d
            vol = torch.where(t5d > 0, vol + t_gate * t_delta, vol)

        vol = vol + self.axial_spatial_block(vol)
        return self.out_head(vol)  # (B, 8, 20, H/2, W/2)

    def _forward_inner_ckpt(
        self,
        feat_s2: torch.Tensor,
        raw_vol_s2: torch.Tensor,
        prop_vol_s2: torch.Tensor | None = None,
        prop_2d_s2: torch.Tensor | None = None,
        eff_rel_s2: torch.Tensor | None = None,
        t3_motion_s2: torch.Tensor | None = None,
        t3_env_20: torch.Tensor | None = None,
        eff_t3_s2: torch.Tensor | None = None,
    ) -> torch.Tensor:
        vol = _ckpt_bn_safe(
            self,
            lambda fs2, rv: (
                self.spatial_proj(fs2)[:, :, None, :, :]
                + self.raw_slab_proj(rv.to(fs2.dtype))
                + self.slab_emb.to(fs2.dtype)
            ),
            feat_s2,
            raw_vol_s2,
        )
        if prop_vol_s2 is not None and prop_2d_s2 is not None and eff_rel_s2 is not None:
            def _seg_res(v, pv, p2d, er):
                pg = p2d[:, 2:3][:, :, None].expand(-1, -1, self.num_slabs, -1, -1)
                hg = p2d[:, 3:4][:, :, None].expand(-1, -1, self.num_slabs, -1, -1)
                rf = self.res_slab_proj(torch.cat((pv, pg, hg), dim=1).to(v.dtype))
                rd = self.res_slab_delta(rf)
                r5 = er[:, :, None, :, :].to(v.dtype)
                g = torch.sigmoid(self.res_slab_gate(torch.cat((v, rf), dim=1))) * r5
                return torch.where(r5 > 0, v + g * rd, v)

            vol = _ckpt_bn_safe(self, _seg_res, vol, prop_vol_s2, prop_2d_s2, eff_rel_s2)

        if self.use_t3 and t3_motion_s2 is not None and t3_env_20 is not None and eff_t3_s2 is not None:
            def _seg_t3(v, tm, te, et):
                me = tm[:, :, None, :, :].expand(-1, -1, self.num_slabs, -1, -1)
                tf = self.t3_slab_proj(torch.cat((te, me), dim=1).to(v.dtype))
                td = self.t3_slab_delta(tf)
                t5 = et[:, :, None, :, :].to(v.dtype)
                tg = torch.sigmoid(self.t3_slab_gate(torch.cat((v, tf), dim=1))) * t5
                return torch.where(t5 > 0, v + tg * td, v)

            vol = _ckpt_bn_safe(self, _seg_t3, vol, t3_motion_s2, t3_env_20, eff_t3_s2)

        x = _ckpt_bn_safe(self, lambda v: self.axial_spatial_block[0](v), vol)
        x = _ckpt_bn_safe(self, lambda v: self.axial_spatial_block[1](v), x)
        x = _ckpt_bn_safe(self, lambda v: self.axial_spatial_block[2](v), x)
        return self.out_head(vol + self.axial_spatial_block[3](x))

    def forward(
        self,
        feat_s2: torch.Tensor,
        raw_vol_s2: torch.Tensor,
        prop_vol_s2: torch.Tensor | None = None,
        prop_2d_s2: torch.Tensor | None = None,
        eff_rel_s2: torch.Tensor | None = None,
        t3_motion_s2: torch.Tensor | None = None,
        t3_env_20: torch.Tensor | None = None,
        eff_t3_s2: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.training and torch.is_grad_enabled():
            return _ckpt_bn_safe(
                self,
                self._forward_inner_ckpt,
                feat_s2,
                raw_vol_s2,
                prop_vol_s2,
                prop_2d_s2,
                eff_rel_s2,
                t3_motion_s2,
                t3_env_20,
                eff_t3_s2,
            )
        return self._forward_core(
            feat_s2,
            raw_vol_s2,
            prop_vol_s2,
            prop_2d_s2,
            eff_rel_s2,
            t3_motion_s2,
            t3_env_20,
            eff_t3_s2,
        )


class Overlap3Dv2Net(nn.Module):
    """High-resolution Stride-2 20-Slab Overlap3D-v2 network with bitwise-identical `t1` and `fallback` modes."""

    def __init__(self, arm: str, seed: int):
        super().__init__()
        assert arm in ARMS_V2, arm
        self.arm = arm
        self.use_t3 = arm in ("v2_3d20_s2_t3", "v2_3d20_s2_t3_hybrid")
        self.is_hybrid = arm == "v2_3d20_s2_t3_hybrid"

        # Spatial Stride-2 -> Stride-4 -> Stride-8 -> Stride-16 U-Net
        # PixelUnshuffle(2) on 5ch raw_base (20ch) + flattened raw_vol_s2 (40ch) = 60ch at Stride-2
        self.unshuffle2 = nn.PixelUnshuffle(2)
        self.stem_s2 = nn.Sequential(_conv2d_bn_silu(20 + 40, 36, 1), _block2d(36))
        self.down_s4 = _conv2d_bn_silu(36, 56, stride=2)
        self.enc_s4 = _block2d(56)
        self.down_s8 = _conv2d_bn_silu(56, 88, stride=2)
        self.enc_s8 = _block2d(88)
        self.down_s16 = _conv2d_bn_silu(88, 128, stride=2)
        self.enc_s16 = nn.Sequential(_block2d(128), _block2d(128))

        self.dec_s8 = nn.Sequential(_conv2d_bn_silu(88 + 128, 88, 1), _block2d(88))
        self.dec_s4 = nn.Sequential(_conv2d_bn_silu(56 + 88, 56, 1), _block2d(56))
        self.dec_s2 = nn.Sequential(_conv2d_bn_silu(36 + 56, 48, 1), _block2d(48))

        # Continuous Optical Conditioning FiLM across s2 (36), s4 (56), s8 (88), s16 (128)
        film_ch = 36 + 56 + 88 + 128
        self.optics_mlp = nn.Sequential(
            nn.Linear(3, 32),
            nn.SiLU(inplace=True),
            nn.Linear(32, 2 * film_ch),
        )
        nn.init.zeros_(self.optics_mlp[-1].weight)
        nn.init.zeros_(self.optics_mlp[-1].bias)

        # Residual + Half-Aperture 20-slab side pyramid (at Stride-2, Stride-4, Stride-8)
        # PixelUnshuffle(2) on 4ch residual (16ch) + flattened prop_vol_s2 (60ch) + prop_2d_s2 (5ch) = 81ch
        self.side_s2 = nn.Sequential(_conv2d_bn_silu(16 + 60 + 5, 32, 1), _block2d(32))
        self.side_s4 = nn.Sequential(_conv2d_bn_silu(32, 44, stride=2), _block2d(44))
        self.side_s8 = nn.Sequential(_conv2d_bn_silu(44, 56, stride=2), _block2d(56))

        self.delta_s8 = nn.Conv2d(56, 88, 1)
        self.gate_s8 = nn.Conv2d(88 + 56, 1, 1)
        self.delta_s4 = nn.Conv2d(44, 56, 1)
        self.gate_s4 = nn.Conv2d(56 + 44, 1, 1)
        self.delta_s2 = nn.Sequential(_conv2d_bn_silu(32 + 44, 48, 1), nn.Conv2d(48, 48, 1))
        self.gate_s2 = nn.Conv2d(48 + 48, 1, 1)

        for d_layer, g_layer in (
            (self.delta_s8, self.gate_s8),
            (self.delta_s4, self.gate_s4),
            (self.delta_s2[-1], self.gate_s2),
        ):
            nn.init.normal_(d_layer.weight, mean=0.0, std=1e-3)
            nn.init.zeros_(d_layer.bias)
            nn.init.zeros_(g_layer.weight)
            nn.init.constant_(g_layer.bias, -1.2)

        if self.use_t3:
            # 2D Stride-2 temporal motion context: t3_motion_s2 (2ch) + t3_env_20 max/mean (2ch) = 4ch -> 24ch
            self.t3_s2 = nn.Sequential(_conv2d_bn_silu(4, 24, 3), _block2d(24))
            self.delta_t3 = nn.Conv2d(24, 48, 1)
            self.gate_t3 = nn.Conv2d(48 + 24, 1, 1)
            nn.init.normal_(self.delta_t3.weight, mean=0.0, std=1e-3)
            nn.init.zeros_(self.delta_t3.bias)
            nn.init.zeros_(self.gate_t3.weight)
            nn.init.constant_(self.gate_t3.bias, -1.2)

        self.slab20_head = Slab20Stride2Head(in_ch=48, width=16, num_slabs=NUM_SLABS_V2, use_t3=self.use_t3)

    def _film(self, x: torch.Tensor, g: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return x * (1.0 + g[:, :, None, None].to(x.dtype)) + b[:, :, None, None].to(x.dtype)

    def _decode_fpn_core(self, f2: torch.Tensor, f4: torch.Tensor, f8: torch.Tensor, g16: torch.Tensor, b16: torch.Tensor) -> torch.Tensor:
        f16 = self._film(self.enc_s16(self.down_s16(f8)), g16, b16)
        u8 = self.dec_s8(torch.cat((f8, F.interpolate(f16, size=f8.shape[-2:], mode="nearest")), dim=1))
        u4 = self.dec_s4(torch.cat((f4, F.interpolate(u8, size=f4.shape[-2:], mode="nearest")), dim=1))
        u2 = self.dec_s2(torch.cat((f2, F.interpolate(u4, size=f2.shape[-2:], mode="nearest")), dim=1))
        return u2

    def _decode_fpn(self, f2: torch.Tensor, f4: torch.Tensor, f8: torch.Tensor, g16: torch.Tensor, b16: torch.Tensor) -> torch.Tensor:
        if self.training and torch.is_grad_enabled():
            return _ckpt_bn_safe(self, self._decode_fpn_core, f2, f4, f8, g16, b16)
        return self._decode_fpn_core(f2, f4, f8, g16, b16)

    def forward(
        self,
        raw_base: torch.Tensor,
        raw_vol_s2: torch.Tensor,
        res_4ch: torch.Tensor | None = None,
        prop_vol_s2: torch.Tensor | None = None,
        prop_2d_s2: torch.Tensor | None = None,
        optics: torch.Tensor | None = None,
        t3_motion_s2: torch.Tensor | None = None,
        t3_env_20: torch.Tensor | None = None,
        *,
        return_aux: bool = False,
    ):
        ckpt_2d = self.training and torch.is_grad_enabled()
        b, _, h2, w2 = raw_vol_s2.shape[0], raw_vol_s2.shape[1], raw_vol_s2.shape[-2], raw_vol_s2.shape[-1]
        if optics is None:
            is_cf3 = (raw_base[:, 4, 0, 0] > 0).float()
            mag = torch.where(is_cf3 > 0.5, torch.full_like(is_cf3, 3.15), torch.full_like(is_cf3, 2.08))
            pitch = 20.0 / mag
            optics = torch.stack((torch.log2(mag / 2.0), torch.log2(pitch / 10.0), torch.zeros_like(mag)), dim=1)

        g2, b2, g4, b4, g8, b8, g16, b16 = torch.split(
            self.optics_mlp(optics.float()), [36, 36, 56, 56, 88, 88, 128, 128], dim=1
        )

        raw_in_s2 = torch.cat((self.unshuffle2(raw_base), raw_vol_s2.flatten(1, 2).to(raw_base.dtype)), dim=1)
        stem_f = _ckpt_bn_safe(self, self.stem_s2, raw_in_s2) if ckpt_2d else self.stem_s2(raw_in_s2)
        f2 = self._film(stem_f, g2, b2)
        f4_enc = self.down_s4(f2)
        f4 = self._film(self.enc_s4(f4_enc) + f4_enc, g4, b4)
        f8_enc = self.down_s8(f4)
        f8 = self._film(self.enc_s8(f8_enc) + f8_enc, g8, b8)

        need_raw = (res_4ch is None) or return_aux
        u2_raw = self._decode_fpn(f2, f4, f8, g16, b16) if need_raw else None

        if res_4ch is None or prop_vol_s2 is None or prop_2d_s2 is None:
            out = {"3d_20": self.slab20_head(u2_raw, raw_vol_s2)}
            return (out, None) if return_aux else out

        # Frame-level availability ensures exact `torch.equal` bitwise fallback when `res_4ch[:, 2] = 0` everywhere,
        # while Half-Aperture `prop_2d_s2[:, 4:5]` (`rel_aperture_s2`) keeps dark-soot particles active in valid frames!
        frame_avail = (res_4ch[:, 2:3].float().amax(dim=(-2, -1), keepdim=True) > 0).to(f2.dtype)
        eff_rel_s2 = (prop_2d_s2[:, 4:5].to(f2.dtype)) * frame_avail
        eff_rel_s4 = F.avg_pool2d(eff_rel_s2.float(), 2).to(f2.dtype)
        eff_rel_s8 = F.avg_pool2d(eff_rel_s4.float(), 2).to(f2.dtype)

        side_in = torch.cat(
            (self.unshuffle2(res_4ch).to(f2.dtype), prop_vol_s2.flatten(1, 2).to(f2.dtype), prop_2d_s2.to(f2.dtype)),
            dim=1,
        )
        s2 = _ckpt_bn_safe(self, self.side_s2, side_in) if ckpt_2d else self.side_s2(side_in)
        s4 = self.side_s4(s2)
        s8 = self.side_s8(s4)

        d8 = self.delta_s8(s8)
        g_s8 = torch.sigmoid(self.gate_s8(torch.cat((f8, s8), dim=1))) * eff_rel_s8
        f8_g = torch.where(eff_rel_s8 > 0, f8 + g_s8 * d8, f8)

        d4 = self.delta_s4(s4)
        g_s4 = torch.sigmoid(self.gate_s4(torch.cat((f4, s4), dim=1))) * eff_rel_s4
        f4_g = torch.where(eff_rel_s4 > 0, f4 + g_s4 * d4, f4)

        u2_dec = self._decode_fpn(f2, f4_g, f8_g, g16, b16)
        s2_ctx = torch.cat((s2, F.interpolate(s4, size=(h2, w2), mode="nearest")), dim=1)
        d2 = _ckpt_bn_safe(self, self.delta_s2, s2_ctx) if ckpt_2d else self.delta_s2(s2_ctx)
        g_s2 = torch.sigmoid(self.gate_s2(torch.cat((u2_dec, d2), dim=1))) * eff_rel_s2
        u2_out = torch.where(eff_rel_s2 > 0, u2_dec + g_s2 * d2, u2_dec)

        eff_t3_s2 = None
        if self.use_t3 and t3_motion_s2 is not None and t3_env_20 is not None:
            t3_has = (t3_motion_s2.float().amax(dim=(-3, -2, -1), keepdim=True) > 0).to(f2.dtype) * frame_avail
            eff_t3_s2 = torch.clamp(eff_rel_s2, min=0.35) * t3_has
            t3_2d_in = torch.cat(
                (t3_motion_s2.to(f2.dtype), t3_env_20[:, 0].amax(dim=1, keepdim=True).to(f2.dtype), t3_env_20[:, 0].mean(dim=1, keepdim=True).to(f2.dtype)),
                dim=1,
            )
            t3_f = _ckpt_bn_safe(self, self.t3_s2, t3_2d_in) if ckpt_2d else self.t3_s2(t3_2d_in)
            dt3 = self.delta_t3(t3_f)
            gt3 = torch.sigmoid(self.gate_t3(torch.cat((u2_out, t3_f), dim=1))) * eff_t3_s2
            u2_out = torch.where(eff_t3_s2 > 0, u2_out + gt3 * dt3, u2_out)

        out = {
            "3d_20": self.slab20_head(
                u2_out,
                raw_vol_s2,
                prop_vol_s2,
                prop_2d_s2,
                eff_rel_s2,
                t3_motion_s2 if self.use_t3 else None,
                t3_env_20 if self.use_t3 else None,
                eff_t3_s2 if self.use_t3 else None,
            )
        }
        aux = {"3d_20": self.slab20_head(u2_raw, raw_vol_s2)} if (return_aux and u2_raw is not None) else None
        return (out, aux) if return_aux else out


@torch.no_grad()
def decode_overlap3d_v2(
    heads: dict,
    raw_vol_s2: torch.Tensor | None = None,
    prop_vol_s2: torch.Tensor | None = None,
    *,
    limit: int = 600,
    use_companion: bool = True,
    use_shoulder_peel: bool = True,
    use_axial_gate: bool = True,
) -> np.ndarray:
    """Decode `(1, 8, 20, H/2, W/2)` predictions into `(N, 4)` `[x_px, y_px, score, z_est_mm]`.

    Combines:
      1. Pass-1 true 3D `(3_z, 3_y, 3_x)` local maxima on the fine `5 mm x 2 px` grid (`8x` smaller blind zone!).
      2. Pass-2 Companion Twin-Overlap Slot `[logit_2, rdx_2, rdy_2, rdz_2]` resolving `< 4 px & < 10 mm` pairs.
      3. Pass-3 Gaussian shoulder-peak peeling (`sigma = 0.65` cells = `1.3 px`) for tight microburst clusters.
      4. Fine-voxel 3D Cylinder NMS (`d_xy <= 1.75 px AND |dz| <= 7.5 mm`) + 20-slab 1D physical focal-peak axial gate.
    """
    vol = heads["3d_20"][0].float()  # (8, 20, H2, W2)
    scores_1 = vol[0].sigmoid()      # (20, H2, W2)
    scores_2 = vol[4].sigmoid()      # (20, H2, W2)
    k_dim, h2, w2 = scores_1.shape
    hw2 = h2 * w2
    device = vol.device

    # Pass 1: True 3D (3, 3, 3) local maxima on 20-slab x Stride-2 grid
    max_3d = F.max_pool3d(scores_1[None, None], kernel_size=(3, 3, 3), stride=1, padding=1)[0, 0]
    p1_mask = scores_1 == max_3d
    v1, flat1 = scores_1.masked_fill(~p1_mask, -1.0).flatten().topk(min(900, scores_1.numel()))
    keep1 = v1 >= 1e-4
    v1, flat1 = v1[keep1], flat1[keep1]

    c_list = []
    if v1.numel():
        k1 = flat1 // hw2
        rem1 = flat1 % hw2
        y1, x1 = rem1 // w2, rem1 % w2
        dx1 = vol[1, k1, y1, x1].clamp(-0.6, 0.6)
        dy1 = vol[2, k1, y1, x1].clamp(-0.6, 0.6)
        dz1 = vol[3, k1, y1, x1].clamp(-0.6, 0.6)
        cx1 = (x1.float() + 0.5 + dx1) * 2.0
        cy1 = (y1.float() + 0.5 + dy1) * 2.0
        z1 = ((k1.float() + 0.5 + dz1) * SLAB_MM_V2).clamp(0.0, 100.0)
        c_list.append(torch.stack((cx1, cy1, v1, z1), dim=1))

        # Pass 2: Companion Twin-Overlap Slot emitted directly from active primary peaks
        if use_companion:
            s2_at_p1 = scores_2[k1, y1, x1]
            twin_active = (v1 >= 0.14) & (s2_at_p1 >= 0.12)
            if bool(twin_active.any()):
                kt, yt, xt = k1[twin_active], y1[twin_active], x1[twin_active]
                cxt_base = (xt.float() + 0.5) * 2.0
                cyt_base = (yt.float() + 0.5) * 2.0
                zt_base = (kt.float() + 0.5) * SLAB_MM_V2
                rdx2 = vol[5, kt, yt, xt].clamp(-3.2, 3.2) * 2.0
                rdy2 = vol[6, kt, yt, xt].clamp(-3.2, 3.2) * 2.0
                rdz2 = vol[7, kt, yt, xt].clamp(-2.2, 2.2) * SLAB_MM_V2
                vt = 0.92 * torch.sqrt((v1[twin_active] * s2_at_p1[twin_active]).clamp_min(1e-8))
                c_list.append(
                    torch.stack(
                        (cxt_base + rdx2, cyt_base + rdy2, vt, (zt_base + rdz2).clamp(0.0, 100.0)),
                        dim=1,
                    )
                )

    # Pass 3: Gaussian Shoulder-Peak Peeling on Stride-2 20-slab map (`sigma = 0.65` cells = `1.3 px`!)
    if use_shoulder_peel:
        psf = _gaussian_peel_psf(str(device), sigma=0.65)
        strong_1 = torch.where(p1_mask & (scores_1 >= 0.24), scores_1, torch.zeros_like(scores_1))
        peeled_1 = torch.clamp(scores_1 - F.conv2d(strong_1[:, None], psf, padding=2)[:, 0], min=0.0)
        p3_max = F.max_pool3d(peeled_1[None, None], kernel_size=(3, 3, 3), stride=1, padding=1)[0, 0]
        p3_mask = (~p1_mask) & (peeled_1 == p3_max) & (peeled_1 >= 0.08)
        if bool(p3_mask.any()):
            v3, flat3 = (0.90 * peeled_1).masked_fill(~p3_mask, -1.0).flatten().topk(min(240, peeled_1.numel()))
            keep3 = v3 >= 0.0
            v3, flat3 = v3[keep3], flat3[keep3]
            k3 = flat3 // hw2
            rem3 = flat3 % hw2
            y3, x3 = rem3 // w2, rem3 % w2
            dx3 = vol[1, k3, y3, x3].clamp(-0.6, 0.6)
            dy3 = vol[2, k3, y3, x3].clamp(-0.6, 0.6)
            dz3 = vol[3, k3, y3, x3].clamp(-0.6, 0.6)
            c_list.append(
                torch.stack(
                    (
                        (x3.float() + 0.5 + dx3) * 2.0,
                        (y3.float() + 0.5 + dy3) * 2.0,
                        v3,
                        ((k3.float() + 0.5 + dz3) * SLAB_MM_V2).clamp(0.0, 100.0),
                    ),
                    dim=1,
                )
            )

    if not c_list:
        return np.zeros((0, 4), dtype=np.float32)

    all_c = torch.cat(c_list, dim=0)
    top_pool = all_c[all_c[:, 2].argsort(descending=True, stable=True)[: min(len(all_c), 1250)]]

    # Fine-voxel 3D Cylinder NMS: merge duplicates within `d_xy <= 1.75 px AND |dz| <= 7.5 mm`
    d_xy = torch.cdist(top_pool[:, :2], top_pool[:, :2])
    d_z = (top_pool[:, 3:4] - top_pool[:, 3:4].T).abs()
    dup_upper = torch.triu((d_xy <= 1.75) & (d_z <= 7.5), diagonal=1)
    g_nms = top_pool[~dup_upper.any(dim=0)][:900]

    # 20-Slab Physical 1D Axial-Peak Sidelobe Gate (`+axial_gate`)
    if use_axial_gate and len(g_nms) > 1 and raw_vol_s2 is not None:
        raw_20 = F.max_pool2d(raw_vol_s2[0, 0].float()[:, None], 3, 1, 1)[:, 0]  # (20, H2, W2)
        if prop_vol_s2 is not None:
            prop_20 = F.max_pool2d(prop_vol_s2[0, 1].float()[:, None], 3, 1, 1)[:, 0]
            phys_e = prop_20 + 0.45 * raw_20
        else:
            phys_e = 0.45 * raw_20
        phys_1d_max = (
            F.max_pool1d(phys_e.permute(1, 2, 0).reshape(-1, 1, NUM_SLABS_V2), kernel_size=3, stride=1, padding=1)
            .reshape(h2, w2, NUM_SLABS_V2)
            .permute(2, 0, 1)
        )
        ix2 = (g_nms[:, 0] / 2.0).long().clamp(0, w2 - 1)
        iy2 = (g_nms[:, 1] / 2.0).long().clamp(0, h2 - 1)
        ik = (g_nms[:, 3] / SLAB_MM_V2).long().clamp(0, NUM_SLABS_V2 - 1)

        d_xy_nms = torch.cdist(g_nms[:, :2], g_nms[:, :2])
        los_upper = torch.triu(d_xy_nms <= 2.8, diagonal=1)
        has_los = los_upper.any(dim=0)
        anc = los_upper.float().argmax(dim=0)

        s_rat = (g_nms[:, 2] / g_nms[anc, 2].clamp_min(1e-6)).clamp(0.0, 1.0)
        c_phys = phys_e[ik, iy2, ix2]
        a_phys = phys_e[ik[anc], iy2[anc], ix2[anc]]
        p_rat = (c_phys / a_phys.clamp_min(1e-4)).clamp(0.0, 1.5)
        is_p_peak = c_phys >= 0.95 * phys_1d_max[ik, iy2, ix2]

        credible_dual = (s_rat >= 0.48) & (is_p_peak | (p_rat >= 0.50))
        sidelobe = has_los & (~credible_dual)
        g_nms = g_nms.clone()
        g_nms[:, 2] = torch.where(sidelobe, g_nms[:, 2] * 0.10 * s_rat * p_rat.clamp(0.05, 1.0), g_nms[:, 2])
        g_nms = g_nms[g_nms[:, 2].argsort(descending=True, stable=True)]

    return g_nms[:limit].cpu().numpy()
