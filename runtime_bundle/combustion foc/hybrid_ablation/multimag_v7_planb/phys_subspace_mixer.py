"""Plan B (Phase B0): D4-Equivariant Learnable Physics-Subspace Mixer (`PhysSubspaceMixer2D`).

Predicts pixel-wise basis weights `w_k(x,y) in [0, 1]` over zero-training SVD modes
and overall background trust `alpha*(x,y) in [0.05, 1.0]`.
Supports two strictly bounded parameterizations:
  - `nested_rank`    : `1 >= w_1 >= w_2 >= ... >= w_4 >= w_5 >= w_6 >= 0` -> continuous
                       monotone effective POD rank field `K_eff(x,y) = sum_k w_k(x,y)`.
  - `mode_selective` : independent `w_k(x,y) = sigmoid(z_k(x,y))` per mode.
"""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Tuple

import torch
from torch import nn
from torch.nn import functional as F

PLANB_DIR = Path(__file__).resolve().parent
ABL_DIR = PLANB_DIR.parent
V4_DIR = ABL_DIR / "multimag_v4_phys"
DEPTH_DIR = ABL_DIR.parents[1] / "depth reconstruction"
for _p in (str(V4_DIR), str(ABL_DIR), str(DEPTH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from v4_model import _conv2d_gn_silu, _gn  # noqa: E402
from v4_slot_attn import _D4SymDWConv2d  # noqa: E402


class PhysSubspaceMixer2D(nn.Module):
    """Lightweight (~8k params), 0-BN, D4-equivariant, optics-conditioned subspace controller."""

    def __init__(
        self,
        n_modes: int = 6,
        rank_coarse: int = 4,
        hidden: int = 24,
        mode: str = "nested_rank",
    ):
        super().__init__()
        assert mode in ("nested_rank", "mode_selective")
        self.n_modes = int(n_modes)
        self.rank_coarse = int(rank_coarse)
        self.mode = mode
        in_ch = 4 + 4 * self.n_modes

        self.in_proj = _conv2d_gn_silu(in_ch, hidden, kernel=1)
        self.opt_film = nn.Sequential(
            nn.Linear(5, 24),
            nn.SiLU(inplace=True),
            nn.Linear(24, 2 * hidden),
        )
        nn.init.zeros_(self.opt_film[-1].weight)
        nn.init.zeros_(self.opt_film[-1].bias)

        self.dw1 = _D4SymDWConv2d(hidden, padding=1, dilation=1)
        self.dw2 = _D4SymDWConv2d(hidden, padding=2, dilation=2)
        self.norm1 = _gn(hidden)
        self.dw3 = _D4SymDWConv2d(hidden, padding=4, dilation=4)
        self.norm2 = _gn(hidden)
        self.act = nn.SiLU(inplace=True)

        self.mode_head = nn.Conv2d(hidden, self.n_modes, kernel_size=1, bias=True)
        nn.init.zeros_(self.mode_head.weight)
        with torch.no_grad():
            bias_vals = [1.0 if k < self.rank_coarse else -1.5 for k in range(self.n_modes)]
            self.mode_head.bias.copy_(torch.tensor(bias_vals, dtype=torch.float32))

        self.trust_head = nn.Conv2d(hidden, 1, kernel_size=1, bias=True)
        nn.init.zeros_(self.trust_head.weight)
        nn.init.constant_(self.trust_head.bias, 1.5)

    def forward(
        self,
        diag_s2: torch.Tensor,
        optics: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dt = self.in_proj[0].weight.dtype
        h = self.in_proj(diag_s2.to(dtype=dt))
        if optics.ndim == 1:
            optics = optics.unsqueeze(0).expand(h.shape[0], -1)
        gb = self.opt_film(optics.to(device=h.device, dtype=h.dtype))
        gamma, beta = gb.chunk(2, dim=-1)
        h = h * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        h = self.act(self.norm1(self.dw1(h) + self.dw2(h)))
        h = h + self.act(self.norm2(self.dw3(h)))

        raw_m = self.mode_head(h).float().clamp(-8.0, 8.0)
        s = torch.sigmoid(raw_m)
        if self.mode == "nested_rank":
            rc = min(self.rank_coarse, self.n_modes)
            w_c = torch.cumprod(s[:, :rc], dim=1)
            if rc < self.n_modes:
                w_m = w_c[:, -1:] * torch.cumprod(s[:, rc:], dim=1)
                w_s2 = torch.cat((w_c, w_m), dim=1)
            else:
                w_s2 = w_c
        else:
            w_s2 = s

        raw_t = self.trust_head(h).float().clamp(-8.0, 8.0)
        alpha_s2 = 0.05 + 0.95 * torch.sigmoid(raw_t)
        k_eff_s2 = w_s2.sum(dim=1, keepdim=True)
        return w_s2, alpha_s2, k_eff_s2


def synthesize_bg_fullres(
    mu_log: torch.Tensor,
    mode_maps: torch.Tensor,
    w_s2: torch.Tensor,
    alpha_s2: torch.Tensor,
    rel_base: torch.Tensor,
    *,
    eps: float = 12.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiably synthesize full-res `(bg_star, rel_star)` strictly inside SVD convex hull."""
    H, W = mu_log.shape
    w_full = F.interpolate(w_s2, size=(H, W), mode="bilinear", align_corners=False)[0]  # (K, H, W)
    a_full = F.interpolate(alpha_s2, size=(H, W), mode="bilinear", align_corners=False)[0, 0]  # (H, W)
    bg_log = mu_log.float() + (w_full.float() * mode_maps.float()).sum(dim=0)
    bg_star = (torch.exp(bg_log.clamp(-2.0, 6.0)) - eps).clamp(0.0, 255.0)
    rel_star = (a_full.float() * rel_base.float()).clamp(0.05, 1.0)
    return bg_star, rel_star


def occam_subspace_loss(
    w_s2: torch.Tensor,
    *,
    mode_weights: Tuple[float, ...] = (0.2, 0.4, 0.6, 0.8, 1.2, 1.5),
) -> torch.Tensor:
    """Order-weighted L1 simplicity penalty pushing unneeded higher-order modes to 0."""
    K = w_s2.shape[1]
    mw = torch.tensor(mode_weights[:K], device=w_s2.device, dtype=torch.float32).view(1, K, 1, 1)
    return (w_s2.float() * mw).mean()


def charbonnier_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 0.5) -> torch.Tensor:
    diff = pred.float() - target.float()
    return torch.sqrt(diff * diff + eps * eps).mean()


def bidirectional_trust_loss(
    alpha_s2: torch.Tensor,
    stat_risk_s2: torch.Tensor,
    mad_hw: torch.Tensor,
    neff_hw: torch.Tensor,
    *,
    stat_thr: float = 0.50,
    mad_max: float = 10.0,
    clean_sr_max: float = 0.15,
    clean_neff_min: float = 0.70,
    low_target: float = 0.30,
    high_target: float = 0.90,
) -> torch.Tensor:
    """Bidirectional anchor preventing global `alpha*` collapse while suppressing stationary risk."""
    mad_s2 = F.avg_pool2d(mad_hw.float()[None, None], 2)
    neff_s2 = F.avg_pool2d(neff_hw.float()[None, None], 2)
    sr = stat_risk_s2.float()
    a = alpha_s2.float()
    m_stat = (sr > stat_thr) & (mad_s2 < mad_max)
    m_clean = (sr < clean_sr_max) & (neff_s2 > clean_neff_min)
    l_down = (
        (F.relu(a - low_target) * m_stat.float()).sum() / m_stat.float().sum().clamp_min(1.0)
        if int(m_stat.sum().item()) >= 16
        else a.new_zeros(())
    )
    l_up = (
        (F.relu(high_target - a) * m_clean.float()).sum() / m_clean.float().sum().clamp_min(1.0)
        if int(m_clean.sum().item()) >= 64
        else a.new_zeros(())
    )
    return 0.5 * l_down + 0.5 * l_up


__all__ = [
    "PhysSubspaceMixer2D",
    "synthesize_bg_fullres",
    "occam_subspace_loss",
    "charbonnier_loss",
    "bidirectional_trust_loss",
]
