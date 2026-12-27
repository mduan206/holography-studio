"""Center-only T0–T4 models and calibrated full-frame training inputs."""

from functools import lru_cache
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "depth reconstruction"))
from pod_attention_inference import RIM, read_gray, relative_signal
from pod_temporal import CoarseNet, block, conv, features, spatial_features


class LocalAttention(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.projection = nn.Linear(width, width)
        self.relative_bias = nn.Parameter(torch.zeros(4, 225))
        coords = torch.cartesian_prod(torch.arange(8), torch.arange(8))
        delta = coords[:, None] - coords[None, :] + 7
        self.register_buffer("relative_index", delta[..., 0] * 15 + delta[..., 1], persistent=False)

    def forward(self, x):
        batch, channels, height, width = x.shape
        windows = x.permute(0, 2, 3, 1).reshape(batch, height // 8, 8, width // 8, 8, channels)
        tokens = windows.permute(0, 1, 3, 2, 4, 5).reshape(-1, 64, channels)
        qkv = self.qkv(self.norm(tokens)).reshape(-1, 64, 3, 4, channels // 4)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
        bias = self.relative_bias[:, self.relative_index].to(q.dtype)
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        windows = self.projection(attended.transpose(1, 2).reshape_as(tokens)) + tokens
        return windows.reshape(batch, height // 8, width // 8, 8, 8, channels).permute(
            0, 5, 1, 3, 2, 4).reshape_as(x)


class CenterNet(CoarseNet):
    def __init__(self, variant):
        channels = 24 if variant == "T0" else 26
        super().__init__(channels)
        self.multi = variant in ("T2", "T3", "T4")
        self.dual = variant in ("T3", "T4")
        self.head = self.center_head(48, 2)
        if self.multi:
            self.high2 = nn.Sequential(nn.PixelUnshuffle(2), conv(channels * 4, 24, 1))
            self.merge2 = nn.Sequential(conv(72, 32, 1), block(32))
            self.head2 = self.center_head(32, 2)
            self.head8 = self.center_head(64, 2)
        if self.dual:
            self.temporal = nn.Sequential(nn.PixelUnshuffle(8), conv(22 * 64, 64, 1))
            self.fusion = conv(128, 64, 1)
            self.mix = LocalAttention() if variant == "T4" else block(64)

    @staticmethod
    def center_head(width, branches):
        # Initialize sparse objectness independently of offset channels.
        head = nn.Conv2d(width, 3 * branches, 1)
        with torch.no_grad():
            head.bias[:branches].fill_(-3.5)
        return head

    def forward(self, image):
        raw = image[:, :26] if self.dual else image
        high = self.stem(raw)
        high = self.high(high) + high
        mid = self.down1(high)
        mid = self.mid(mid) + mid
        if self.dual:
            # Last channel indicates whether temporal inputs are available.
            side = image[:, 26:]
            available = side[:, -1:, ::8, ::8]
            delta = self.fusion(torch.cat((mid, self.temporal(side)), dim=1))
            mid = mid + self.mix(delta) * available
        low = self.down2(mid)
        low = self.low(low) + low
        mid = self.mid_merge(torch.cat((mid, F.interpolate(low, size=mid.shape[-2:], mode="nearest")), 1))
        high = self.high_merge(torch.cat((high, F.interpolate(mid, size=high.shape[-2:], mode="nearest")), 1))
        heads = {4: self.head(high).unflatten(1, (3, 2))}
        if self.multi:
            small = self.high2(raw)
            small = self.merge2(torch.cat((small, F.interpolate(high, size=small.shape[-2:], mode="nearest")), 1))
            heads.update({2: self.head2(small).unflatten(1, (3, 2)), 8: self.head8(mid).unflatten(1, (3, 2))})
        return heads


@lru_cache(maxsize=4)
def angular_kernel(height, width, pitch_um, wavelength_nm, device):
    fy = torch.fft.fftfreq(height, d=pitch_um * 1e-6, device=device, dtype=torch.float64)
    fx = torch.fft.fftfreq(width, d=pitch_um * 1e-6, device=device, dtype=torch.float64)
    radial = fy[:, None].square() + fx.square()
    wave = 1 / (wavelength_nm * 1e-9)
    return (-2 * np.pi * 1e-3 * radial / (torch.sqrt((wave * wave - radial).clamp_min(0)) + wave)).float()


def propagation(signal, row, device):
    # Real detector amplitude gives conjugate fields at opposite z and equal intensities.
    image = torch.from_numpy(signal).to(device=device, dtype=torch.float32)
    field = F.pad(image, (RIM, RIM, RIM, RIM))
    spectrum = torch.fft.fft2(field)
    phase = angular_kernel(*field.shape, float(row["object_pitch_um"]), float(row["wavelength_nm"]), device)
    outputs = []
    for start in range(0, 40, 4):
        z = (torch.arange(start, start + 4, device=device) + .5) * 2.5
        kernel = torch.polar(torch.ones_like(phase), z[:, None, None] * phase)
        amplitude = torch.fft.ifft2(spectrum * kernel)[:, RIM:-RIM, RIM:-RIM]
        # A unit-amplitude reference is implicit in the zero-padded perturbation.
        contrast = 1 - (amplitude + 1).abs().square()
        peak, index = contrast.max(dim=0)
        outputs.extend((peak.clamp(-3, 3), index.float() / 3 - .5))
    return torch.stack(outputs).to(torch.float16)


@lru_cache(maxsize=2)
def temporal_basis(path):
    with np.load(path) as state:
        support = state["valid"].mean(axis=0, dtype=np.float32)
        return state["mean"], state["modes"], state["phi"], support


@lru_cache(maxsize=16)
def hard_mask(path):
    return read_gray(path) > 0


def temporal_features(gray, row, device, ica):
    mean, modes, phi, common = temporal_basis(row["window"])
    substrate = hard_mask(row["source_mask"])
    # Fit the current composite to real-neighbor modes. Neither labels nor the released
    # synthesis background or its fitted per-frame coefficients enter the estimator.
    gray_gpu = torch.from_numpy(gray).to(device=device, dtype=torch.float32)
    prototype = torch.from_numpy(mean).to(device=device, dtype=torch.float32)
    field = torch.from_numpy(modes).to(device=device, dtype=torch.float32).reshape(len(modes), *gray.shape)
    spatial_support = np.clip(common.reshape(gray.shape), 0, 1)
    valid = torch.from_numpy((spatial_support >= .35) & ~substrate).to(device) & (gray_gpu < 249) & (gray_gpu > 5)
    y = (gray_gpu - prototype)[::4, ::4].reshape(-1)
    matrix = field[:, ::4, ::4].flatten(1).T.contiguous()
    matrix = torch.cat((torch.ones_like(matrix[:, :1]), matrix), dim=1)
    scale = matrix.square().sum(0).sqrt().clamp_min(1e-8)
    design = matrix / scale
    chosen = valid[::4, ::4].flatten()
    if int(chosen.sum()) < 1000:
        return torch.zeros((22, *gray.shape), device=device, dtype=torch.float16)
    residual = y
    identity = torch.eye(design.shape[1], device=device) * 1e-5
    for _ in range(3):
        sigma = residual[chosen].abs().median().clamp_min(.5) * 1.4826
        weights = (1 - (residual / (4.685 * sigma)).square()).clamp_min(0).square() * chosen
        beta = torch.linalg.solve(design.T @ (weights[:, None] * design) + identity, design.T @ (weights * y))
        residual = y - design @ beta
    beta = beta / scale
    background = prototype + beta[0] + (field * beta[1:, None, None]).sum(0)
    if ica and phi.size == gray.size and row["ica_component"]:
        mode = torch.from_numpy(phi.reshape(gray.shape)).to(device=device, dtype=torch.float32)
        mode_sample = mode[::4, ::4].flatten()
        amplitude = (residual * mode_sample * weights).sum() / (mode_sample.square() * weights).sum().clamp_min(1e-8)
        background = background + float(row["background_alpha"]) * amplitude * mode
    background = background.clamp(8, 250).cpu().numpy()
    background[substrate] = gray[substrate]
    residual = relative_signal(gray, background)
    # Reliability combines time-window support and the local model misfit, on a broad scale.
    fit_error = cv2.GaussianBlur(np.minimum(np.abs(gray - background), 50), (0, 0), 5)
    reliability = spatial_support / (1 + (fit_error / 24) ** 2)
    reliability[substrate] = 0
    feature_block = propagation(-residual * .275, row, device)
    tensors = torch.from_numpy(np.stack((reliability, np.ones_like(reliability)))).to(device=device, dtype=torch.float16)
    return torch.cat((feature_block, tensors))


def frame_features(gray, row, variant, device, *, drop=False, confidence=1., ica=True):
    if variant == "T0":
        old = spatial_features(gray, row["optical_group"], device, lambda: None)
        return torch.from_numpy(old).to(device)
    base = features(gray)
    optic = np.array([np.log2(float(row["magnification_used"]) / 2),
                      np.log2(float(row["object_pitch_um"]) / 10),
                      (float(row["wavelength_nm"]) - 532) / 100], np.float32)
    optic = np.broadcast_to(optic[:, None, None], (3, *gray.shape))
    contrast = np.sqrt(np.clip(1 - base[1] / 4, .03, 4)) - 1
    raw = torch.from_numpy(np.concatenate((base, optic)).astype(np.float16)).to(device)
    raw = torch.cat((raw, propagation(contrast, row, device)))
    if variant in ("T3", "T4"):
        side = (torch.zeros((22, *gray.shape), dtype=torch.float16, device=device) if drop else
                temporal_features(gray, row, device, ica))
        side[-2].mul_(confidence)
        raw = torch.cat((raw, side))
    return raw
