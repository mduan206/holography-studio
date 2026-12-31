"""Automatic GPU VRAM tiering & OOM-safe batch sizing for heterogeneous NVIDIA GPUs.

Adapts PyTorch cache watermarks and full-frame ASM FFT batch sizes automatically to the
target GPU's physical VRAM:
  - >= 20 GiB (e.g. RTX 5090 / 4090 / 3090 / A5000 / A100): full throughput (24 / 8 / 12 GiB)
  - 14 - 19 GiB (e.g. RTX 5080 / 4080 / 4070 Ti Super 16G): balanced high  (16 / 6 / 40%)
  - 10 - 13 GiB (e.g. RTX 4070 / 3060 12G / 3080 10G):     medium         (12 / 4 / 25%)
  - <=  9 GiB (e.g. RTX 4060 / 3060 Ti / 2080 8G, 6G):     low-VRAM safe  ( 6 / 2 / 0 B)

Optional override: set environment variable `HOLORESNET_GPU_VRAM_GIB` (e.g. `8`, `12`, `16`, `24`)
to test or force a specific VRAM tier on any machine.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Dict

import torch


@dataclass(frozen=True)
class GpuVramProfile:
    device_index: int
    device_name: str
    total_bytes: int
    total_gib: float
    tier: str
    pytorch_cache_watermark_bytes: int
    asm_intensity_batch_size: int
    complex_asm_batch_size: int
    crop_batch_sizes: tuple[int, int, int]  # (<=192px, 256px, 512px)


_PROFILE_CACHE: Dict[tuple[int, str], GpuVramProfile] = {}


def _resolve_device_index(device: torch.device | int | None) -> int:
    if device is None:
        return torch.cuda.current_device() if torch.cuda.is_available() else 0
    if isinstance(device, int):
        return max(0, int(device))
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return -1
        return int(device.index) if device.index is not None else (
            torch.cuda.current_device() if torch.cuda.is_available() else 0
        )
    return 0


def build_profile_for_vram(
    total_bytes: int,
    *,
    device_index: int = 0,
    device_name: str = "CUDA GPU",
) -> GpuVramProfile:
    total_gib = float(total_bytes) / float(1024 ** 3)
    if total_gib >= 20.0:
        return GpuVramProfile(
            device_index=device_index,
            device_name=device_name,
            total_bytes=total_bytes,
            total_gib=round(total_gib, 2),
            tier="high_24g_plus",
            pytorch_cache_watermark_bytes=12 * 1024 * 1024 * 1024,
            asm_intensity_batch_size=24,
            complex_asm_batch_size=8,
            crop_batch_sizes=(384, 192, 96),
        )
    if total_gib >= 14.0:
        return GpuVramProfile(
            device_index=device_index,
            device_name=device_name,
            total_bytes=total_bytes,
            total_gib=round(total_gib, 2),
            tier="mid_high_16g",
            pytorch_cache_watermark_bytes=int(total_bytes * 0.40),
            asm_intensity_batch_size=16,
            complex_asm_batch_size=6,
            crop_batch_sizes=(384, 192, 96),
        )
    if total_gib >= 10.0:
        return GpuVramProfile(
            device_index=device_index,
            device_name=device_name,
            total_bytes=total_bytes,
            total_gib=round(total_gib, 2),
            tier="mid_12g",
            pytorch_cache_watermark_bytes=int(total_bytes * 0.25),
            asm_intensity_batch_size=12,
            complex_asm_batch_size=4,
            crop_batch_sizes=(256, 128, 64),
        )
    return GpuVramProfile(
        device_index=device_index,
        device_name=device_name,
        total_bytes=total_bytes,
        total_gib=round(total_gib, 2),
        tier="low_8g",
        pytorch_cache_watermark_bytes=0,
        asm_intensity_batch_size=6,
        complex_asm_batch_size=2,
        crop_batch_sizes=(128, 64, 32),
    )


def get_gpu_vram_profile(device: torch.device | int | None = None) -> GpuVramProfile:
    """Return cached VRAM profile for `device`, respecting optional `HOLORESNET_GPU_VRAM_GIB`."""
    override = os.environ.get("HOLORESNET_GPU_VRAM_GIB", "").strip()
    dev_idx = _resolve_device_index(device)
    cache_key = (dev_idx, override)
    cached = _PROFILE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    if dev_idx < 0 or not torch.cuda.is_available():
        prof = build_profile_for_vram(8 * 1024 ** 3, device_index=-1, device_name="CPU")
        _PROFILE_CACHE[cache_key] = prof
        return prof

    props = torch.cuda.get_device_properties(dev_idx)
    total_bytes = int(props.total_memory)
    dev_name = str(props.name)
    if override:
        try:
            ov_gib = float(override)
            if ov_gib > 0:
                total_bytes = int(round(ov_gib * (1024 ** 3)))
                dev_name = f"{dev_name} [override={ov_gib:g}GiB]"
        except ValueError:
            pass

    prof = build_profile_for_vram(total_bytes, device_index=dev_idx, device_name=dev_name)
    _PROFILE_CACHE[cache_key] = prof
    return prof


def release_gpu_memory_pools(device: torch.device | int | None = None) -> None:
    """Release both PyTorch and CuPy cached VRAM pools safely (used on OOM retry / low-VRAM handoff)."""
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
    try:
        import cupy as cp

        dev_idx = _resolve_device_index(device)
        if dev_idx >= 0:
            with cp.cuda.Device(dev_idx):
                cp.get_default_memory_pool().free_all_blocks()
                cp.get_default_pinned_memory_pool().free_all_blocks()
        else:
            cp.get_default_memory_pool().free_all_blocks()
    except Exception:
        pass
