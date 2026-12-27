"""数字全息图的背景校正、角谱传播、自动对焦与颗粒结果输出。

本模块是 holography 数据处理的数值核心。界面层使用 nm、um、mm 等便于实验
配置的单位；进入传播公式后统一换算为 SI 单位。GPU 模式下，适合并行计算的
数组操作尽量保留在显存中，仅在图片保存、PIL 绘图或公开 NumPy 返回值需要时
传回主机内存。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from queue import Queue
from threading import Thread
from typing import Callable, Iterable, Iterator, Sequence
import csv
import json
import math
import os
import sys

# Shared modules are included in this standalone package.
from workspace_gpu import (
    GPU_MEMORY_LIMIT_BYTES, GPU_RUNTIME_RESERVE_BYTES,
    GPU_FFT_PLAN_CACHE_LIMIT_BYTES, GPU_ARRAY_MEMORY_LIMIT_BYTES,
    configure_cupy,
)

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    from scipy import fft as scipy_fft
    from scipy import ndimage as scipy_ndimage
except ImportError:  # Keep the NumPy-only installation usable.
    scipy_fft = None
    scipy_ndimage = None

try:
    import cupy as cp
except ImportError:  # GPU support is an optional, CUDA-specific installation.
    cp = None


# ============================ 全局常量与后端适配 ============================
# 目的：集中定义输入格式、GPU 显存硬上限及 NumPy/CuPy 之间的安全转换。
# 5090 D v2：22 GiB 预算中预留 1.5 GiB 给运行时，256 MiB 给 FFT，
# 混合 YOLO 流程由 workspace_gpu 进一步拆分额度。分层批处理还会在
# 数组池内留出一小块瞬时工作区，避免恰好顶到上限时 FFT 失败。
IMAGE_SUFFIXES = {".bmp", ".png", ".tif", ".tiff", ".jpg", ".jpeg"}
GPU_BATCH_HEADROOM_BYTES = 128 * 1024**2
_GPU_PROBE_CACHE: dict[int, tuple[bool, str | None, str | None]] = {}


def list_cuda_devices() -> list[tuple[int, str]]:
    """List CUDA ordinals, which are independent of Windows display numbering."""

    if cp is None:
        return []
    devices = []
    for index in range(int(cp.cuda.runtime.getDeviceCount())):
        properties = cp.cuda.runtime.getDeviceProperties(index)
        name = properties.get("name", properties.get(b"name", "CUDA GPU"))
        devices.append((index, name.decode(errors="replace") if isinstance(name, bytes) else str(name)))
    return devices


def _array_module(array: object):
    """判断数组所在后端；只检查类型，不触发 CPU/GPU 间的隐式复制。"""

    if cp is not None and isinstance(array, cp.ndarray):
        return cp
    return np


def _as_host(array: object) -> np.ndarray:
    """把 GPU 数组显式传回主机；NumPy 输入直接复用，避免无意义复制。"""

    return cp.asnumpy(array) if cp is not None and isinstance(array, cp.ndarray) else np.asarray(array)


def _as_float(value: object) -> float:
    """只取回一个 NumPy/CuPy 标量，避免为了一个评分复制整幅图像。"""

    return float(value.item()) if hasattr(value, "item") else float(value)



