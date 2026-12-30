"""图像发现、读取、背景合成与预处理。"""

from __future__ import annotations

from .cancellation import check_cancelled

from pathlib import Path
from workspace_gpu import fft_call
from typing import Callable, Sequence

from PIL import Image

from .backend import IMAGE_SUFFIXES, _array_module, _as_float, np


# ============================== 图像读取与背景合成 ==============================
# 目的：把文件发现、自然排序、灰度读取和多帧背景合成统一为 float32 数据入口。
# 图像解码属于磁盘/PIL 工作，保留在 CPU；进入数值处理后再一次性上传 GPU。
def find_images(path: str | Path, recursive: bool = False) -> list[Path]:
    """从单个文件或目录收集支持的图片，并按文件名中的数字进行自然排序。"""

    source = Path(path)
    if source.is_file():
        if source.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"不支持的图片格式: {source.suffix}")
        return [source]
    if not source.is_dir():
        raise FileNotFoundError(f"找不到输入路径: {source}")
    iterator = source.rglob("*") if recursive else source.glob("*")
    return sorted(
        (item for item in iterator if item.is_file() and item.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda item: _natural_key(item.name),
    )


def _natural_key(text: str) -> tuple:
    import re

    return tuple(int(token) if token.isdigit() else token.lower() for token in re.split(r"(\d+)", text))


import re

_BIT_DESC_RE = re.compile(r"\b(10|12|14)\s*[-]?\s*bit\b", re.IGNORECASE)


def detect_highbit_full_scale(image: Image.Image, pixels: np.ndarray) -> float:
    """Resolve the true full-scale ceiling for high-bit-depth (`I;16*` / `I` / `F`) grayscale images.

    Priority order ensures frame-to-frame temporal consistency across 10/12/14/16-bit
    recordings (including dark frames) while handling untagged 16-bit containers cleanly:
      1. TIFF tag 258 (`BitsPerSample`) when 8 <= bps < 16 and `max <= (1 << bps) - 1`.
      2. TIFF tag 281 (`MaxSampleValue`) when 255 <= msv <= 65535 and `max <= msv`.
      3. TIFF tag 270 (`ImageDescription`) matching `10bit` / `12bit` / `14bit`.
      4. Use the container scale for unsigned 16-bit images. Their peak is
         scene-dependent; using it to infer effective sensor bit depth flickers
         between scales inside a single sequence.
    """
    pmax = float(pixels.max()) if pixels.size else 0.0
    if pmax <= 0.0:
        return 255.0

    tags = getattr(image, "tag_v2", None)
    if tags is not None:
        bps_raw = tags.get(258)
        if bps_raw is not None:
            try:
                bps = int(bps_raw[0] if isinstance(bps_raw, (tuple, list)) else bps_raw)
                if 8 <= bps < 16:
                    nominal = float((1 << bps) - 1)
                    if pmax <= nominal:
                        return nominal
            except (TypeError, ValueError):
                pass

        msv_raw = tags.get(281)
        if msv_raw is not None:
            try:
                msv = float(msv_raw[0] if isinstance(msv_raw, (tuple, list)) else msv_raw)
                if 255.0 <= msv <= 65535.0 and pmax <= msv:
                    return msv
            except (TypeError, ValueError):
                pass

        desc_raw = tags.get(270)
        if isinstance(desc_raw, (bytes, bytearray)):
            desc_raw = desc_raw.decode("utf-8", errors="ignore")
        if isinstance(desc_raw, str):
            m = _BIT_DESC_RE.search(desc_raw)
            if m:
                nominal = float((1 << int(m.group(1))) - 1)
                if pmax <= nominal:
                    return nominal

    if image.mode.startswith("I;16"):
        return 65535.0
    if pmax <= 255.0:
        return 255.0
    if pmax <= 1023.0:
        return 1023.0
    if pmax <= 4095.0:
        return 4095.0
    if pmax <= 16383.0:
        return 16383.0
    return 65535.0


def normalize_highbit_grayscale(image: Image.Image, path: str | Path = "") -> np.ndarray:
    """Scale `I;16*` / `I` / `F` image into unified `[0.0, 255.0]` float32 radiometric range."""
    pixels = np.asarray(image, dtype=np.float32)
    if pixels.size == 0:
        return pixels
    if not np.isfinite(pixels).all() or float(pixels.min()) < 0.0 or float(pixels.max()) > 65535.0:
        raise ValueError(f"不支持的灰度范围：{path}")
    full_scale = detect_highbit_full_scale(image, pixels)
    if full_scale != 255.0:
        pixels = pixels * (255.0 / full_scale)
    return np.clip(pixels, 0.0, 255.0).astype(np.float32, copy=False)


def load_grayscale(path: str | Path) -> np.ndarray:
    """读取为统一 [0, 255] 尺度的 float32 灰度数组（自动兼容 8/10/12/14/16-bit TIFF）。"""

    with Image.open(path) as image:
        if image.mode in ("I", "F") or image.mode.startswith("I;16"):
            return normalize_highbit_grayscale(image, path)
        array = np.asarray(image)
    if array.ndim == 2:
        return array.astype(np.float32)
    if array.ndim == 3 and array.shape[2] >= 3:
        rgb = array[..., :3].astype(np.float32)
        # Photron 数据通常把同一单色值复制到 RGB 三通道；取算术平均可在通道略有
        # 偏差时避免引入人为的加权颜色响应。
        return rgb.mean(axis=2, dtype=np.float32)
    raise ValueError(f"无法识别图片维度 {array.shape}: {path}")


def build_background(
    paths: Sequence[str | Path],
    method: str = "median",
    progress: Callable[[int, int], None] | None = None,
) -> np.ndarray:
    """从一张或多张已对齐背景帧生成均值或中位数主背景。"""

    check_cancelled()
    if not paths:
        raise ValueError("至少需要一张背景图片")
    if method not in {"median", "mean"}:
        raise ValueError("背景合成方式必须为 median 或 mean")

    first = load_grayscale(paths[0])
    shape = first.shape
    total = len(paths)
    if method == "mean":
        accumulator = first.astype(np.float64)
        if progress:
            progress(1, total)
        for index, path in enumerate(paths[1:], 2):
            check_cancelled()
            frame = load_grayscale(path)
            if frame.shape != shape:
                raise ValueError(f"背景图片尺寸不一致: {path} 为 {frame.shape}, 预期 {shape}")
            accumulator += frame
            if progress:
                progress(index, total)
        return (accumulator / total).astype(np.float32)

    frames = np.empty((total, *shape), dtype=np.float32)
    frames[0] = first
    if progress:
        progress(1, total)
    for index, path in enumerate(paths[1:], 2):
        check_cancelled()
        frame = load_grayscale(path)
        if frame.shape != shape:
            raise ValueError(f"背景图片尺寸不一致: {path} 为 {frame.shape}, 预期 {shape}")
        frames[index - 1] = frame
        if progress:
            progress(index, total)
    return np.median(frames, axis=0).astype(np.float32)


# ============================= 强度预处理与背景校正 =============================
# 目的：消除照明不均、固定图样和暗场偏置，并保证强度在开方前始终为正。
# 函数根据输入数组自动选择 NumPy 或 CuPy，同一实现同时服务 CPU 与 GPU 路径。
def gaussian_lowpass(image: np.ndarray, sigma_px: float) -> np.ndarray:
    """在频域执行高斯低通；无需额外 SciPy，并可直接在 GPU 上完成。"""

    xp = _array_module(image)
    if sigma_px <= 0:
        return image.astype(xp.float32, copy=True)
    return next(gaussian_lowpass_series(image, (sigma_px,)))


def gaussian_lowpass_series(image: np.ndarray, positive_sigmas_px: Sequence[float]):
    """Use one forward FFT for a sequence of Gaussian filters on the same image."""
    xp = _array_module(image)
    height, width = image.shape
    fy = xp.fft.fftfreq(height)
    fx = xp.fft.fftfreq(width)
    radius_sq = fy[:, None] ** 2 + fx[None, :] ** 2
    spectrum = fft_call(xp, "fft2", image)
    for sigma_px in positive_sigmas_px:
        check_cancelled()
        transfer = xp.exp(-2.0 * (np.pi * sigma_px) ** 2 * radius_sq)
        result = fft_call(xp, "ifft2", spectrum * transfer).real
        yield result.astype(xp.float32)


def correct_background(
    hologram: np.ndarray,
    background: np.ndarray | None,
    mode: str = "division",
    strength: float = 1.0,
    background_blur_px: float = 0.0,
    dark: np.ndarray | None = None,
) -> np.ndarray:
    """校正固定图样和照明背景，同时保持图像的归一化平均亮度。

    先在原始计数域扣 dark。division 对扣暗后的全息图/平场做除法；
    subtraction 将 background 视为额外加性背景，在计数域扣除后归一化。
    """

    xp = _array_module(hologram)
    raw = xp.asarray(hologram, dtype=xp.float32)
    if raw.ndim != 2:
        raise ValueError("全息图必须是二维灰度数组")
    dark_array = None if dark is None else xp.asarray(dark, dtype=xp.float32)
    if dark_array is not None:
        if dark_array.shape != raw.shape:
            raise ValueError("暗场与全息图尺寸不一致")
        raw = raw - dark_array
    raw_scale = _as_float(xp.median(raw))
    if raw_scale <= 0:
        raw_scale = _as_float(xp.mean(raw[raw > 0])) if _as_float(xp.any(raw > 0)) else 1.0
    raw_norm = raw / max(raw_scale, np.finfo(np.float32).eps)

    if background is None or mode == "none" or strength == 0:
        corrected = raw_norm
    else:
        bg = xp.asarray(background, dtype=xp.float32)
        if bg.shape != raw.shape:
            raise ValueError(f"全息图尺寸 {raw.shape} 与背景尺寸 {bg.shape} 不一致")
        if dark_array is not None:
            bg = bg - dark_array
        if background_blur_px > 0:
            bg = gaussian_lowpass(bg, background_blur_px)
        bg_scale = _as_float(xp.median(bg))
        if bg_scale <= 0:
            bg_scale = _as_float(xp.mean(bg[bg > 0])) if _as_float(xp.any(bg > 0)) else 1.0
        bg_norm = bg / max(bg_scale, np.finfo(np.float32).eps)

        if mode == "division":
            positive_bg = bg_norm[bg_norm > 0]
            # 下限只用于保护坏点和接近零的像素；它必须明显低于有效暗像素，避免
            # 平场相除时人为抬高背景并产生偏差。
            floor = max(
                _as_float(xp.percentile(positive_bg, 0.1)) * 0.01 if positive_bg.size else 0.0,
                1e-6,
            )
            fully_corrected = raw_norm / xp.maximum(bg_norm, floor)
        elif mode == "subtraction":
            difference = raw - bg
            positive_difference = difference[difference > 0]
            scale = _as_float(xp.median(positive_difference)) if positive_difference.size else 1.0
            fully_corrected = difference / max(scale, np.finfo(np.float32).eps)
        else:
            raise ValueError(f"未知背景校正方式: {mode}")
        corrected = (1.0 - strength) * raw_norm + strength * fully_corrected

    # 强度随后要开平方得到振幅，因此用极低百分位设置正数下限，既避免 NaN，
    # 又不抬高正常暗像素而改变真实条纹对比度。
    positive = corrected[corrected > 0]
    floor = max(_as_float(xp.percentile(positive, 0.01)) if positive.size else 0.0, 1e-6)
    return xp.maximum(corrected, floor).astype(xp.float32)


def tukey_window(length: int, alpha: float) -> np.ndarray:
    """仅用 NumPy 构造一维 Tukey 窗，供二维边缘渐消外积使用。"""

    if alpha <= 0:
        return np.ones(length, dtype=np.float32)
    if alpha >= 1:
        return np.hanning(length).astype(np.float32)
    x = np.linspace(0.0, 1.0, length, dtype=np.float64)
    window = np.ones(length, dtype=np.float64)
    left = x < alpha / 2
    right = x >= 1 - alpha / 2
    window[left] = 0.5 * (1 + np.cos(2 * np.pi / alpha * (x[left] - alpha / 2)))
    window[right] = 0.5 * (1 + np.cos(2 * np.pi / alpha * (x[right] - 1 + alpha / 2)))
    return window.astype(np.float32)



