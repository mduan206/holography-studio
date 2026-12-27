"""Validate external binary masks and resolve optional substrate reference frames."""

from pathlib import Path

import numpy as np
from PIL import Image

from holography_core.config import ReconstructionConfig
from holography_core.substrate_reference import build_substrate_reference


def read_binary_mask(path):
    """A valid mask has a zero background and a single positive foreground level."""
    with Image.open(path) as image:
        if image.mode in ("1", "L", "I", "F") or image.mode.startswith("I;16"):
            pixels = np.asarray(image)
        else:
            pixels = np.asarray(image.convert("L"))
    if pixels.size == 0:
        raise ValueError("基底掩膜没有像素。")
    foreground = pixels != 0
    if foreground.all():
        raise ValueError("所选文件没有黑色背景，按掩膜会排除 100% 的画面。原始全息图请用「参考原图分割」。")
    if not foreground.any():
        raise ValueError("所选掩膜全黑。若无需排除基底，请清除文件并选择 off。")
    maximum = pixels.max()
    if not np.isfinite(maximum) or maximum <= 0 or np.any(foreground & (pixels != maximum)):
        raise ValueError("所选文件含多个前景灰度。二值掩膜须为黑底和单一非零值，原始全息图请用「参考原图分割」。")
    return foreground


def validate_mask_options(job):
    file, reference = job.get("substrate_mask_file"), job.get("substrate_reference_file")
    if file and reference:
        raise ValueError("二值掩膜与参考原图只能选择其一。")
    if reference and job["substrate_mode"] == "off":
        raise ValueError("参考原图需要 auto、frame 或 band 分割方式。")
    for path in (file, reference):
        if path and not Path(path).is_file():
            raise FileNotFoundError(f"基底掩膜或参考原图不存在：{path}")


def fixed_substrate(job, pitch_um, *, direction=1):
    file, reference = job.get("substrate_mask_file"), job.get("substrate_reference_file")
    if file:
        return read_binary_mask(file), dict(mode="file", reference_source=file, threshold_uint8=None), None
    if job["substrate_mode"] == "off":
        return None, dict(mode="off", reference_source=None, threshold_uint8=None), None
    source = reference or job["mask_reference"]
    config = ReconstructionConfig(pixel_size_um=pitch_um, wavelength_nm=532.,
                                  z_start_mm=0., z_end_mm=direction*200., z_step_mm=direction*2.,
                                  auto_select_min_abs_z_mm=0., substrate_mask_mode=job["substrate_mode"],
                                  compute_backend="auto", gpu_device=int(job["gpu_device"]), apodization_alpha=0.)
    result = build_substrate_reference(source, config)
    return result.mask, result.metadata(), result
