"""Scientific single-plane phase export; independent of preview rendering.

Exporting an angle does not recover a missing measured phase. The provenance
contract explicitly distinguishes numerical reconstruction from metrology.
"""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from .cancellation import cancel_requested, check_cancelled
from .config import ReconstructionConfig
from ._phase_unwrap import UnwrapConfig, unwrap_phase_2d
from ._phase_unwrap.solver import ComputationCancelled
from .output import render_phase_preview, save_phase_preview


UNWRAP_ARRAY = "unwrapped_phase_rad.npy"
UNWRAP_DISPLAY = "unwrapped_phase_display.png"
UNWRAP_METADATA = "unwrap_metadata.json"


def save_phase_bundle(
    directory: str | Path,
    field: np.ndarray,
    z_mm: float,
    config: ReconstructionConfig,
    *,
    source_path: str,
    dust_corrected: bool = False,
    dust_multiplane_calibration: bool = False,
    background_reference_supplied: bool = False,
    dark_correction_applied: bool = False,
    sample_complex_field_supplied: bool = False,
    off_axis_demodulation: dict | None = None,
    vibration_background: dict | None = None,
    preview_path: Path | None = None,
) -> dict[str, str]:
    """Save an already-cropped carrier-free complex plane as float32 radians.

    The mask excludes nonfinite/low-amplitude and user-specified border pixels.
    It is a numerical quality mask, NOT a calibrated phase uncertainty estimate.
    Invalid phase is NaN so the existing unwrap tool excludes it even without
    manually loading the separate mask. No spatial zero-level is subtracted.
    """
    config.validate()
    data = np.asarray(field)
    if data.ndim != 2 or not np.iscomplexobj(data):
        raise ValueError("Phase export requires a 2-D complex field, not a preview image")
    if not np.isfinite(z_mm):
        raise ValueError("Phase export distance must be finite")
    amplitude = np.abs(data).astype(np.float32)
    finite = np.isfinite(data.real) & np.isfinite(data.imag) & np.isfinite(amplitude)
    positive = amplitude[finite & (amplitude > 0)]
    scale = float(np.median(positive)) if positive.size else 0.0
    threshold = max(float(config.phase_amplitude_floor),
                    scale * float(config.phase_min_amplitude_ratio))
    valid = finite & (amplitude > threshold)
    border = int(config.phase_mask_border_px)
    if border:
        valid[:border, :] = False
        valid[-border:, :] = False
        valid[:, :border] = False
        valid[:, -border:] = False
    phase = np.full(data.shape, np.nan, dtype=np.float32)
    phase[valid] = np.angle(data[valid]).astype(np.float32)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    # A new wrapped bundle invalidates any products from an earlier run.
    for name in (UNWRAP_METADATA, UNWRAP_ARRAY, UNWRAP_DISPLAY):
        (directory / name).unlink(missing_ok=True)
    paths = {
        "wrapped_phase": "wrapped_phase_rad.npy",
        "amplitude": "amplitude.npy",
        "valid_mask": "valid_mask.npy",
        "metadata": "phase_metadata.json",
    }
    np.save(directory / paths["wrapped_phase"], phase, allow_pickle=False)
    np.save(directory / paths["amplitude"], amplitude, allow_pickle=False)
    np.save(directory / paths["valid_mask"], valid.astype(np.uint8), allow_pickle=False)
    metadata = {
        "schema": "holography.single_plane_wrapped_phase.v1",
        "algorithm_version": config.algorithm_version,
        "source_path": str(Path(source_path).resolve()),
        "files": paths,
        "shape_yx": list(data.shape),
        "phase_units": "radian",
        "phase_dtype": "float32",
        "phase_range": "[-pi, pi] on valid pixels; NaN elsewhere",
        "phase_convention": "angle of carrier-free complex envelope; exp(+i*kz*z) uniform carrier omitted",
        "reference_phase": "no measured sample-reference phase subtraction; no per-image phase zeroing",
        "z_mm": float(z_mm),
        "z_definition": "signed numerical propagation displacement from input sensor plane",
        "vacuum_wavelength_nm": float(config.wavelength_nm),
        "propagation_refractive_index": float(config.refractive_index),
        "grid_pitch_um": float(config.pixel_size_um),
        "camera_pixel_size_um": float(config.camera_pixel_size_um),
        "optical_magnification": float(config.optical_magnification),
        "axes": "array[row, column]; row increases downward; same grid as cropped reconstruction",
        "amplitude_units": "arbitrary reconstruction units, not calibrated optical power",
        "input_field_model": ("off_axis_fourier_sideband" if off_axis_demodulation else
                              "supplied_complex_sensor_field" if sample_complex_field_supplied else
                              "sqrt_intensity_zero_initial_phase_then_regularized_dust_correction"
                              if dust_corrected else "sqrt_corrected_intensity_zero_initial_phase"),
        "sample_complex_field_supplied": sample_complex_field_supplied,
        "dust_correction_is_zero_phase_approximation": bool(dust_corrected and not sample_complex_field_supplied),
        "sample_phase_retrieval_performed": False,
        "dust_multiplane_calibration": bool(dust_multiplane_calibration),
        "quantitative_opd_validated": False,
        "valid_pixel_count": int(valid.sum()),
        "unwrap_ready": bool(valid.sum() >= 2 and min(data.shape) >= 2),
        "mask": {
            "nonzero_means": "valid",
            "method": "finite complex field, amplitude floor, computational border exclusion",
            "amplitude_threshold": threshold,
            "relative_threshold": float(config.phase_min_amplitude_ratio),
            "absolute_threshold": float(config.phase_amplitude_floor),
            "border_px": border,
            "is_calibrated_uncertainty": False,
            "does_not_certify": "absence of twin images, sensor saturation, phase aliasing or multiple scattering",
        },
        "unwrap_input_mode": "radian (auto also accepts float32 radians)",
        "preview_mapping_applied": False,
        "annotations_applied": False,
        "preprocessing": {
            "background_reference_supplied": bool(background_reference_supplied),
            "dark_correction_applied": bool(dark_correction_applied),
            "camera_response_linearization_applied": False,
            "background_correction_mode": config.correction_mode,
            "background_strength": config.background_strength,
            "dust_correction": bool(dust_corrected),
            "apodization_alpha": config.apodization_alpha,
            "padding_factor": config.padding_factor,
            "angular_spectrum_bandlimit": config.angular_spectrum_bandlimit,
            "boundary_reference_field": "1+0j; Tukey taper applied to field-1",
        },
        "limitations": [
            "Unwrapping removes 2*pi discontinuities; it does not retrieve the missing sensor phase.",
            "Do not interpret this result directly as gas refractive index, temperature or particle height.",
            "Disconnected valid regions require independent reference/branch alignment.",
            "Phase sampling and propagation artifacts require experimental validation.",
        ],
    }
    if vibration_background is not None:
        metadata["preprocessing"]["vibration_background"] = vibration_background
    if off_axis_demodulation is not None:
        metadata["off_axis_demodulation"] = off_axis_demodulation
        metadata["reference_phase"] = (
            "complex division by a demodulated blank hologram at the sensor plane"
            if background_reference_supplied else "global phase of the central sensor patch set to zero"
        )
        metadata["preprocessing"]["background_correction_mode"] = off_axis_demodulation["reference_mode"]
        metadata["preprocessing"]["background_strength"] = None
        if config.off_axis_edge_pad_px:
            metadata["preprocessing"]["boundary_reference_field"] = "local smooth complex field; edge continuation faded outside sensor"
            metadata["preprocessing"]["off_axis_edge_pad_px"] = config.off_axis_edge_pad_px
    (directory / paths["metadata"]).write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    if preview_path is not None:
        save_phase_preview(preview_path, phase, config)
    return {key: str(directory / value) for key, value in paths.items()}


def unwrap_phase_bundle(directory: Path, config: ReconstructionConfig, *, backend: str, progress=None) -> dict:
    """解包裹刚写出的科学弧度和有效区，最后提交可追溯的求解记录。"""

    check_cancelled()
    phase_path = directory / "wrapped_phase_rad.npy"
    mask_path = directory / "valid_mask.npy"
    phase = np.load(phase_path, allow_pickle=False)
    mask = np.load(mask_path, allow_pickle=False).astype(bool)
    if phase.ndim != 2 or phase.dtype != np.float32 or not np.array_equal(mask, np.isfinite(phase)):
        raise ValueError(f"科学相位与有效区不匹配：{directory}")
    valid_count = int(mask.sum())
    record = {
        "input": phase_path.name,
        "mask": mask_path.name,
        "phase_metadata": "phase_metadata.json",
        "units": "radian",
        "shape_yx": list(phase.shape),
        "valid_pixels": valid_count,
        "quantitative_opd_validated": False,
    }
    with TemporaryDirectory(prefix=".unwrap_", dir=directory) as staging:
        pending = Path(staging)
        products = []
        if valid_count < 2 or min(phase.shape) < 2:
            record.update(status="skipped", reason="有效区不足，至少需要两个有效像素和 2×2 的相位数组")
        else:
            solver_config = UnwrapConfig(backend=backend)
            try:
                result = unwrap_phase_2d(
                    phase, mask=mask, config=solver_config, progress=progress, cancelled=cancel_requested
                )
            except ComputationCancelled:
                check_cancelled()
                raise
            check_cancelled()
            delta = result.phase[mask] - phase[mask]
            record.update(
                status="completed", backend=result.backend, config=solver_config.to_dict(),
                iterations=result.iterations, relative_residual=result.relative_residual,
                converged=result.relative_residual <= solver_config.tolerance,
                elapsed_seconds=result.elapsed_seconds, adjusted_pixels=int(np.count_nonzero(np.abs(delta) > np.pi)),
                gpu_budget_source="reconstruction_worker" if result.backend == "gpu" else None,
                input_memory_plan=result.input_memory_plan,
                files={"phase": UNWRAP_ARRAY, "display": UNWRAP_DISPLAY},
            )
            np.save(pending / UNWRAP_ARRAY, result.phase, allow_pickle=False)
            render_phase_preview(result.phase, config).save(pending / UNWRAP_DISPLAY)
            products = [UNWRAP_ARRAY, UNWRAP_DISPLAY]
        (pending / UNWRAP_METADATA).write_text(
            json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
        )
        check_cancelled()
        for name in (*products, UNWRAP_METADATA):
            (pending / name).replace(directory / name)
    return record
