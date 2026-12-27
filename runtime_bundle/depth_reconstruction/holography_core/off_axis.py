"""Recover a sensor-plane complex field from an off-axis hologram."""

from __future__ import annotations

import math

from workspace_gpu import fft_call

from .backend import _array_module, _as_float, _as_host, np, scipy_fft
from .cancellation import check_cancelled
from .config import ReconstructionConfig
from .images import tukey_window


def _fft(data, name, workers):
    xp = _array_module(data)
    if xp is not np:
        return fft_call(xp, name, data)
    if scipy_fft is not None:
        return getattr(scipy_fft, name)(data, workers=workers)
    return getattr(np.fft, name)(data).astype(np.complex64)


def _carrier(image, workers):
    """Locate a prominent carrier peak, independently of the Fourier crop."""

    xp = _array_module(image)
    height, width = image.shape
    tapered = image * xp.asarray(np.hanning(height), dtype=xp.float32)[:, None]
    tapered *= xp.asarray(np.hanning(width), dtype=xp.float32)[None, :]
    magnitude = xp.abs(_fft(tapered, "fft2", workers))
    del tapered
    dc = abs(_as_float(magnitude[0, 0]))
    fy = xp.fft.fftfreq(height).astype(xp.float32)[:, None]
    fx = xp.fft.fftfreq(width).astype(xp.float32)[None, :]
    # Frequencies adjacent to the central image band or to Nyquist are unsafe
    # for blind selection. A known carrier there can be entered manually.
    min_radius = max(0.006, 4.0 / min(image.shape))
    magnitude[(fy**2 + fx**2 < min_radius**2) | (xp.abs(fy) > 0.47) | (xp.abs(fx) > 0.47)] = 0
    iy, ix = np.unravel_index(int(_as_float(magnitude.argmax())), image.shape)
    peak = _as_float(magnitude[iy, ix])
    hy, hx = np.mgrid[-12:13, -12:13]
    neighborhood = _as_host(magnitude[(iy + hy) % height, (ix + hx) % width])
    halo = neighborhood[(hy**2 + hx**2 >= 25) & (hy**2 + hx**2 <= 144)]
    prominence = peak / max(float(np.percentile(halo, 90)), 1e-12)
    dc_ratio = peak / max(dc, 1e-12)
    if peak <= 0 or dc_ratio < 0.005 or prominence < 5:
        raise ValueError("未找到清晰离轴旁带。请检查频谱或手动填写载波 fx、fy（周期/像素）。")

    # Fit the log-magnitude maximum locally to reduce the residual phase ramp.
    def vertex(samples):
        a, b, c = np.log(np.maximum(samples, 1e-12))
        return float(np.clip(0.5 * (a - c) / (a - 2 * b + c), -0.5, 0.5)) if a + c < 2 * b else 0.0

    fx = (ix if ix < (width + 1) // 2 else ix - width) + vertex(neighborhood[12, 11:14])
    fy = (iy if iy < (height + 1) // 2 else iy - height) + vertex(neighborhood[11:14, 12])
    fx, fy = fx / width, fy / height
    # A dominant-axis sign is stable even when the smaller component crosses zero.
    if (fy if abs(fy) >= abs(fx) else fx) < 0:
        fx, fy = -fx, -fy
    return (fx, fy), {"peak_to_dc": dc_ratio, "peak_to_local_background": prominence}


def _extract(image, carrier, radius, workers):
    """Window one sideband, shift it to DC and remove its fractional-bin offset."""

    xp = _array_module(image)
    height, width = image.shape
    fx, fy = carrier
    bx, by = round(fx * width), round(fy * height)
    dx = xp.arange(-math.ceil(radius * width) - 1, math.ceil(radius * width) + 2)
    dy = xp.arange(-math.ceil(radius * height) - 1, math.ceil(radius * height) + 2)
    distance = xp.sqrt(((dx / width + bx / width - fx)**2)[None, :]
                       + ((dy / height + by / height - fy)**2)[:, None]) / radius
    # Flat through 80% of the radius, then a raised-cosine roll-off.
    weight = (0.5 * (1 + xp.cos(xp.pi * xp.clip((distance - 0.8) / 0.2, 0, 1)))).astype(xp.float32)
    spectrum = _fft(image, "fft2", workers)
    patch = spectrum[(dy[:, None] + by) % height, (dx[None, :] + bx) % width].copy()
    del spectrum
    baseband = xp.zeros(image.shape, dtype=xp.complex64)
    baseband[dy[:, None] % height, dx[None, :] % width] = patch * weight
    field = _fft(baseband, "ifft2", workers)
    del baseband
    for frequency, axis in ((fx - bx / width, 1), (fy - by / height, 0)):
        phase = -2j * xp.pi * frequency * xp.arange(image.shape[axis], dtype=xp.float32)
        ramp = xp.exp(phase).astype(xp.complex64)
        field *= ramp[None, :] if axis == 1 else ramp[:, None]
    return field


def demodulate_off_axis(image, config: ReconstructionConfig, *, background=None, dark=None, workers=1):
    """Return relative complex amplitude on the original pixel grid and diagnostics."""

    xp = _array_module(image)
    image = xp.asarray(image, dtype=xp.float32)
    if image.ndim != 2 or min(image.shape) < 16:
        raise ValueError("离轴解调需要至少 16×16 的二维全息图。")
    if dark is not None:
        dark = xp.asarray(dark, dtype=xp.float32)
        if dark.shape != image.shape:
            raise ValueError(f"暗场尺寸 {dark.shape} 与全息图 {image.shape} 不一致。")
        image = image - dark

    check_cancelled()
    if config.off_axis_carrier_xy is None:
        carrier, diagnostics = _carrier(image, workers)
    else:
        carrier, diagnostics = config.off_axis_carrier_xy, {}
    if config.off_axis_sideband == "negative":
        carrier = tuple(-frequency for frequency in carrier)
    separation = math.hypot(*carrier)
    limit = min(0.5 * separation, 0.5 - max(map(abs, carrier)))
    radius = config.off_axis_radius_cpp or 0.9 * limit
    if radius >= limit or radius * min(image.shape) < 2:
        raise ValueError(f"离轴旁带半径 {radius:.6g} 周期/像素不可用，需要至少 2 个频谱像素，"
                         f"且小于 {limit:.6g} 周期/像素以远离零级、谐波和 Nyquist 边缘。")
    field = _extract(image, carrier, radius, workers)

    if background is not None:
        check_cancelled()
        reference = xp.asarray(background, dtype=xp.float32)
        if reference.shape != image.shape:
            raise ValueError(f"离轴参考图尺寸 {reference.shape} 与全息图 {image.shape} 不一致。")
        if dark is not None:
            reference = reference - dark
        measured, _ = _carrier(reference, workers)
        if sum(a * b for a, b in zip(measured, carrier)) < 0:
            measured = tuple(-frequency for frequency in measured)
        drift_bins = math.hypot((measured[0] - carrier[0]) * image.shape[1],
                                (measured[1] - carrier[1]) * image.shape[0])
        if drift_bins > 2:
            raise ValueError(f"参考图与全息图的载波相差 {drift_bins:.1f} 个频谱像素，"
                             "请使用同一光路下拍摄的无样品干涉参考图。")
        reference_field = _extract(reference, carrier, radius, workers)
        power = xp.abs(reference_field)**2
        floor = max(_as_float(xp.median(power[::8, ::8])) * 0.01, 1e-12)
        diagnostics["reference_low_amplitude_fraction"] = _as_float(xp.mean(power < floor))
        diagnostics["reference_carrier_difference_bins"] = drift_bins
        field *= xp.conj(reference_field)
        field /= xp.maximum(power, floor)
    else:
        scale = _as_float(xp.median(xp.abs(field[::8, ::8])))
        if not math.isfinite(scale) or scale <= np.finfo(np.float32).eps:
            raise ValueError("离轴旁带没有可用信号，请检查载波和滤波半径。")
        height, width = field.shape
        center = field[height // 2 - 8:height // 2 + 8, width // 2 - 8:width // 2 + 8]
        phase = _as_float(xp.angle(xp.mean(center)))
        field *= complex(math.cos(phase), -math.sin(phase)) / scale

    diagnostics.update({
        "carrier_source": "automatic" if config.off_axis_carrier_xy is None else "manual",
        "sideband": config.off_axis_sideband,
        "carrier_xy_cpp": list(carrier),
        "fringe_period_px": 1.0 / separation,
        "radius_cpp": radius,
        "radius_xy_bins": [radius * image.shape[1], radius * image.shape[0]],
        "reference_mode": "blank_hologram_complex_division" if background is not None else "center_patch_phase_zero",
    })
    return field, diagnostics


def extend_off_axis_field(field, window, padded_shape, alpha):
    """Blend with the local complex background, extend, then taper outside the sensor."""

    xp = _array_module(field)
    if xp is np:
        from scipy.ndimage import gaussian_filter, zoom
    else:
        from cupyx.scipy.ndimage import gaussian_filter, zoom

    height, width = field.shape
    padded_height, padded_width = padded_shape
    top = (padded_height - height) // 2
    left = (padded_width - width) // 2
    offsets = ((top, padded_height - height - top), (left, padded_width - width - left))

    # The original interior has weight 1. Estimate the slowly varying boundary
    # on a coarser grid so smoothing never replaces the measured interior.
    sigma = min(64.0, min(field.shape) / 16)
    stride = max(1, round(sigma / 8))
    smooth = gaussian_filter(field[::stride, ::stride], sigma / stride)
    background = zoom(smooth, (height / smooth.shape[0], width / smooth.shape[1]), order=1)
    extension = xp.pad(background + (field - background) * window, offsets, mode="edge")

    if alpha:
        wy = tukey_window(padded_height, min(alpha * height, 2 * top) / padded_height)
        wx = tukey_window(padded_width, min(alpha * width, 2 * left) / padded_width)
        extension -= 1
        extension *= xp.asarray(wy)[:, None]
        extension *= xp.asarray(wx)[None, :]
        extension += 1
    return extension
