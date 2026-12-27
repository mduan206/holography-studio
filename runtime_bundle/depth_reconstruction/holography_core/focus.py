"""自动对焦评分与批量 ROI 评分。"""

from __future__ import annotations

from typing import Sequence
import math

from .backend import _array_module, _as_float, _as_host, np
from .cancellation import check_cancelled
from .propagation import AngularSpectrumReconstructor


# ============================ 清晰度与自动对焦指标 ============================
# 目的：从全图、固定颗粒 ROI 和 64 像素分块三个尺度评价重建锐度。
# 所有指标接受 NumPy/CuPy 数组；主扫描沿深度批量计算并只回传小型分数矩阵。
def focus_metric(image: np.ndarray, exclude_top_px: int = 0, border_px: int = 0) -> float:
    """计算归一化梯度能量，数值越大通常表示平面越清晰。

    顶部和边界裁剪仅用于评分，不裁剪输出；这样可避免相机文字和 FFT 边缘伪影
    决定自动选择的焦面。
    """

    xp = _array_module(image)
    data = xp.asarray(image, dtype=xp.float32)
    top = max(int(exclude_top_px), int(border_px))
    bottom = data.shape[0] - int(border_px)
    left = int(border_px)
    right = data.shape[1] - int(border_px)
    if bottom - top >= 3 and right - left >= 3:
        data = data[top:bottom, left:right]
    scale = _as_float(xp.mean(xp.abs(data))) + 1e-12
    dy = xp.diff(data, axis=0)
    dx = xp.diff(data, axis=1)
    return _as_float((xp.mean(dx * dx) + xp.mean(dy * dy)) / (scale * scale))


def particle_clarity_metric(
    image: np.ndarray, exclude_top_px: int = 0, border_px: int = 0
) -> float:
    """返回对清晰小颗粒敏感的局部高频分数。

    该指标取 Laplacian 响应的高百分位，而不是全图平均，因此即使大部分区域离焦，
    少量真正清晰的颗粒仍能使该平面通过候选筛选。
    """

    xp = _array_module(image)
    data = xp.asarray(image, dtype=xp.float32)
    top = max(int(exclude_top_px), int(border_px))
    bottom = data.shape[0] - int(border_px)
    left = int(border_px)
    right = data.shape[1] - int(border_px)
    if bottom - top >= 5 and right - left >= 5:
        data = data[top:bottom, left:right]
    scale = _as_float(xp.median(xp.abs(data))) + 1e-12
    center = data[1:-1, 1:-1]
    laplacian = (
        data[:-2, 1:-1]
        + data[2:, 1:-1]
        + data[1:-1, :-2]
        + data[1:-1, 2:]
        - 4.0 * center
    )
    response = xp.abs(laplacian) / scale
    return _as_float(xp.percentile(response, 99.7))


def sobel_tenengrad_variance(image: np.ndarray, *, support=None) -> float:
    xp = _array_module(image)
    data = xp.asarray(image, dtype=xp.float32)
    if min(data.shape) < 3:
        return 0.0
    scale = _as_float(xp.median(xp.abs(data))) + 1e-12
    data = data / scale
    gx = (data[:-2, 2:] + 2 * data[1:-1, 2:] + data[2:, 2:]
          - data[:-2, :-2] - 2 * data[1:-1, :-2] - data[2:, :-2]) / 8
    gy = (data[2:, :-2] + 2 * data[2:, 1:-1] + data[2:, 2:]
          - data[:-2, :-2] - 2 * data[:-2, 1:-1] - data[:-2, 2:]) / 8
    magnitude = xp.hypot(gx, gy)
    if support is not None:
        magnitude = magnitude[support[1:-1, 1:-1]]
        if not magnitude.size:
            return 0.0
    return _as_float(xp.var(magnitude))

def _tile_focus_scores(image: np.ndarray, tile: int = 64) -> np.ndarray:
    """按固定分块计算局部清晰度，仅用于逐块合成全焦候选检测图。"""

    height, width = image.shape
    xp = _array_module(image)
    scores = xp.empty((math.ceil(height / tile), math.ceil(width / tile)), dtype=xp.float32)
    for iy, y in enumerate(range(0, height, tile)):
        for ix, x in enumerate(range(0, width, tile)):
            scores[iy, ix] = sobel_tenengrad_variance(image[y:y+tile, x:x+tile])
    return scores


def haar_detail_gradient_variance(image: np.ndarray) -> float:
    """计算用于颗粒 ROI 对焦的归一化一级 Haar 细节梯度方差。

    先合成水平、垂直和对角三个高频子带，再计算局部梯度方差；按 ROI 中位数归一化
    可降低传播过程中缓慢亮度变化对颗粒焦点曲线的影响。
    """

    xp = _array_module(image)
    data = xp.asarray(image, dtype=xp.float32)
    height, width = ((dimension // 2) * 2 for dimension in data.shape)
    if height < 8 or width < 8:
        return 0.0
    data = data[:height, :width]
    a, b = data[::2, ::2], data[::2, 1::2]
    c, d = data[1::2, ::2], data[1::2, 1::2]
    horizontal = (a - b + c - d) / 4
    vertical = (a + b - c - d) / 4
    diagonal = (a - b - c + d) / 4
    detail = xp.sqrt(horizontal**2 + vertical**2 + diagonal**2)
    gy, gx = xp.gradient(detail)
    magnitude = xp.hypot(gx, gy)
    scale = _as_float(xp.median(xp.abs(data))) + 1e-12
    return _as_float(xp.var(magnitude) / (scale * scale))


def _focus_metric_batch_device(
    images: object, exclude_top_px: int = 0, border_px: int = 0
):
    """在设备端一次计算一批深度层的全图梯度能量，不逐层同步 CPU。"""

    xp = _array_module(images)
    data = xp.asarray(images, dtype=xp.float32)
    if data.ndim != 3:
        raise ValueError("批量焦点评分需要 (层, 高, 宽) 三维数组")
    top = max(int(exclude_top_px), int(border_px))
    bottom = data.shape[-2] - int(border_px)
    left = int(border_px)
    right = data.shape[-1] - int(border_px)
    if bottom - top >= 3 and right - left >= 3:
        data = data[:, top:bottom, left:right]
    scale = xp.mean(xp.abs(data), axis=(-2, -1)) + xp.float32(1e-12)
    dy = xp.diff(data, axis=-2)
    dx = xp.diff(data, axis=-1)
    return (
        xp.mean(dx * dx, axis=(-2, -1)) + xp.mean(dy * dy, axis=(-2, -1))
    ) / (scale * scale)


def _particle_clarity_batch_device(
    images: object, exclude_top_px: int = 0, border_px: int = 0
):
    """在设备端一次计算一批深度层的局部 Laplacian 高百分位分数。"""

    xp = _array_module(images)
    data = xp.asarray(images, dtype=xp.float32)
    if data.ndim != 3:
        raise ValueError("批量颗粒清晰度需要 (层, 高, 宽) 三维数组")
    top = max(int(exclude_top_px), int(border_px))
    bottom = data.shape[-2] - int(border_px)
    left = int(border_px)
    right = data.shape[-1] - int(border_px)
    if bottom - top >= 5 and right - left >= 5:
        data = data[:, top:bottom, left:right]
    scale = xp.median(xp.abs(data), axis=(-2, -1)) + xp.float32(1e-12)
    center = data[:, 1:-1, 1:-1]
    laplacian = (
        data[:, :-2, 1:-1]
        + data[:, 2:, 1:-1]
        + data[:, 1:-1, :-2]
        + data[:, 1:-1, 2:]
        - 4.0 * center
    )
    response = xp.abs(laplacian) / scale[:, None, None]
    return xp.percentile(response, 99.7, axis=(-2, -1))


def _sobel_tenengrad_batch_device(images: object):
    xp = _array_module(images)
    data = xp.asarray(images, dtype=xp.float32)
    if data.ndim != 3:
        raise ValueError("批量 Tenengrad 需要 (层, 高, 宽) 三维数组")
    if min(data.shape[-2:]) < 3:
        return xp.zeros(data.shape[0], dtype=xp.float32)
    scale = xp.median(xp.abs(data), axis=(-2, -1)) + xp.float32(1e-12)
    data = data / scale[:, None, None]
    gx = (
        data[:, :-2, 2:] + 2 * data[:, 1:-1, 2:] + data[:, 2:, 2:]
        - data[:, :-2, :-2] - 2 * data[:, 1:-1, :-2] - data[:, 2:, :-2]
    ) / 8
    gy = (
        data[:, 2:, :-2] + 2 * data[:, 2:, 1:-1] + data[:, 2:, 2:]
        - data[:, :-2, :-2] - 2 * data[:, :-2, 1:-1] - data[:, :-2, 2:]
    ) / 8
    return xp.var(xp.hypot(gx, gy), axis=(-2, -1))




def _haar_focus_batch_device(images: object):
    """按深度轴矢量化一级 Haar 高频梯度方差；返回每层一个设备端分数。"""

    xp = _array_module(images)
    data = xp.asarray(images, dtype=xp.float32)
    if data.ndim != 3:
        raise ValueError("批量 Haar 评分需要 (层, 高, 宽) 三维数组")
    height, width = ((dimension // 2) * 2 for dimension in data.shape[-2:])
    if height < 8 or width < 8:
        return xp.zeros(data.shape[0], dtype=xp.float32)
    data = data[:, :height, :width]
    a, b = data[:, ::2, ::2], data[:, ::2, 1::2]
    c, d = data[:, 1::2, ::2], data[:, 1::2, 1::2]
    horizontal = (a - b + c - d) / 4
    vertical = (a + b - c - d) / 4
    diagonal = (a - b - c + d) / 4
    detail = xp.sqrt(horizontal**2 + vertical**2 + diagonal**2)
    gy, gx = xp.gradient(detail, axis=(-2, -1))
    magnitude = xp.hypot(gx, gy)
    scale = xp.median(xp.abs(data), axis=(-2, -1)) + xp.float32(1e-12)
    return xp.var(magnitude, axis=(-2, -1)) / (scale * scale)


def _score_regions_device(images, windows, window_indices, depth_indices, *, haar):
    """Pack equal-size ROIs into bounded chunks. Each request names one ROI and depth."""
    xp = _array_module(images)
    scores = xp.empty((2 if haar else 1, len(depth_indices)), dtype=xp.float32)
    groups = {}
    for slot, window_index in enumerate(window_indices):
        x0, y0, x1, y1 = windows[window_index]
        groups.setdefault((y1 - y0, x1 - x0), []).append((slot, y0, x0))
    for (height, width), group in groups.items():
        # Group up to 16 MiB of input, or one region when it is larger.
        chunk_size = max(1, (16 * 1024**2) // max(4 * height * width, 1))
        for start in range(0, len(group), chunk_size):
            check_cancelled()
            slots, rows, columns = np.asarray(group[start:start + chunk_size], dtype=np.intp).T
            indices = xp.asarray(slots)
            regions = images[
                xp.asarray(depth_indices[slots])[:, None, None],
                xp.asarray(rows)[:, None, None] + xp.arange(height)[None, :, None],
                xp.asarray(columns)[:, None, None] + xp.arange(width)[None, None, :],
            ]
            scores[0, indices] = _sobel_tenengrad_batch_device(regions)
            if haar:
                scores[1, indices] = _haar_focus_batch_device(regions)
            del regions
    return scores


def _roi_focus_metrics_batch(
    amplitude_batch: object,
    windows: Sequence[tuple[int, int, int, int]],
) -> tuple[np.ndarray, np.ndarray]:
    """对一批深度的全部 ROI 评分，每批只进行一次 GPU→CPU 分数传输。"""

    batch_count = int(amplitude_batch.shape[0])
    scores = _score_regions_device(amplitude_batch, windows,
        np.repeat(np.arange(len(windows)), batch_count),
        np.tile(np.arange(batch_count), len(windows)), haar=True)
    host = _as_host(scores).astype(np.float64, copy=False).reshape(2, len(windows), batch_count)
    return host[0], host[1]


def _tile_focus_scores_batch(images: object, tile: int = 64):
    """批量计算所有深度层的 64 px 分块清晰度，避免每块取回 GPU 标量。"""

    batch, height, width = images.shape
    windows = [(x, y, min(x + tile, width), min(y + tile, height))
               for y in range(0, height, tile) for x in range(0, width, tile)]
    scores = _score_regions_device(images, windows,
        np.tile(np.arange(len(windows)), batch),
        np.repeat(np.arange(batch), len(windows)), haar=False)
    return scores.reshape(batch, math.ceil(height / tile), math.ceil(width / tile))


def _focus_image(field, quantity):
    xp = _array_module(field)
    values = xp.abs(field).astype(xp.float32, copy=False)
    if quantity == "intensity":
        xp.square(values, out=values)
    return values


def _batched_roi_focus_curves(
    reconstructor: AngularSpectrumReconstructor,
    depths: np.ndarray,
    windows: Sequence[tuple[int, int, int, int]],
    eligible: np.ndarray,
    *, residual=None,
) -> tuple[np.ndarray, np.ndarray]:
    """用共享复场批次生成完整 ROI 曲线，避免逐深度、逐 ROI 的 CUDA 同步。"""

    tenengrad = np.zeros((len(windows), len(depths)), dtype=np.float64)
    wavelet = np.zeros_like(tenengrad)
    if not windows or len(depths) == 0:
        return tenengrad, wavelet
    offset = 0
    for batch_depths, fields in reconstructor.propagate_field_batches_device(
        depths, workspace_factor=6.0 if residual is not None else 4.0
    ):
        cropped_fields = reconstructor._crop_field_device(fields)
        focus_planes = _focus_image(cropped_fields, reconstructor.config.focus_quantity)
        if residual is not None:
            focus_planes = residual.focus_planes(focus_planes, batch_depths)
        batch_tenengrad, batch_wavelet = _roi_focus_metrics_batch(focus_planes, windows)
        stop = offset + len(batch_depths)
        tenengrad[:, offset:stop] = batch_tenengrad
        wavelet[:, offset:stop] = batch_wavelet
        offset = stop
        del focus_planes, cropped_fields, fields
    eligible = np.asarray(eligible, dtype=bool)
    tenengrad[:, ~eligible] = 0.0
    wavelet[:, ~eligible] = 0.0
    return tenengrad, wavelet


def _shared_refinement_curves(reconstructor, windows, group_depths, *, residual=None):
    """Propagate each union depth once and score only the ROIs requesting that depth."""
    depths = np.unique(np.concatenate([local_depths for _, local_depths in group_depths]))
    curves = {}
    schedule = []
    for members, local_depths in group_depths:
        eligible = reconstructor.config.focus_eligible(local_depths)
        indices = np.searchsorted(depths, local_depths[eligible])
        schedule.append((np.asarray(members), indices, np.flatnonzero(eligible)))
        for member in members:
            curves[member] = (local_depths, eligible, np.zeros(len(local_depths)),
                              np.zeros(len(local_depths)))

    offset = 0
    for batch_depths, fields in reconstructor.propagate_field_batches_device(
        depths, workspace_factor=6.0 if residual is not None else 4.0
    ):
        stop = offset + len(batch_depths)
        requests, local_layers, destinations = [], [], []
        for members, indices, columns in schedule:
            left, right = np.searchsorted(indices, [offset, stop])
            if left == right:
                continue
            window_ids = np.repeat(members, right - left)
            requests.extend(window_ids)
            local_layers.extend(np.tile(indices[left:right] - offset, len(members)))
            destinations.extend(zip(window_ids, np.tile(columns[left:right], len(members))))
        if requests:
            planes = _focus_image(reconstructor._crop_field_device(fields),
                                  reconstructor.config.focus_quantity)
            if residual is not None:
                planes = residual.focus_planes(planes, batch_depths)
            scores = _as_host(_score_regions_device(
                planes, windows, requests, np.asarray(local_layers), haar=True))
            for slot, (member, column) in enumerate(destinations):
                curves[member][2][column] = scores[1, slot]
                curves[member][3][column] = scores[0, slot]
            del planes, scores
        del fields
        offset = stop
    return curves, len(depths)


def _scaled_focus_window(
    bbox: tuple[int, int, int, int],
    image_shape: tuple[int, int],
    scale: float,
) -> tuple[int, int, int, int]:
    """依据颗粒尺寸生成奇数边长方形 ROI，并裁剪到图像有效范围内。"""

    x0, y0, x1, y1 = bbox
    height, width = image_shape
    diameter = max(x1 - x0, y1 - y0)
    side = max(9, int(round(scale * diameter)))
    if side % 2 == 0:
        side += 1
    side = min(side, width, height)
    cx = (x0 + x1 - 1) / 2.0
    cy = (y0 + y1 - 1) / 2.0
    left = int(round(cx - (side - 1) / 2.0))
    top = int(round(cy - (side - 1) / 2.0))
    left = min(max(0, left), max(0, width - side))
    top = min(max(0, top), max(0, height - side))
    return left, top, left + side, top + side



