"""颗粒候选、焦点峰值、尺寸测量与清晰层筛选。"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence
import csv
import json
import math

from .backend import np, scipy_ndimage
from .config import ReconstructionConfig
from .focus import _scaled_focus_window
from .images import gaussian_lowpass
from .particle_bodies import focused_morphology_rejection, small_particle_boundary_review

INTERIOR_BRIGHT_BACKGROUND_FRACTION = 0.90
INTERIOR_MAX_BRIGHT_FRACTION = 0.10


# ========================== 颗粒候选、峰值拟合与尺寸测量 ==========================
# 目的：兼容旧版全焦图候选检测，并对每个颗粒执行粗扫、细扫、亚步长拟合和轮廓测量。
# 输出同时保留拒绝原因和不确定度，便于复核而不是只给出不可解释的深度数值。
def detect_particle_windows(all_focus: np.ndarray, config: ReconstructionConfig) -> list[tuple[int, int, int, int]]:
    """为精确回退旧流程而保留的后聚焦候选检测器。

    新流程默认使用 segment_prefocus_regions 在传播前检测候选；只有显式关闭
    prefocus_morphology_enabled 时才调用本函数。
    """

    height, width = all_focus.shape
    smooth = gaussian_lowpass(all_focus, 8.0)
    contrast = np.abs(all_focus - smooth) / np.maximum(np.abs(smooth), 1e-6)
    top = max(config.focus_exclude_top_px, config.focus_border_px)
    border = config.focus_border_px
    valid = contrast[top:height-border or height, border:width-border or width]
    if valid.size == 0:
        return []
    threshold = max(0.04, float(np.percentile(valid, 98)) * 0.45)
    mask = contrast > threshold
    mask[:top] = False
    if border:
        mask[-border:] = False
        mask[:, :border] = False
        mask[:, -border:] = False
    seen = np.zeros(mask.shape, dtype=bool)
    windows: list[tuple[int, int, int, int, int]] = []
    for y, x in zip(*np.nonzero(mask)):
        if seen[y, x]:
            continue
        stack = [(int(y), int(x))]
        seen[y, x] = True
        count = 0
        x0 = x1 = int(x)
        y0 = y1 = int(y)
        while stack:
            cy, cx = stack.pop()
            count += 1
            x0, x1 = min(x0, cx), max(x1, cx)
            y0, y1 = min(y0, cy), max(y1, cy)
            for ny, nx in ((cy-1, cx), (cy+1, cx), (cy, cx-1), (cy, cx+1)):
                if 0 <= ny < height and 0 <= nx < width and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        if count < config.particle_min_area_px or count > 5000:
            continue
        diameter = max(x1-x0+1, y1-y0+1)
        if diameter > 96:
            continue
        window = _scaled_focus_window(
            (x0, y0, x1 + 1, y1 + 1), all_focus.shape, config.focus_window_scale
        )
        windows.append((count, *window))
    # 连通域本身已经区分候选，不再对矩形框做非极大值抑制；相邻颗粒的矩形 ROI
    # 可以重叠，但它们仍是两个独立物体，强行合并会漏检。
    windows.sort(reverse=True)
    return [tuple(item[1:]) for item in windows[:config.particle_max_count]]


def evaluate_particle_peak(scores: Sequence[float], depths: np.ndarray,
                           eligible: np.ndarray, config: ReconstructionConfig,
                           *, max_gap_mm: float | None = None) -> dict[str, object]:
    """选取有效范围内的最高峰，并按模式决定是否执行峰质筛选。"""

    values = np.asarray(scores, dtype=np.float64)
    valid = np.flatnonzero(eligible)
    if not len(valid):
        return {"depth_mm": float(depths[0]), "peak_index": 0, "peak_score": 0.0,
                "peak_mean_ratio": 0.0, "peak_second_ratio": 0.0, "peak_width_mm": 0.0,
                "ambiguous_focus": False, "peak_at_scan_boundary": False, "accepted": False,
                "competing_peak_indices": [0], "rejection_reasons": ["no_eligible_depth"]}
    peak_index = int(valid[np.argmax(values[valid])])
    peak = float(values[peak_index])
    mean = float(np.mean(values[valid]))
    half = mean + (peak - mean) / 2
    left = right = peak_index
    spacing = np.median(np.abs(np.diff(depths))) if len(depths) > 1 else math.inf
    allowed_gap = 1.5*spacing if max_gap_mm is None else max_gap_mm
    while (left > 0 and eligible[left-1] and values[left-1] >= half
           and abs(depths[left]-depths[left-1]) <= allowed_gap):
        left -= 1
    while (right < len(values)-1 and eligible[right+1] and values[right+1] >= half
           and abs(depths[right+1]-depths[right]) <= allowed_gap):
        right += 1
    others = valid[(valid < left-1) | (valid > right+1)]
    # Compare separate local maxima, not the shoulders of the same broad peak.
    others = np.asarray([i for i in others if
        (i == 0 or not eligible[i-1] or values[i] >= values[i-1]) and
        (i == len(values)-1 or not eligible[i+1] or values[i] >= values[i+1]) and
        ((i > 0 and values[i] > values[i-1]) or
         (i < len(values)-1 and values[i] > values[i+1]))], dtype=int)
    second = float(np.max(values[others])) if len(others) else 0.0
    peak_mean = peak / max(mean, 1e-12)
    peak_second = peak / max(second, 1e-12)
    at_boundary = (peak_index in (int(valid[0]), int(valid[-1]))
            or not eligible[max(0, peak_index-1)]
            or not eligible[min(len(values)-1, peak_index+1)]
            or (peak_index > 0 and abs(depths[peak_index]-depths[peak_index-1]) > allowed_gap)
            or (peak_index < len(values)-1 and abs(depths[peak_index+1]-depths[peak_index]) > allowed_gap))
    ambiguous = bool(len(others) and peak_second < config.particle_peak_second_ratio)
    reasons = []
    competing = [peak_index]
    if config.particle_peak_mode == "thresholded":
        if at_boundary:
            reasons.append("scan_boundary")
        if peak_mean < config.particle_peak_mean_ratio:
            reasons.append("weak_peak_over_mean")
        if ambiguous:
            reasons.append("ambiguous_second_peak")
        competing.extend(int(i) for i in others
                         if values[i] * config.particle_peak_second_ratio >= peak)
    return {"depth_mm": float(depths[peak_index]), "peak_index": peak_index,
            "peak_score": peak, "peak_mean_ratio": peak_mean,
            "peak_second_ratio": peak_second,
            "peak_width_mm": float(abs(depths[right] - depths[left])),
            "competing_peak_indices": competing,
            "peak_at_scan_boundary": bool(at_boundary),
            "ambiguous_focus": ambiguous,
            "accepted": not reasons, "rejection_reasons": reasons}


def _fine_depths_around(coarse_depth_mm: float, config: ReconstructionConfig) -> np.ndarray:
    """围绕粗扫峰构造包含端点、且裁剪到总扫描范围内的局部细扫 z 网格。"""

    scan_low = min(config.z_start_mm, config.z_end_mm)
    scan_high = max(config.z_start_mm, config.z_end_mm)
    half_width = config.effective_refine_half_width_mm
    low = max(scan_low, coarse_depth_mm - half_width)
    high = min(scan_high, coarse_depth_mm + half_width)
    step = config.effective_fine_step_mm
    count = int(math.floor((high - low) / step + 1e-9)) + 1
    depths = low + np.arange(max(1, count), dtype=np.float64) * step
    if not np.isclose(depths[-1], high, rtol=0, atol=1e-9):
        depths = np.append(depths, high)
    return np.unique(np.round(depths, decimals=12))


def fit_focus_peak_substep(
    scores: Sequence[float],
    depths_mm: Sequence[float],
    peak_index: int,
    fit_points: int = 5,
    eligible: Sequence[bool] | None = None,
    max_gap_mm: float | None = None,
) -> dict[str, object]:
    """拟合局部抛物线并报告轴向响应宽度代理；不输出统计定位标准差。

    仅当抛物线开口向下且顶点落在离散峰相邻采样点之间时接受亚步长结果，否则保留
    离散峰并记录原因。只有左右半高交点都被采样到时才报告完整响应宽度。
    """

    scores_array = np.asarray(scores, dtype=np.float64)
    depths = np.asarray(depths_mm, dtype=np.float64)
    if scores_array.ndim != 1 or depths.ndim != 1 or scores_array.size != depths.size:
        raise ValueError("聚焦分数和深度必须是等长一维序列")
    if scores_array.size == 0 or not 0 <= peak_index < scores_array.size:
        raise ValueError("聚焦峰索引无效")

    sampled_depth = float(depths[peak_index])
    allowed = np.ones(depths.shape, dtype=bool) if eligible is None else np.asarray(eligible, dtype=bool)
    if allowed.shape != depths.shape:
        raise ValueError("有效深度掩膜尺寸不一致")
    result: dict[str, object] = {
        "sampled_depth_mm": sampled_depth,
        "depth_mm": sampled_depth,
        "substep_fit_success": False,
        "substep_fit_reason": "insufficient_neighbors",
        "z_sigma_mm": None,
        "z_sigma_proxy_mm": None,
        "z_uncertainty_calibrated": False,
        "peak_width_mm": None,
        "peak_width_truncated": True,
        "left_half_max_observed": False,
        "right_half_max_observed": False,
    }
    if scores_array.size == 1:
        return result

    # Keep fitting and width estimation within one contiguous allowed fine scan.
    typical_step = float(np.median(np.abs(np.diff(depths))))
    allowed_gap = 1.5*typical_step if max_gap_mm is None else max_gap_mm
    left = right = peak_index
    while left > 0 and allowed[left-1] and abs(depths[left]-depths[left-1]) <= allowed_gap:
        left -= 1
    while right < len(depths)-1 and allowed[right+1] and abs(depths[right+1]-depths[right]) <= allowed_gap:
        right += 1
    if not allowed[peak_index]:
        result["substep_fit_reason"] = "ineligible_peak"
        return result
    scores_array = scores_array[left:right+1]
    depths = depths[left:right+1]
    peak_index -= left
    if len(depths) < 2:
        return result

    step_floor = float(np.median(np.abs(np.diff(depths)))) / math.sqrt(12.0)
    baseline = float(np.percentile(scores_array, 10.0))
    peak = float(scores_array[peak_index])
    half_level = baseline + 0.5 * max(0.0, peak - baseline)

    left_cross = None
    for index in range(peak_index, 0, -1):
        if scores_array[index - 1] < half_level <= scores_array[index]:
            fraction = (half_level - scores_array[index - 1]) / max(
                scores_array[index] - scores_array[index - 1], 1e-15
            )
            left_cross = float(depths[index - 1] + fraction * (depths[index] - depths[index - 1]))
            break
    right_cross = None
    for index in range(peak_index, scores_array.size - 1):
        if scores_array[index] >= half_level > scores_array[index + 1]:
            fraction = (half_level - scores_array[index]) / min(
                scores_array[index + 1] - scores_array[index], -1e-15
            )
            right_cross = float(depths[index] + fraction * (depths[index + 1] - depths[index]))
            break
    result["left_half_max_observed"] = left_cross is not None
    result["right_half_max_observed"] = right_cross is not None
    if left_cross is not None and right_cross is not None:
        peak_width = abs(right_cross - left_cross)
        result["peak_width_mm"] = float(peak_width)
        result["z_sigma_proxy_mm"] = float(max(step_floor, peak_width / 2.355))
        result["peak_width_truncated"] = False

    half_window = fit_points // 2
    start = max(0, min(peak_index - half_window, scores_array.size - fit_points))
    stop = min(scores_array.size, start + fit_points)
    if stop - start < 3 or peak_index == 0 or peak_index == scores_array.size - 1:
        return result
    local_x = depths[start:stop] - sampled_depth
    local_y = scores_array[start:stop]
    try:
        quadratic, linear, _constant = np.polyfit(local_x, local_y, 2)
    except (ValueError, np.linalg.LinAlgError):
        result["substep_fit_reason"] = "fit_failed"
        return result
    if not math.isfinite(float(quadratic)) or quadratic >= 0:
        result["substep_fit_reason"] = "non_concave_peak"
        return result
    offset = float(-linear / (2.0 * quadratic))
    lower = float(depths[peak_index - 1] - sampled_depth)
    upper = float(depths[peak_index + 1] - sampled_depth)
    if not min(lower, upper) <= offset <= max(lower, upper):
        result["substep_fit_reason"] = "vertex_outside_neighbors"
        return result
    result.update({
        "depth_mm": sampled_depth + offset,
        "substep_offset_mm": offset,
        "substep_fit_success": True,
        "substep_fit_reason": "ok",
    })
    return result


def _feret_diameters_px(mask: np.ndarray) -> tuple[float, float]:
    """返回二值颗粒轮廓的最大和最小 Feret 直径（像素）。"""

    ys, xs = np.nonzero(mask)
    if not len(xs):
        return float("nan"), float("nan")
    # 用前景像素的四个物理边角构造轮廓点，使单个像素仍具有 1 px 的宽和高。
    corners = np.concatenate([
        np.column_stack((xs, ys)),
        np.column_stack((xs + 1, ys)),
        np.column_stack((xs + 1, ys + 1)),
        np.column_stack((xs, ys + 1)),
    ]).astype(np.float64, copy=False)
    points = sorted(map(tuple, np.unique(corners, axis=0)))
    if len(points) == 1:
        return 0.0, 0.0

    def cross(origin: tuple[float, float], a: tuple[float, float],
              b: tuple[float, float]) -> float:
        return (a[0] - origin[0]) * (b[1] - origin[1]) - (
            a[1] - origin[1]
        ) * (b[0] - origin[0])

    lower: list[tuple[float, float]] = []
    for point in points:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    upper: list[tuple[float, float]] = []
    for point in reversed(points):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    hull = np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)
    if len(hull) < 2:
        return 0.0, 0.0

    differences = hull[:, None, :] - hull[None, :, :]
    maximum = float(np.sqrt(np.max(np.sum(differences * differences, axis=2))))
    edges = np.roll(hull, -1, axis=0) - hull
    edge_lengths = np.linalg.norm(edges, axis=1)
    valid_edges = edge_lengths > 0
    normals = np.column_stack((-edges[valid_edges, 1], edges[valid_edges, 0]))
    normals /= edge_lengths[valid_edges, None]
    projections = hull @ normals.T
    minimum = float(np.min(np.ptp(projections, axis=0)))
    return maximum, minimum


def measure_focused_particle(plane: np.ndarray, window: tuple[int, int, int, int],
                             pixel_size_um: float, *, body=None,
                             include_contour: bool = False, contrast_scale: float = 1.0) -> dict[str, object]:
    """在已接受焦面估计颗粒的二维表观轮廓。

    掩码依据局部振幅对比度并填充封闭孔洞；结果是暂定光学尺寸，不等同于经标定的
    真实物理颗粒边缘或三维直径。
    """

    if body is not None:
        bbox, mask = body
        return _measure_filled_contour(mask, bbox, plane, pixel_size_um, "signed_seeded_body",
                                       include_contour=include_contour, contrast_scale=contrast_scale)

    x0, y0, x1, y1 = window
    data = np.asarray(plane[y0:y1, x0:x1], dtype=np.float32)
    if min(data.shape) < 5:
        return {"size_valid": False, "size_reason": "window_too_small"}
    background = gaussian_lowpass(data, max(3.0, min(data.shape) / 6))
    contrast = np.abs(data - background) / max(float(np.median(np.abs(background))), 1e-6)
    threshold = max(0.04 * contrast_scale, float(np.percentile(contrast, 85)))
    foreground = contrast >= threshold
    seen = np.zeros(foreground.shape, dtype=bool)
    best_component: list[tuple[int, int]] = []
    best_distance = math.inf
    center_y, center_x = (data.shape[0]-1)/2, (data.shape[1]-1)/2
    for seed_y, seed_x in zip(*np.nonzero(foreground)):
        if seen[seed_y, seed_x]:
            continue
        stack = [(int(seed_y), int(seed_x))]
        seen[seed_y, seed_x] = True
        component = []
        while stack:
            y, x = stack.pop()
            component.append((y, x))
            for ny, nx in ((y-1, x), (y+1, x), (y, x-1), (y, x+1)):
                if 0 <= ny < data.shape[0] and 0 <= nx < data.shape[1] and foreground[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        if len(component) < 3:
            continue
        distance = min((y-center_y)**2 + (x-center_x)**2 for y, x in component)
        if distance < best_distance:
            best_distance, best_component = distance, component
    if not best_component:
        return {"size_valid": False, "size_reason": "no_local_contour"}
    ys, xs = np.array(best_component).T
    left, right, top, bottom = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    # 在轮廓外增加很小安全边距，使绿色描边不覆盖真实颗粒，同时保持紧凑。坐标采用
    # xyxy 且右/下边界不包含，与颗粒 ROI 的坐标约定一致。
    contour_width = right - left + 1
    contour_height = bottom - top + 1
    padding = max(1, int(math.ceil(0.03 * max(contour_width, contour_height))))
    focused_bbox = [
        max(0, x0 + left - padding),
        max(0, y0 + top - padding),
        min(plane.shape[1], x0 + right + 1 + padding),
        min(plane.shape[0], y0 + bottom + 1 + padding),
    ]
    if left == 0 or top == 0 or right == data.shape[1]-1 or bottom == data.shape[0]-1:
        return {
            "size_valid": False,
            "size_reason": "contour_touches_window",
            "focused_bbox_xyxy_px": focused_bbox,
            "focused_bbox_padding_px": padding,
        }
    # 填充轮廓内部的明暗环，使面积描述完整表观圆盘，而不是只统计环形边缘像素。
    local = np.zeros((bottom-top+3, right-left+3), dtype=bool)
    local[ys-top+1, xs-left+1] = True
    exterior = np.zeros(local.shape, dtype=bool)
    stack = [(0, 0)]
    exterior[0, 0] = True
    while stack:
        y, x = stack.pop()
        for ny, nx in ((y-1, x), (y+1, x), (y, x-1), (y, x+1)):
            if 0 <= ny < local.shape[0] and 0 <= nx < local.shape[1] and not local[ny, nx] and not exterior[ny, nx]:
                exterior[ny, nx] = True
                stack.append((ny, nx))
    filled_contour = ~exterior[1:-1, 1:-1]
    bbox = (x0 + left, y0 + top, x0 + right + 1, y0 + bottom + 1)
    quantity = "intensity" if contrast_scale == 2.0 else "amplitude"
    return _measure_filled_contour(filled_contour, bbox, plane, pixel_size_um,
                                   f"local_{quantity}_contrast_filled_contour", include_contour=include_contour,
                                   contrast_scale=contrast_scale)


def _measure_interior_brightness(plane, bbox, contour, contrast_scale):
    """Measure near-background pixels within a filled particle silhouette."""
    x0, y0, x1, y1 = bbox
    radius = min(12, max(4, math.ceil(0.12 * max(x1 - x0, y1 - y0))))
    height, width = plane.shape
    left, top = max(0, x0 - radius), max(0, y0 - radius)
    right, bottom = min(width, x1 + radius), min(height, y1 + radius)
    crop = plane[top:bottom, left:right]
    support = np.zeros(crop.shape, dtype=bool)
    support[y0-top:y1-top, x0-left:x1-left] = contour
    distance = scipy_ndimage.distance_transform_edt(~support)
    background_pixels = crop[(distance >= 2.0) & (distance <= radius) & np.isfinite(crop)]
    if background_pixels.size < 8:
        return {"interior_brightness_passed": None}
    background = float(np.median(background_pixels))
    interior = crop[support]
    if background <= 1e-12 or not np.isfinite(interior).all():
        return {"interior_brightness_passed": None}
    threshold = INTERIOR_BRIGHT_BACKGROUND_FRACTION ** contrast_scale * background
    bright_count = int(np.count_nonzero(interior >= threshold))
    fraction = bright_count / interior.size
    quantity = "intensity" if contrast_scale == 2.0 else "amplitude"
    return {f"interior_background_{quantity}": background,
            f"interior_bright_{quantity}_threshold": threshold,
            "interior_bright_pixel_count": bright_count,
            "interior_bright_fraction": fraction,
            "interior_brightness_passed": fraction <= INTERIOR_MAX_BRIGHT_FRACTION}


def _measure_filled_contour(filled_contour, bbox, plane, pixel_size_um, size_method, *,
                            include_contour, contrast_scale):
    image_shape = plane.shape
    x0, y0, x1, y1 = bbox
    width, height = x1 - x0, y1 - y0
    padding = max(1, int(math.ceil(0.03 * max(width, height))))
    focused_bbox = [max(0, x0 - padding), max(0, y0 - padding),
                    min(image_shape[1], x1 + padding), min(image_shape[0], y1 + padding)]
    area_px = int(np.count_nonzero(filled_contour))
    filled_y, filled_x = np.nonzero(filled_contour)
    # 坐标表示像素中心。输出坐标以原始图像左下边缘为 (0, 0)，x 向右、y 向上；
    # 同时保留从图像顶部向下计数的行坐标，便于与 NumPy 数组位置互相转换。
    centroid_x_px = float(x0 + np.mean(filled_x) + 0.5)
    centroid_row_px_from_top = float(y0 + np.mean(filled_y) + 0.5)
    centroid_y_px = float(image_shape[0] - centroid_row_px_from_top)

    # 用 marching-squares 在像素中心网格上估计轮廓周长。相比逐像素的曼哈顿边长，
    # 该估计对斜边和圆形的方向偏差更小，因而更适合用 4*pi*A/P^2 比较颗粒形状。
    padded = np.pad(filled_contour, 1, mode="constant", constant_values=False)
    codes = (
        padded[:-1, :-1].astype(np.uint8)
        + 2 * padded[:-1, 1:].astype(np.uint8)
        + 4 * padded[1:, 1:].astype(np.uint8)
        + 8 * padded[1:, :-1].astype(np.uint8)
    )
    diagonal_codes = np.isin(codes, (1, 2, 4, 5, 7, 8, 10, 11, 13, 14))
    straight_codes = np.isin(codes, (3, 6, 9, 12))
    # 鞍点 (5/10) 含两段对角线，需比普通单段对角线再多计一段。
    saddle_codes = np.isin(codes, (5, 10))
    perimeter_px = float(
        np.count_nonzero(diagonal_codes) / math.sqrt(2.0)
        + np.count_nonzero(straight_codes)
        + np.count_nonzero(saddle_codes) / math.sqrt(2.0)
    )
    circularity = (
        min(1.0, float(4.0 * math.pi * area_px / (perimeter_px ** 2)))
        if perimeter_px > 0 else float("nan")
    )
    longest_diameter_px, shortest_diameter_px = _feret_diameters_px(filled_contour)
    brightness = _measure_interior_brightness(plane, bbox, filled_contour, contrast_scale)
    quantity = "intensity" if contrast_scale == 2.0 else "amplitude"
    background = brightness.get(f"interior_background_{quantity}")
    morphology_rejection = focused_morphology_rejection(
        plane, (bbox, filled_contour), focused_bbox, background,
        contrast_scale=contrast_scale,
    )
    boundary_review = small_particle_boundary_review(
        plane, (bbox, filled_contour), background, shortest_diameter_px, longest_diameter_px, contrast_scale,
    ) if brightness.get("interior_brightness_passed") and not morphology_rejection else {}
    result = {"size_valid": True, "apparent_area_px": area_px,
            "apparent_area_um2": area_px * pixel_size_um ** 2,
            "centroid_x_px": centroid_x_px,
            "centroid_y_px": centroid_y_px,
            "centroid_row_px_from_top": centroid_row_px_from_top,
            "centroid_x_um": centroid_x_px * pixel_size_um,
            "centroid_y_um": centroid_y_px * pixel_size_um,
            "perimeter_px": perimeter_px,
            "perimeter_um": perimeter_px * pixel_size_um,
            "circularity": circularity,
            "longest_diameter_px": longest_diameter_px,
            "shortest_diameter_px": shortest_diameter_px,
            "longest_diameter_um": longest_diameter_px * pixel_size_um,
            "shortest_diameter_um": shortest_diameter_px * pixel_size_um,
            "apparent_equivalent_diameter_um": 2 * math.sqrt(area_px / math.pi) * pixel_size_um,
            "apparent_bbox_width_um": width * pixel_size_um,
            "apparent_bbox_height_um": height * pixel_size_um,
            "focused_bbox_xyxy_px": focused_bbox,
            "focused_bbox_padding_px": padding,
            "size_method": size_method,
            "focus_morphology_rejection": morphology_rejection,
            **brightness, **boundary_review}
    if include_contour:
        result["focus_contour"] = (bbox, filled_contour)
    return result


def review_focused_candidate_morphology(measurement, contour, image_shape, min_area_px):
    """复核焦面轮廓；所有候选来源均沿用本体检测的紧凑度下限。

    对焦分数只说明局部清晰度。轮廓缺失、截断或呈条纹状时不能确认颗粒。
    """
    reason = None
    metrics = {}
    if not measurement.get("size_valid") or contour is None:
        reason = "focus_morphology_" + str(measurement.get("size_reason", "contour_unverified"))
    else:
        (x0, y0, x1, y1), mask = contour
        width, height = x1 - x0, y1 - y0
        area = int(np.count_nonzero(mask))
        fill_ratio = area / (width * height)
        aspect_ratio = max(width, height) / min(width, height)
        _, count = scipy_ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
        metrics = {"focus_morphology_area_px": area,
                   "focus_morphology_fill_ratio": fill_ratio,
                   "focus_morphology_aspect_ratio": aspect_ratio,
                   "focus_morphology_component_count": int(count)}
        if x0 <= 0 or y0 <= 0 or x1 >= image_shape[1] or y1 >= image_shape[0]:
            reason = "focus_morphology_contour_touches_image"
        elif area < max(3, min_area_px):
            reason = "focus_morphology_area_too_small"
        elif count != 1:
            reason = "focus_morphology_disconnected_contour"
        elif min(width, height) < 0.30 * max(width, height):
            reason = "focus_morphology_excessive_aspect_ratio"
        elif fill_ratio < 0.48:
            reason = "focus_morphology_low_fill_ratio"
        else:
            reason = (measurement.get("focus_morphology_rejection")
                      or measurement.get("focus_boundary_rejection"))
    return {**metrics, "focus_morphology_reviewed": True,
            "focus_morphology_passed": reason is None,
            "focus_morphology_rejection": reason}


def write_focused_particle_measurements(
    particles: Sequence[dict[str, object]],
    output_directory: str | Path,
    source_name: str,
    pixel_size_um: float,
) -> dict[str, object]:
    """将本帧所有通过对焦判定的颗粒写成 CSV、NumPy NPZ 和字段说明 JSON。"""

    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    accepted = [particle for particle in particles if bool(particle.get("accepted"))]
    fields = [
        "particle_id", "measurement_valid", "image_area_px", "image_area_um2",
        "centroid_x_px", "centroid_y_px", "centroid_row_px_from_top",
        "centroid_x_um", "centroid_y_um", "perimeter_px", "perimeter_um",
        "circularity", "longest_diameter_px", "shortest_diameter_px",
        "longest_diameter_um", "shortest_diameter_um", "reconstruction_z_mm",
        "sampled_reconstruction_z_mm", "z_sigma_mm", "z_sigma_proxy_mm",
    ]
    records: list[dict[str, object]] = []
    for particle in accepted:
        valid = bool(particle.get("size_valid"))
        records.append({
            "particle_id": int(particle["particle_id"]),
            "measurement_valid": valid,
            "image_area_px": particle.get("apparent_area_px", ""),
            "image_area_um2": particle.get("apparent_area_um2", ""),
            "centroid_x_px": particle.get("centroid_x_px", ""),
            "centroid_y_px": particle.get("centroid_y_px", ""),
            "centroid_row_px_from_top": particle.get("centroid_row_px_from_top", ""),
            "centroid_x_um": particle.get("centroid_x_um", ""),
            "centroid_y_um": particle.get("centroid_y_um", ""),
            "perimeter_px": particle.get("perimeter_px", ""),
            "perimeter_um": particle.get("perimeter_um", ""),
            "circularity": particle.get("circularity", ""),
            "longest_diameter_px": particle.get("longest_diameter_px", ""),
            "shortest_diameter_px": particle.get("shortest_diameter_px", ""),
            "longest_diameter_um": particle.get("longest_diameter_um", ""),
            "shortest_diameter_um": particle.get("shortest_diameter_um", ""),
            "reconstruction_z_mm": float(particle["depth_mm"]),
            "sampled_reconstruction_z_mm": float(particle["sampled_depth_mm"]),
            "z_sigma_mm": particle.get("z_sigma_mm", ""),
            "z_sigma_proxy_mm": particle.get("z_sigma_proxy_mm", ""),
        })

    csv_path = output / "focused_particle_measurements.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)

    numeric_fields = [field for field in fields if field != "measurement_valid"]
    npz_payload: dict[str, np.ndarray] = {
        "particle_id": np.asarray([record["particle_id"] for record in records], dtype=np.int32),
        "measurement_valid": np.asarray(
            [record["measurement_valid"] for record in records], dtype=np.bool_
        ),
    }
    for field in numeric_fields[1:]:
        npz_payload[field] = np.asarray([
            float(record[field]) if record[field] not in ("", None) else np.nan for record in records
        ], dtype=np.float64)
    npz_path = output / "focused_particle_measurements.npz"
    np.savez_compressed(npz_path, **npz_payload)

    metadata = {
        "source_image": source_name,
        "accepted_particle_count": len(records),
        "valid_shape_measurement_count": sum(bool(record["measurement_valid"]) for record in records),
        "effective_pixel_size_um": pixel_size_um,
        "xy_coordinate_system": {
            "origin": "original_image_bottom_left_edge",
            "sample_position": "pixel_center",
            "x_direction": "right",
            "y_direction": "up",
            "physical_unit": "um",
        },
        "z_coordinate_system": {
            "meaning": "reconstruction_coordinate_not_calibrated_physical_position",
            "unit": "mm",
            "reconstruction_z_mm": "parabolic_substep_focus_estimate",
            "sampled_reconstruction_z_mm": "best_sampled_fine_scan_plane",
        },
        "z_sigma_mm": "not_estimated; null/NaN until uncertainty is experimentally calibrated",
        "z_sigma_proxy_mm": "Gaussian-equivalent focus response width, not position standard deviation",
        "area_definition": "filled_local_amplitude_contrast_contour_area",
        "circularity_definition": "min(1, 4*pi*image_area/perimeter^2)",
        "circularity_perimeter_method": "marching_squares_on_pixel_center_grid",
        "circularity_interpretation": "closer_to_1_is_more_circular",
        "diameter_definition": {
            "longest": "maximum_Feret_diameter_of_filled_contour_convex_hull",
            "shortest": "minimum_Feret_diameter_of_filled_contour_convex_hull",
        },
        "csv_file": csv_path.name,
        "numpy_file": npz_path.name,
    }
    metadata_path = output / "focused_particle_measurements_metadata.json"
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "csv": str(csv_path),
        "npz": str(npz_path),
        "metadata": str(metadata_path),
        "count": len(records),
    }


def select_clear_particle_planes(
    scores: Sequence[float],
    threshold: float,
    eligible: Sequence[bool] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """稳健归一化清晰度分数，并选择所有超过相对阈值的平面。

    以第 10 百分位作为扫描噪声/背景基线、最大值作为 100% 清晰度，并始终保留
    最佳有效层，供旧版相对清晰度工作流使用。
    """

    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("清晰度分数不能为空")
    if not np.all(np.isfinite(values)):
        raise ValueError("清晰度分数包含无效数值")
    if not 0 <= threshold <= 1:
        raise ValueError("清晰颗粒阈值必须在 0 到 1 之间")
    eligible_mask = (
        np.ones(values.shape, dtype=bool)
        if eligible is None
        else np.asarray(eligible, dtype=bool)
    )
    if eligible_mask.shape != values.shape:
        raise ValueError("清晰度有效深度掩码尺寸不一致")
    if not np.any(eligible_mask):
        eligible_mask[:] = True
    eligible_values = values[eligible_mask]
    baseline = float(np.percentile(eligible_values, 10.0))
    peak = float(np.max(eligible_values))
    span = peak - baseline
    normalized = np.zeros_like(values)
    if span <= max(abs(peak), 1.0) * 1e-12:
        best_index = int(np.flatnonzero(eligible_mask)[np.argmax(eligible_values)])
        normalized[best_index] = 1.0
    else:
        normalized[eligible_mask] = np.clip(
            (eligible_values - baseline) / span, 0.0, 1.0
        )
        best_index = int(np.flatnonzero(eligible_mask)[np.argmax(eligible_values)])
    selected = (normalized >= threshold) & eligible_mask
    selected[best_index] = True
    return normalized, selected


def select_clear_particle_planes_absolute(
    tenengrad_scores: Sequence[float],
    threshold: float,
    eligible: Sequence[bool] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """使用固定 Tenengrad 绝对阈值选择清晰平面。

    不使用扫描内基线、最大值归一化、百分位或强制最佳层；threshold_ratio=1 表示
    刚好达到固定标准，与同一扫描中的其他平面无关。
    """

    values = np.asarray(tenengrad_scores, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("Tenengrad 清晰度分数不能为空")
    if not np.all(np.isfinite(values)):
        raise ValueError("Tenengrad 清晰度分数包含无效数值")
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("Tenengrad 绝对阈值必须大于 0")
    eligible_mask = (
        np.ones(values.shape, dtype=bool)
        if eligible is None
        else np.asarray(eligible, dtype=bool)
    )
    if eligible_mask.shape != values.shape:
        raise ValueError("Tenengrad 有效深度掩码尺寸不一致")
    threshold_ratio = values / threshold
    selected = (values >= threshold) & eligible_mask
    return threshold_ratio, selected



