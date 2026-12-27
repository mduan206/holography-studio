"""基于全聚焦图生成多尺度本体、常规连通域与小颗粒候选。"""

from __future__ import annotations
from itertools import zip_longest

from typing import NotRequired, TypedDict

from .backend import np, scipy_ndimage
from .config import ReconstructionConfig
from .focus import _scaled_focus_window
from .images import gaussian_lowpass
from .particle_bodies import BODY_SOURCE, box_overlap, propose_bodies


class ParticleCandidate(TypedDict):
    bbox_xyxy_px: tuple[int, int, int, int]
    focus_window_xyxy_px: tuple[int, int, int, int]
    apparent_size_px: int
    area_px: int
    response_score: float
    source: str
    body_seed_xy_px: NotRequired[tuple[int, int]]
    body_polarity: NotRequired[int]
    body_scale_px: NotRequired[float]


SMALL_PARTICLE_MIN_SIZE_PX = 3
SMALL_PARTICLE_MAX_SIZE_PX = 6
_SMALL_LOG_SCALES = ((0.70, 3), (0.95, 4), (1.25, 5), (1.55, 6))
SMALL_LOG_SOURCE = "all_focus_small_log_3_6px"
LOCAL_DARK_SOURCE = "all_focus_local_dark_3_6px"
SMALL_PARTICLE_SOURCES = {SMALL_LOG_SOURCE, LOCAL_DARK_SOURCE}


def _valid_region(shape: tuple[int, int], config: ReconstructionConfig) -> tuple[slice, slice]:
    height, width = shape
    top = max(config.focus_exclude_top_px, config.focus_border_px)
    border = config.focus_border_px
    bottom = height - border if border else height
    right = width - border if border else width
    return slice(top, bottom), slice(border, right)


def _candidate(
    bbox: tuple[int, int, int, int],
    image_shape: tuple[int, int],
    config: ReconstructionConfig,
    *,
    area: int,
    response: float,
    source: str,
) -> ParticleCandidate:
    x0, y0, x1, y1 = bbox
    return {
        "bbox_xyxy_px": bbox,
        "focus_window_xyxy_px": _scaled_focus_window(
            bbox, image_shape, config.focus_window_scale
        ),
        "apparent_size_px": max(x1 - x0, y1 - y0),
        "area_px": int(area),
        "response_score": float(response),
        "source": source,
    }


def _detect_connected_components(
    all_focus: np.ndarray, config: ReconstructionConfig
) -> list[ParticleCandidate]:
    """检测人工检查已确认可靠的常规（约 6 px 以上）颗粒候选。"""

    smooth = gaussian_lowpass(all_focus, 8.0)
    contrast = np.abs(all_focus - smooth) / np.maximum(np.abs(smooth), 1e-6)
    ys, xs = _valid_region(all_focus.shape, config)
    valid = contrast[ys, xs]
    if valid.size == 0:
        return []
    threshold = max(0.04 * config.focus_contrast_scale, float(np.percentile(valid, 98.0)) * 0.45)
    mask = contrast > threshold
    valid_mask = np.zeros(mask.shape, dtype=bool)
    valid_mask[ys, xs] = True
    mask &= valid_mask
    labels, count = scipy_ndimage.label(mask, structure=np.ones((3, 3), dtype=np.uint8))
    slices = scipy_ndimage.find_objects(labels, max_label=count)
    areas = np.bincount(labels.ravel(), minlength=count + 1)
    candidates: list[ParticleCandidate] = []
    for label_id, component_slice in enumerate(slices, 1):
        if component_slice is None:
            continue
        y_slice, x_slice = component_slice
        bbox = (int(x_slice.start), int(y_slice.start), int(x_slice.stop), int(y_slice.stop))
        x0, y0, x1, y1 = bbox
        diameter = max(x1 - x0, y1 - y0)
        area = int(areas[label_id])
        if area < config.particle_min_area_px or diameter < SMALL_PARTICLE_MAX_SIZE_PX:
            continue
        if diameter > 96 or area > 5000:
            continue
        response = float(np.max(contrast[y0:y1, x0:x1]))
        candidates.append(_candidate(
            bbox, all_focus.shape, config, area=area, response=response,
            source="all_focus_connected_component_6px_plus",
        ))
    candidates.sort(key=lambda item: (item["area_px"], item["response_score"]), reverse=True)
    return candidates


def _detect_small_log(
    all_focus: np.ndarray, config: ReconstructionConfig, exclusion_mask=None
) -> list[ParticleCandidate]:
    """用多尺度 LoG 局部极大值检测表观尺寸为 3--6 px 的颗粒。"""

    data = np.asarray(all_focus, dtype=np.float32)
    scale = float(np.median(np.abs(data))) + 1e-6
    normalized = data / scale
    responses = []
    for sigma, _diameter in _SMALL_LOG_SCALES:
        response = np.abs(scipy_ndimage.gaussian_laplace(normalized, sigma=sigma))
        responses.append(response * (sigma * sigma))
    stack = np.stack(responses, axis=0)
    best_scale = np.argmax(stack, axis=0)
    response = np.max(stack, axis=0)
    ys, xs = _valid_region(data.shape, config)
    valid = response[ys, xs]
    if valid.size == 0:
        return []
    median = float(np.median(valid))
    mad = float(np.median(np.abs(valid - median)))
    threshold = max(float(np.percentile(valid, 99.5)), median + 6.0 * max(mad, 1e-12))
    peaks = response == scipy_ndimage.maximum_filter(response, size=3, mode="nearest")
    valid_mask = np.zeros(response.shape, dtype=bool)
    valid_mask[ys, xs] = True
    if exclusion_mask is not None:
        valid_mask &= ~exclusion_mask
    peak_y, peak_x = np.nonzero(peaks & valid_mask & (response >= threshold))
    order = np.argsort(response[peak_y, peak_x])[::-1]
    candidates: list[ParticleCandidate] = []
    centers: list[tuple[float, float, int]] = []
    height, width = data.shape
    for position in order:
        y, x = int(peak_y[position]), int(peak_x[position])
        diameter = int(_SMALL_LOG_SCALES[int(best_scale[y, x])][1])
        # 同一颗粒常在相邻尺度产生多个极大值；按颗粒直径做中心距离抑制。
        if any((x - cx) ** 2 + (y - cy) ** 2 <= (0.5 * max(diameter, other)) ** 2
               for cx, cy, other in centers):
            continue
        half = diameter // 2
        x0 = max(0, x - half)
        y0 = max(0, y - half)
        x1 = min(width, x0 + diameter)
        y1 = min(height, y0 + diameter)
        x0 = max(0, x1 - diameter)
        y0 = max(0, y1 - diameter)
        bbox = (x0, y0, x1, y1)
        candidates.append(_candidate(
            bbox, data.shape, config, area=diameter * diameter,
            response=float(response[y, x]), source=SMALL_LOG_SOURCE,
        ))
        centers.append((float(x), float(y), diameter))
    return candidates


def _local_dark_candidates(data, config, exclusion_mask, existing, limit):
    """Reserve small-particle proposals across the field using local dark curvature."""
    ys, xs = _valid_region(data.shape, config)
    if ys.start >= ys.stop or xs.start >= xs.stop:
        return []
    background = gaussian_lowpass(data, 8.0)
    floor = max(1e-6, 0.3 * float(np.median(background)))
    background = np.maximum(background, floor)
    responses = []
    for sigma, _ in _SMALL_LOG_SCALES:
        gxx = scipy_ndimage.gaussian_filter(data, sigma, order=(0, 2))
        gyy = scipy_ndimage.gaussian_filter(data, sigma, order=(2, 0))
        gxy = scipy_ndimage.gaussian_filter(data, sigma, order=(1, 1))
        # The smaller curvature favors compact dark minima over one-axis fringes.
        curvature = 0.5 * (gxx + gyy - np.hypot(gxx - gyy, 2 * gxy))
        responses.append(sigma ** 2 * curvature / background)
    stack = np.stack(responses)
    best_scale = np.argmax(stack, axis=0)
    response = np.max(stack, axis=0)
    peaks = response == scipy_ndimage.maximum_filter(response, size=3)
    if exclusion_mask is not None:
        peaks &= ~exclusion_mask
    tiles = []
    for top in range(ys.start, ys.stop, 128):
        for left in range(xs.start, xs.stop, 128):
            region = np.s_[top:min(top+128, ys.stop), left:min(left+128, xs.stop)]
            local = response[region]
            threshold = max(0.003 * config.focus_contrast_scale, float(np.percentile(local, 98.5)))
            rows, cols = np.nonzero(peaks[region] & (local >= threshold))
            order = np.argsort(local[rows, cols])[::-1]
            tiles.append([(top + int(rows[i]), left + int(cols[i])) for i in order])
    centers = []
    for particle in existing:
        x0, y0, x1, y1 = particle["bbox_xyxy_px"]
        centers.append(((x0+x1)/2, (y0+y1)/2))
    added = []
    for row in zip_longest(*tiles):
        for point in row:
            if point is None:
                continue
            y, x = point
            if any((x-cx)**2 + (y-cy)**2 <= 3**2 for cx, cy in centers):
                continue
            diameter = _SMALL_LOG_SCALES[int(best_scale[y, x])][1]
            x0, y0 = x - diameter//2, y - diameter//2
            bbox = (x0, y0, x0 + diameter, y0 + diameter)
            if x0 < 0 or y0 < 0 or bbox[2] > data.shape[1] or bbox[3] > data.shape[0]:
                continue
            added.append(_candidate(bbox, data.shape, config, area=diameter**2,
                                    response=response[y, x], source=LOCAL_DARK_SOURCE))
            centers.append((x, y))
            if len(added) == limit:
                return added
    return added


def _overlaps_existing(
    candidate: ParticleCandidate, existing: list[ParticleCandidate]
) -> bool:
    x0, y0, x1, y1 = candidate["bbox_xyxy_px"]
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    for item in existing:
        ex0, ey0, ex1, ey1 = item["bbox_xyxy_px"]
        # 小颗粒中心落入常规连通域或与已有小颗粒中心过近时视为同一候选。
        if ex0 <= cx < ex1 and ey0 <= cy < ey1:
            return True
        ecx, ecy = (ex0 + ex1) / 2.0, (ey0 + ey1) / 2.0
        radius = 0.4 * max(
            candidate["apparent_size_px"], item["apparent_size_px"]
        )
        if (cx - ecx) ** 2 + (cy - ecy) ** 2 <= radius * radius:
            return True
    return False


def detect_all_focus_candidates(
    all_focus: np.ndarray, config: ReconstructionConfig, *, exclusion_mask=None
) -> list[ParticleCandidate]:
    """生成完整本体、常规连通域和待复核的小目标候选。"""

    if scipy_ndimage is None:
        raise RuntimeError("全聚焦颗粒检测需要 scipy.ndimage")
    data = np.asarray(all_focus, dtype=np.float32)
    if data.ndim != 2:
        raise ValueError("全聚焦颗粒检测需要二维图像")
    if exclusion_mask is not None:
        exclusion_mask = np.asarray(exclusion_mask, dtype=bool)
        if exclusion_mask.shape != data.shape:
            raise ValueError("固定结构掩膜与全息图尺寸不一致")

    def center_is_allowed(item):
        if exclusion_mask is None:
            return True
        x0, y0, x1, y1 = item["bbox_xyxy_px"]
        return not exclusion_mask[(y0 + y1) // 2, (x0 + x1) // 2]

    bodies = []
    for bbox, area, score, center, diameter, polarity in propose_bodies(
        data, _valid_region(data.shape, config), config.particle_max_count, exclusion_mask,
        contrast_scale=config.focus_contrast_scale,
    ):
        record = _candidate(bbox, data.shape, config, area=area, response=score, source=BODY_SOURCE)
        record.update(body_seed_xy_px=center, body_polarity=polarity, body_scale_px=diameter)
        bodies.append(record)
    regular = [item for item in _detect_connected_components(data, config)
               if center_is_allowed(item)
               and not any(box_overlap(item["bbox_xyxy_px"], body["bbox_xyxy_px"]) > 0.65 for body in bodies)]
    small = _detect_small_log(data, config, exclusion_mask)
    reserved = config.particle_max_count // 3 if config.small_particle_local_search else 0
    global_limit = config.particle_max_count - reserved
    merged = bodies[:global_limit]
    small_neighbours = [item for item in merged if item["apparent_size_px"] < 12]
    # Give the recovered bodies priority, then fill the remaining budget from
    # both proposal streams. An exhausted stream does not reserve empty slots.
    for component, candidate in zip_longest(regular, small):
        if len(merged) >= global_limit:
            break
        if component is not None:
            merged.append(component)
            if component["apparent_size_px"] < 12:
                small_neighbours.append(component)
        if candidate is None or len(merged) >= global_limit:
            continue
        # Large-body overlaps are resolved on real reconstruction planes.
        if center_is_allowed(candidate) and not _overlaps_existing(candidate, small_neighbours):
            merged.append(candidate)
            small_neighbours.append(candidate)
    if reserved:
        merged.extend(_local_dark_candidates(data, config, exclusion_mask, merged, reserved))
    return merged

