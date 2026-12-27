"""预对焦形态学分割与 Tenengrad 阈值标定。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
import json

from PIL import Image, ImageDraw

from .backend import _array_module, _as_float, _as_host, np, scipy_ndimage
from .config import ReconstructionConfig
from .focus import _scaled_focus_window, sobel_tenengrad_variance
from .images import gaussian_lowpass, load_grayscale
from .output import map_png


# ========================== 预聚焦形态学与候选区域分类 ==========================
# 目的：在深度扫描前从背景校正图中分离小颗粒、基底和应排除的大结构。
# 高斯滤波、阈值与闭运算可在 GPU 完成；连通域元数据和审计输出在 CPU 生成。
@dataclass(slots=True)
class MorphologySegmentation:
    """以传感器像素坐标记录的预聚焦形态学结果。

    class_map 中 0 表示背景、1 表示颗粒候选、2 表示唯一边缘基底、3 表示未通过
    基底位置/唯一性规则的其他大结构。所有大结构都不会进入颗粒自动对焦。
    """

    class_map: np.ndarray
    contrast_threshold: float
    particle_components: list[dict[str, object]]
    substrate_components: list[dict[str, object]]
    excluded_large_components: list[dict[str, object]]
    ignored_component_count: int

    @property
    def particle_windows(self) -> list[tuple[int, int, int, int]]:
        return [tuple(component["focus_window_xyxy_px"]) for component in self.particle_components]


def _binary_dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    """使用方形结构元素膨胀掩码，不依赖 OpenCV，并支持 NumPy/CuPy。"""

    xp = _array_module(mask)
    source = xp.asarray(mask, dtype=bool)
    if radius <= 0:
        return source.copy()
    height, width = source.shape
    padded = xp.pad(source, radius, mode="constant", constant_values=False)
    result = xp.zeros_like(source)
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            result |= padded[dy:dy + height, dx:dx + width]
    return result


def _binary_erode(mask: np.ndarray, radius: int) -> np.ndarray:
    """使用方形结构元素腐蚀掩码，不依赖 OpenCV，并支持 NumPy/CuPy。"""

    xp = _array_module(mask)
    source = xp.asarray(mask, dtype=bool)
    if radius <= 0:
        return source.copy()
    height, width = source.shape
    padded = xp.pad(source, radius, mode="constant", constant_values=False)
    result = xp.ones_like(source)
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            result &= padded[dy:dy + height, dx:dx + width]
    return result


def _binary_close(mask: np.ndarray, radius: int) -> np.ndarray:
    """通过先膨胀后腐蚀，填补颗粒或基底二值轮廓中的小间隙。"""

    return _binary_erode(_binary_dilate(mask, radius), radius)


def segment_prefocus_regions(
    image: np.ndarray, config: ReconstructionConfig
) -> MorphologySegmentation:
    """在深度搜索前把校正图分成颗粒候选、基底和其他大结构。

    算法先移除缓慢变化的高斯背景，再阈值化绝对局部对比度，并用闭运算连接轮廓
    或条纹中的小间隙。紧凑连通域进入自动对焦；超过面积/跨度阈值的大物体仅作
    基底审计标注，避免其强边缘支配颗粒焦面。
    """

    xp = _array_module(image)
    data = xp.asarray(image, dtype=xp.float32)
    if data.ndim != 2:
        raise ValueError("形态学分割需要二维灰度图")
    height, width = data.shape
    smooth = gaussian_lowpass(data, config.morphology_blur_px)
    contrast = xp.abs(data - smooth) / xp.maximum(xp.abs(smooth), 1e-6)
    top = max(config.focus_exclude_top_px, config.focus_border_px)
    border = config.focus_border_px
    bottom = height - border if border else height
    right = width - border if border else width
    valid = contrast[top:bottom, border:right]
    if valid.size == 0:
        return MorphologySegmentation(
            np.zeros(data.shape, dtype=np.uint8), 0.0, [], [], [], 0
        )
    threshold = max(
        0.04,
        _as_float(xp.percentile(valid, config.morphology_threshold_percentile))
        * config.morphology_threshold_scale,
    )
    mask = _binary_close(contrast > threshold, config.morphology_close_radius_px)
    mask[:top] = False
    if border:
        mask[-border:] = False
        mask[:, :border] = False
        mask[:, -border:] = False
    mask = _as_host(mask)

    if scipy_ndimage is None:
        raise RuntimeError("形态学连通域加速需要 scipy.ndimage，请运行根目录 setup_environment.ps1")
    # 8 连通域标记、面积统计和包围框查找都在 SciPy 编译代码中完成，替代原先
    # 对每个前景像素执行的 Python DFS。这里只遍历连通域元数据，不再逐像素解释执行。
    labels, component_count = scipy_ndimage.label(
        mask, structure=np.ones((3, 3), dtype=np.uint8)
    )
    component_slices = scipy_ndimage.find_objects(labels, max_label=component_count)
    component_areas = np.bincount(labels.ravel(), minlength=component_count + 1)
    class_lut = np.zeros(component_count + 1, dtype=np.uint8)
    particle_regions: list[tuple[dict[str, object], int]] = []
    large_regions: list[tuple[dict[str, object], int]] = []
    ignored = 0
    for label_id, component_slice in enumerate(component_slices, 1):
        if component_slice is None:
            continue
        y_slice, x_slice = component_slice
        y0, y1 = int(y_slice.start), int(y_slice.stop)
        x0, x1 = int(x_slice.start), int(x_slice.stop)
        area = int(component_areas[label_id])
        if area < config.particle_min_area_px:
            ignored += 1
            continue
        bbox = (x0, y0, x1, y1)
        span = max(x1 - x0, y1 - y0)
        component: dict[str, object] = {
            "area_px": area,
            "bbox_xyxy_px": list(bbox),
            "span_px": span,
        }
        is_substrate = (
            area >= config.substrate_min_area_px
            or span >= config.substrate_min_span_px
        )
        if is_substrate:
            valid_left = border
            valid_right = width - border
            valid_top = top
            valid_bottom = height - border
            margin = config.substrate_edge_margin_px
            edge_contacts = []
            if x0 <= valid_left + margin:
                edge_contacts.append("left")
            if x1 >= valid_right - margin:
                edge_contacts.append("right")
            if y0 <= valid_top + margin:
                edge_contacts.append("top")
            if y1 >= valid_bottom - margin:
                edge_contacts.append("bottom")
            component["edge_contacts"] = edge_contacts
            large_regions.append((component, label_id))
        else:
            component.update({
                "classification": "particle_candidate",
                "autofocus_skipped": False,
                "focus_window_xyxy_px": list(
                    _scaled_focus_window(bbox, data.shape, config.focus_window_scale)
                ),
            })
            particle_regions.append((component, label_id))

    particle_regions.sort(key=lambda item: int(item[0]["area_px"]), reverse=True)
    if len(particle_regions) > config.particle_max_count:
        ignored += len(particle_regions) - config.particle_max_count
        particle_regions = particle_regions[:config.particle_max_count]
    particle_components = [item[0] for item in particle_regions]
    for _component, label_id in particle_regions:
        class_lut[label_id] = 1
    for candidate_id, component in enumerate(particle_components, 1):
        component["candidate_id"] = candidate_id

    # 每帧物理基底应当唯一并从图像一侧进入。优先选择只接触一条有效边的大连通域；
    # 若不存在，再允许接触多边的角部连通域。中央大物体不会被静默认作基底。
    edge_large_regions = [item for item in large_regions if item[0]["edge_contacts"]]
    edge_large_regions.sort(
        key=lambda item: (
            len(item[0]["edge_contacts"]) == 1,
            int(item[0]["area_px"]),
            int(item[0]["span_px"]),
        ),
        reverse=True,
    )
    selected_substrate = edge_large_regions[0] if edge_large_regions else None
    substrate_components: list[dict[str, object]] = []
    excluded_large_components: list[dict[str, object]] = []
    for component, label_id in large_regions:
        if selected_substrate is not None and component is selected_substrate[0]:
            class_lut[label_id] = 2
            component.update({
                "classification": "substrate",
                "substrate_id": 1,
                "edge_direction": "+".join(component["edge_contacts"]),
                "autofocus_skipped": True,
                "skip_reason": "single_edge_large_morphology_component",
            })
            substrate_components.append(component)
        else:
            class_lut[label_id] = 3
            component.update({
                "classification": "large_non_substrate",
                "autofocus_skipped": True,
                "skip_reason": (
                    "not_near_image_edge"
                    if not component["edge_contacts"]
                    else "additional_large_component_substrate_already_assigned"
                ),
            })
            excluded_large_components.append(component)
    class_map = class_lut[labels]
    return MorphologySegmentation(
        class_map, threshold, particle_components, substrate_components,
        excluded_large_components, ignored
    )


def save_morphology_segmentation(
    output_directory: str | Path,
    source_stem: str,
    corrected: np.ndarray,
    segmentation: MorphologySegmentation,
    config: ReconstructionConfig,
) -> dict[str, str]:
    """保存预聚焦彩色分类掩码、叠加预览图和可追溯 JSON 清单。"""

    destination = Path(output_directory)
    mask_name = "morphology_classes.png"
    overlay_name = "morphology_segmentation.png"
    manifest_name = "morphology_segmentation.json"
    class_rgb = np.zeros((*segmentation.class_map.shape, 3), dtype=np.uint8)
    class_rgb[segmentation.class_map == 1] = (0, 220, 0)
    class_rgb[segmentation.class_map == 2] = (255, 165, 0)
    class_rgb[segmentation.class_map == 3] = (180, 80, 220)
    Image.fromarray(segmentation.class_map).save(destination / mask_name)

    base = map_png(corrected, config, bit_depth=8)
    overlay_array = np.repeat(base[..., None], 3, axis=2)
    classified = segmentation.class_map > 0
    overlay_array[classified] = np.rint(
        0.62 * overlay_array[classified] + 0.38 * class_rgb[classified]
    ).astype(np.uint8)
    overlay = Image.fromarray(overlay_array)
    draw = ImageDraw.Draw(overlay)
    for component in segmentation.particle_components:
        x0, y0, x1, y1 = component["bbox_xyxy_px"]
        draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline=(0, 255, 0), width=2)
        draw.text((x0 + 2, y0 + 2), f"P{component['candidate_id']}", fill=(0, 255, 0))
    for component in segmentation.substrate_components:
        x0, y0, x1, y1 = component["bbox_xyxy_px"]
        draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline=(255, 165, 0), width=3)
        draw.text(
            (x0 + 3, y0 + 3), f"SUBSTRATE {component['edge_direction']}", fill=(255, 165, 0)
        )
    for component in segmentation.excluded_large_components:
        x0, y0, x1, y1 = component["bbox_xyxy_px"]
        draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline=(180, 80, 220), width=2)
        draw.text((x0 + 3, y0 + 3), "LARGE / NOT SUBSTRATE", fill=(180, 80, 220))
    overlay.save(destination / overlay_name)

    manifest = {
        "method": "prefocus_local_contrast_binary_closing_connected_components",
        "source": source_stem,
        "contrast_threshold": segmentation.contrast_threshold,
        "class_values": {
            "0": "background",
            "1": "particle_candidate",
            "2": "single_edge_substrate",
            "3": "large_non_substrate",
        },
        "particle_candidate_count": len(segmentation.particle_components),
        "substrate_count": len(segmentation.substrate_components),
        "substrate_rule": "at_most_one_large_component_near_a_valid_image_edge",
        "substrate_edge_margin_px": config.substrate_edge_margin_px,
        "ignored_component_count": segmentation.ignored_component_count,
        "particle_candidates": segmentation.particle_components,
        "substrates": segmentation.substrate_components,
        "excluded_large_component_count": len(segmentation.excluded_large_components),
        "excluded_large_components": segmentation.excluded_large_components,
        "class_mask": mask_name,
        "overlay": overlay_name,
    }
    (destination / manifest_name).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {"mask": mask_name, "overlay": overlay_name, "manifest": manifest_name}


# ========================== Tenengrad 阈值标定与统计 ==========================
# 目的：用人工标注的清晰/离焦样本求固定绝对阈值，并报告灵敏度、特异度和 AUC。
# 该阈值用于跨帧一致判定，避免每幅图都强制选出一个“相对最清晰”平面。
def measure_tenengrad_calibration_image(
    image_path: str | Path,
    config: ReconstructionConfig,
    roi_mode: str = "auto",
) -> dict[str, object]:
    """使用生产流程相同的指标测量一张已标注标定图。

    auto 会重复形态学候选检测并取最大 ROI Tenengrad，与清晰平面判定一致；
    whole_image 只适用于紧密裁剪的单颗粒图，不能用于带文字、方框或比例尺的图。
    """

    if roi_mode not in {"auto", "whole_image"}:
        raise ValueError("Tenengrad 标定 ROI 模式必须为 auto 或 whole_image")
    source = Path(image_path)
    image = load_grayscale(source)
    if roi_mode == "whole_image":
        score = sobel_tenengrad_variance(image)
        return {
            "path": str(source.resolve()),
            "score": score,
            "roi_mode": roi_mode,
            "roi_count": 1,
            "roi_scores": [score],
            "status": "ok",
        }

    segmentation = segment_prefocus_regions(image, config)
    roi_scores = []
    for x0, y0, x1, y1 in segmentation.particle_windows:
        roi_scores.append(sobel_tenengrad_variance(image[y0:y1, x0:x1]))
    return {
        "path": str(source.resolve()),
        "score": max(roi_scores) if roi_scores else None,
        "roi_mode": roi_mode,
        "roi_count": len(roi_scores),
        "roi_scores": roi_scores,
        "substrate_count": len(segmentation.substrate_components),
        "excluded_large_component_count": len(segmentation.excluded_large_components),
        "status": "ok" if roi_scores else "no_particle_candidate",
    }


def _tenengrad_binary_metrics(
    clear_scores: np.ndarray, defocused_scores: np.ndarray, threshold: float
) -> dict[str, object]:
    true_positive = int(np.count_nonzero(clear_scores >= threshold))
    false_negative = int(clear_scores.size - true_positive)
    false_positive = int(np.count_nonzero(defocused_scores >= threshold))
    true_negative = int(defocused_scores.size - false_positive)
    sensitivity = true_positive / clear_scores.size
    specificity = true_negative / defocused_scores.size
    return {
        "true_positive": true_positive,
        "false_negative": false_negative,
        "false_positive": false_positive,
        "true_negative": true_negative,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "balanced_accuracy": 0.5 * (sensitivity + specificity),
    }


def calibrate_tenengrad_threshold(
    clear_scores: Sequence[float],
    defocused_scores: Sequence[float],
    target_specificity: float = 0.95,
) -> dict[str, object]:
    """从独立标注样本中选择固定 Tenengrad 阈值。

    先筛选满足目标特异度的阈值，再依次按灵敏度和平衡准确率排序，使“误判为清晰”
    的概率可以显式控制，而不是优化不透明的扫描内相对分数。
    """

    clear = np.asarray(clear_scores, dtype=np.float64)
    defocused = np.asarray(defocused_scores, dtype=np.float64)
    if clear.ndim != 1 or defocused.ndim != 1 or not clear.size or not defocused.size:
        raise ValueError("清晰和失焦标定集都必须至少有一个有效分数")
    if not np.all(np.isfinite(clear)) or not np.all(np.isfinite(defocused)):
        raise ValueError("Tenengrad 标定分数包含无效数值")
    if not 0 < target_specificity <= 1:
        raise ValueError("目标特异度必须在 0 到 1 之间")

    unique = np.unique(np.concatenate((clear, defocused)))
    candidates = [float(np.nextafter(unique[0], -np.inf))]
    candidates.extend(float((left + right) / 2.0) for left, right in zip(unique[:-1], unique[1:]))
    candidates.append(float(np.nextafter(unique[-1], np.inf)))
    evaluations = []
    for threshold in candidates:
        metrics = _tenengrad_binary_metrics(clear, defocused, threshold)
        evaluations.append({"threshold": threshold, **metrics})
    eligible = [item for item in evaluations if float(item["specificity"]) >= target_specificity]
    best = max(
        eligible,
        key=lambda item: (
            float(item["sensitivity"]),
            float(item["balanced_accuracy"]),
            float(item["specificity"]),
            -float(item["threshold"]),
        ),
    )
    pairwise = clear[:, None] - defocused[None, :]
    roc_auc = float((np.count_nonzero(pairwise > 0) + 0.5 * np.count_nonzero(pairwise == 0)) / pairwise.size)

    def distribution(values: np.ndarray) -> dict[str, object]:
        percentiles = np.percentile(values, [0, 5, 25, 50, 75, 95, 100])
        return {
            "count": int(values.size),
            "minimum": float(percentiles[0]),
            "p05": float(percentiles[1]),
            "p25": float(percentiles[2]),
            "median": float(percentiles[3]),
            "p75": float(percentiles[4]),
            "p95": float(percentiles[5]),
            "maximum": float(percentiles[6]),
            "mean": float(np.mean(values)),
            "standard_deviation": float(np.std(values)),
        }

    warnings = []
    if roc_auc < 0.8:
        warnings.append("clear_and_defocused_scores_overlap_strongly")
    if float(best["sensitivity"]) < 0.8:
        warnings.append("target_specificity_causes_low_clear_image_sensitivity")
    return {
        "method": "fixed_absolute_sobel_tenengrad_threshold",
        "selection_rule": "maximize_sensitivity_subject_to_target_specificity",
        "target_specificity": target_specificity,
        "recommended_threshold": float(best["threshold"]),
        "metrics_at_recommended_threshold": {
            key: value for key, value in best.items() if key != "threshold"
        },
        "roc_auc": roc_auc,
        "clear_distribution": distribution(clear),
        "defocused_distribution": distribution(defocused),
        "warnings": warnings,
    }



