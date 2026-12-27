"""单帧完整重建流水线及批处理汇总输出。"""

from __future__ import annotations

from .cancellation import check_cancelled

from pathlib import Path
from collections import Counter
from tempfile import TemporaryDirectory
from typing import Callable, Sequence
import csv
import json
import math

from PIL import Image, ImageDraw
from workspace_gpu import release_cupy_work_cache
from workspace_image import inspect_image, describe_array

from .backend import _as_float, _as_host, cp, np
from .candidate_detection import LOCAL_DARK_SOURCE, SMALL_PARTICLE_SOURCES, ParticleCandidate, detect_all_focus_candidates
from .config import ReconstructionConfig
from .focus import (
    _batched_roi_focus_curves,
    _focus_image,
    _focus_metric_batch_device,
    _particle_clarity_batch_device,
    _roi_focus_metrics_batch,
    _scaled_focus_window,
    _shared_refinement_curves,
    _tile_focus_scores_batch,
)
from .images import correct_background, load_grayscale
from .morphology import MorphologySegmentation, save_morphology_segmentation, segment_prefocus_regions
from .off_axis import demodulate_off_axis
from .output import (
    AsyncImageWriter,
    group_accepted_particles_by_focus_depth,
    map_png,
    normalize_for_save,
    safe_depth_name,
    save_annotated_plane,
    save_image,
    save_particle_crop,
    save_reconstructed_image,
    publish_particle_crops,
)
from .particle_bodies import BODY_SOURCE, body_boundary_tenengrad, box_overlap, review_particle_instances
from .particles import (
    INTERIOR_BRIGHT_BACKGROUND_FRACTION,
    INTERIOR_MAX_BRIGHT_FRACTION,
    _fine_depths_around,
    evaluate_particle_peak,
    fit_focus_peak_substep,
    measure_focused_particle,
    review_focused_candidate_morphology,
    select_clear_particle_planes,
    select_clear_particle_planes_absolute,
    write_focused_particle_measurements,
)
from .propagation import AngularSpectrumReconstructor, DustCalibration, correct_dust_field
from .phase_data import UNWRAP_ARRAY, UNWRAP_DISPLAY, UNWRAP_METADATA, save_phase_bundle, unwrap_phase_bundle
from .vibration import VibrationModel, load_vibration_model
from .residual_focus import ResidualFocus, ResidualReferences, load_residual_references
from .substrate_mask import contour_overlaps_substrate
from .substrate_reference import SubstrateReference, build_substrate_reference, first_sequence_frame, tracked_substrate_mask


# ============================= 单帧完整重建流水线 =============================
# 目的：串联读取、校正、预分割、粗细深度传播、自动对焦、颗粒测量及全部结果输出。
# 此函数负责控制数据何时留在 GPU、何时回主机，并把实际后端和显存预算写入摘要。
def reconstruct_file(
    hologram_path: str | Path,
    output_root: str | Path,
    config: ReconstructionConfig,
    background: np.ndarray | None = None,
    progress: Callable[[int, int, float], None] | None = None,
    dust_calibration: DustCalibration | None = None,
    dark: np.ndarray | None = None,
    sensor_field: np.ndarray | None = None,
    backend_callback: Callable[[str], None] | None = None,
    *,
    candidate_provider: Callable[[np.ndarray, np.ndarray | None, Path, bool],
                                 list[ParticleCandidate]] | None = None,
    unwrap_progress: Callable[[int, int, float, float, str], None] | None = None,
    coarse_only: bool = False,
    vibration_model: VibrationModel | None = None,
    residual_references: ResidualReferences | None = None,
    particle_review=None,
    substrate_reference: SubstrateReference | None = None,
) -> dict[str, object]:
    """对单张全息图完成校正，并在配置的 z 范围内执行完整重建与结果输出。"""

    check_cancelled()
    config.validate()
    if config.residual_focus and (sensor_field is not None or vibration_model is not None):
        raise ValueError("残差对焦需要对目标与背景执行同一相机预处理，请关闭外部复场与传播前振动模型。")
    if config.residual_focus and residual_references is None:
        residual_references = load_residual_references(config, [hologram_path])
    off_axis = config.hologram_mode == "off_axis"
    if off_axis and (sensor_field is not None or vibration_model is not None):
        raise ValueError("离轴模式从原始干涉图解调，请移除外部复场或灰度振动模型。")
    source = Path(hologram_path)
    input_image = inspect_image(source)
    print(f"[输入图像] {input_image.width}x{input_image.height}, "
          f"{input_image.dtype}, {input_image.channels} 通道, "
          f"文件 {input_image.file_bytes} 字节", flush=True)
    frame = load_grayscale(source)
    substrate_mode = config.substrate_mask_mode
    frame_substrate_mask = None
    if substrate_mode != "off":
        if substrate_reference is None:
            substrate_reference = build_substrate_reference(first_sequence_frame(source), config,
                                                            background=background, dark=dark)
        if substrate_reference.mask.shape != frame.shape:
            raise ValueError("首帧基底参考与待处理全息图尺寸不一致")
        frame_substrate_mask = tracked_substrate_mask(substrate_reference, source, frame,
                                                      background=background, dark=dark)
    if vibration_model is None:
        vibration_model = load_vibration_model(config.vibration_model_path)
    vibration_index = None
    vibration_provenance = None
    total_background = False
    if vibration_model is not None:
        if sensor_field is not None or config.dust_correction_enabled:
            raise ValueError("振动模型只适用于原始灰度输入，不与外部复场或灰尘复场校正混用。")
        vibration_index = vibration_model.index_for(source, config.vibration_target_first_frame)
        total_background = vibration_model.forecast_end is not None
        if total_background:
            if background is not None:
                raise ValueError("预测模型已包含静态背景，请清空另选的背景图，以免重复校正。")
            if frame.shape != vibration_model.shape:
                raise ValueError(f"原图尺寸 {frame.shape} 与预测背景 {vibration_model.shape} 不一致。")
        else:
            frame = vibration_model.subtract(frame,vibration_index)
        vibration_provenance = vibration_model.provenance()
    exclusion_mask = None
    if config.particle_exclusion_mask_path:
        with Image.open(config.particle_exclusion_mask_path) as mask_image:
            exclusion_mask = np.asarray(mask_image.convert("L")) >= 128
        if exclusion_mask.shape != frame.shape:
            raise ValueError(f"固定结构掩膜尺寸 {exclusion_mask.shape} 与全息图 {frame.shape} 不一致")
    reconstructor = AngularSpectrumReconstructor(frame.shape, config)
    print(f"[计算后端] {reconstructor.backend_description()}", flush=True)
    if backend_callback:
        backend_callback(reconstructor.backend_description())
    xp = cp if reconstructor.use_gpu else np
    corrected_field: object | None = None
    off_axis_metadata = None
    corrected_device: object
    if sensor_field is not None:
        sensor_field = xp.asarray(sensor_field)
        if (sensor_field.shape != frame.shape or not xp.iscomplexobj(sensor_field)
                or not bool(_as_float(xp.all(xp.isfinite(sensor_field))))):
            raise ValueError("sensor_field 必须是与输入图同尺寸、已完成相机校正的有限复场")
    if off_axis:
        corrected_field, off_axis_metadata = demodulate_off_axis(
            xp.asarray(frame), config, background=background, dark=dark, workers=reconstructor.fft_workers,
        )
        corrected_device = (xp.abs(corrected_field) ** 2).astype(xp.float32)
        fx, fy = off_axis_metadata["carrier_xy_cpp"]
        print(f"[离轴解调] 载波 ({fx:.6f}, {fy:.6f}) 周期/像素，"
              f"旁带半径 {off_axis_metadata['radius_cpp']:.6f} 周期/像素", flush=True)
    elif config.dust_correction_enabled:
        if dust_calibration is None:
            raise ValueError("已启用灰尘复场校正，但没有可用的灰尘校准数据")
        corrected_field = correct_dust_field(
            frame, dust_calibration, config, dark, _return_device=reconstructor.use_gpu,
            sensor_field=sensor_field,
        )
        corrected_field = xp.asarray(corrected_field, dtype=xp.complex64)
        corrected_device = (xp.abs(corrected_field) ** 2).astype(xp.float32)
    elif sensor_field is not None:
        corrected_field = sensor_field.astype(xp.complex64)
        corrected_device = (xp.abs(corrected_field) ** 2).astype(xp.float32)
    else:
        device_frame = xp.asarray(frame, dtype=xp.float32)
        device_background = None if background is None else xp.asarray(background, dtype=xp.float32)
        corrected_device = correct_background(
            device_frame,
            device_background,
            mode=config.correction_mode,
            strength=config.background_strength,
            background_blur_px=config.background_blur_px,
            dark=dark,
        )
        if total_background:
            x,y,w,h = vibration_model.roi
            roi = np.s_[y:y+h,x:x+w]
            predicted = xp.asarray(vibration_model.background(vibration_index))
            residual = device_frame[roi]-predicted
            # The observed and modeled count maps share the camera offset.
            # A unit reference preserves signed intensity contrast before the square root.
            scale = max(float(np.median(vibration_model.mean)),1.)
            model_corrected = xp.maximum(1.+residual/scale,1e-6)
            taper = xp.asarray(vibration_model.taper)
            corrected_device[roi] = (1-taper)*corrected_device[roi]+taper*model_corrected
        del device_frame, device_background
    corrected = _as_host(corrected_device)
    frame_output = Path(output_root) / source.stem
    frame_output.mkdir(parents=True, exist_ok=True)
    pair_root = frame_output / "pair_scientific"
    pair_manifest = pair_root / "manifest.json"
    if not coarse_only:
        pair_manifest.unlink(missing_ok=True)
    prelabel_manifest = frame_output / "focus_prelabel_planes.json"
    prelabel_manifest.unlink(missing_ok=True)
    if config.output_quantity == "phase":
        (frame_output / "scientific_phase" / "manifest.json").unlink(missing_ok=True)
    phase_exports: list[dict[str, object]] = []
    phase_export_context = {
        "source_path": str(source),
        "background_reference_supplied": background is not None or total_background,
        "dark_correction_applied": bool(dark is not None and sensor_field is None),
        "sample_complex_field_supplied": sensor_field is not None,
        "off_axis_demodulation": off_axis_metadata,
        "dust_corrected": config.dust_correction_enabled,
        "dust_multiplane_calibration": bool(dust_calibration and dust_calibration.used_multiplane_phase_retrieval),
        "vibration_background": vibration_provenance,
    }
    best_complex_plane = None
    save_image(frame_output / f"{source.stem}_background_corrected.png", map_png(corrected, config))

    # 在传播任何深度前确定允许进入 z 搜索的 ROI。大形态学连通域会作为基底保留
    # 在审计结果中，但不计算焦点曲线，防止基底边缘抢占颗粒的最佳焦面。
    segmentation: MorphologySegmentation | None = None
    morphology_files: dict[str, str] = {}
    if config.prefocus_morphology_enabled:
        segmentation = segment_prefocus_regions(corrected_device, config)
        morphology_files = save_morphology_segmentation(
            frame_output, source.stem, corrected, segmentation, config
        )
        # 预对焦分割仅用于基底/大结构审计。颗粒候选统一从人工验证更可靠的
        # ALL_FOCUS 图提取，避免传感器面全息条纹替代真实颗粒位置。
        windows: list[tuple[int, int, int, int]] = []
    else:
        windows = []

    if corrected_field is None:
        reconstructor.prepare(corrected_device)
    else:
        reconstructor.prepare_field(corrected_field)
    frame_shape = frame.shape
    processing_image = describe_array(frame).as_dict()
    del frame, corrected, corrected_device, corrected_field
    residual = None
    if config.residual_focus:
        residual = ResidualFocus(reconstructor, residual_references, source, background, dark, off_axis_metadata)
        residual_dir = frame_output / "residual_focus"
        residual_dir.mkdir(exist_ok=True)
    depths = config.depths_mm()
    eligible = config.focus_eligible(depths)
    reference_eligible = eligible if np.any(eligible) else np.ones(depths.shape, dtype=bool)
    focus_quantity = config.focus_quantity
    tenengrad_threshold = config.effective_tenengrad_threshold
    physics_metadata = {
        "input_image": input_image.as_dict(),
        "processing_image": processing_image,
        "input_memory_plan": reconstructor.input_memory_plan,
        "algorithm_version": config.algorithm_version,
        "vibration_background": vibration_provenance,
        "vibration_model_frame_index": vibration_index,
        "coarse_only": coarse_only,
        "focus_quantity": focus_quantity,
        "focus_contrast_scale": config.focus_contrast_scale,
        "interior_bright_background_fraction": INTERIOR_BRIGHT_BACKGROUND_FRACTION ** config.focus_contrast_scale,
        "interior_max_bright_fraction": INTERIOR_MAX_BRIGHT_FRACTION,
        "particle_exclusion_mask_path": config.particle_exclusion_mask_path or None,
        "particle_overlap_axial_resolution_mm": config.particle_overlap_axial_resolution_mm,
        "autofocus_half_space": config.autofocus_half_space,
        "focus_object_model": config.focus_object_model,
        "amplitude_focus_calibrated": config.amplitude_focus_calibrated,
        "depth_is_calibrated_physical_position": False,
        "reference_plane_fallback": not bool(np.any(eligible)),
        "hologram_mode": config.hologram_mode,
        "off_axis_demodulation": off_axis_metadata,
        "sensor_field_source": ("off_axis_fourier_sideband" if off_axis else
                                "supplied_complex_field" if sensor_field is not None else
                                "intensity_zero_phase_approximation"),
        "dust_correction_is_zero_phase_approximation": bool(config.dust_correction_enabled and sensor_field is None),
        "dust_calibration_propagation_sampling": dust_calibration.propagation_sampling if dust_calibration else None,
        "propagation_sampling": reconstructor.sampling_diagnostics(float(np.max(np.abs(depths)))),
        "z_definition": "signed propagation from configured equivalent input plane; optical geometry and origin require calibration",
    }
    if residual is not None:
        physics_metadata["residual_focus"] = residual.metadata
    rows: list[dict[str, object]] = []
    clarity_scores: list[float] = []
    focus_scores: list[float] = []
    best_index = -1
    best_score = -math.inf
    best_plane: object | None = None
    all_focus_device = xp.zeros(frame_shape, dtype=xp.float32)
    tile_best = xp.full((math.ceil(frame_shape[0] / 64), math.ceil(frame_shape[1] / 64)), -xp.inf)
    tenengrad_curves = np.zeros((len(windows), len(depths)), dtype=np.float64)
    wavelet_curves = np.zeros_like(tenengrad_curves)
    processed_layers = 0
    # Rounded depth filenames can collide at very small steps. Preserve write
    # order for those scans, and use two encoders for independent outputs.
    scan_workers = 1
    if config.save_all_planes and len({safe_depth_name(z) for z in depths}) == len(depths):
        scan_workers = 2
    with AsyncImageWriter(max_pending=4, workers=scan_workers) as image_writer:
        for batch_depths, fields in reconstructor.propagate_field_batches_device(
            depths, workspace_factor=6.0 if residual is not None else 4.0
        ):
            check_cancelled()
            cropped_fields = reconstructor._crop_field_device(fields)
            physical_planes = _focus_image(cropped_fields, focus_quantity)
            focus_planes = residual.focus_planes(physical_planes, batch_depths) if residual is not None else physical_planes
            batch_count = len(batch_depths)
            batch_start = processed_layers
            batch_stop = batch_start + batch_count
            batch_eligible = eligible[batch_start:batch_stop]

            # 两个全图指标在设备端对整批深度矢量化，再合并成一次小型主机传输。
            batch_global_scores = _as_host(xp.stack((
                _focus_metric_batch_device(
                    focus_planes, config.focus_exclude_top_px, config.focus_border_px
                ),
                _particle_clarity_batch_device(
                    focus_planes, config.focus_exclude_top_px, config.focus_border_px
                ),
            ), axis=0)).astype(np.float64, copy=False)

            if config.prefocus_morphology_enabled and windows:
                batch_tenengrad, batch_wavelet = _roi_focus_metrics_batch(
                    focus_planes, windows
                )
                batch_tenengrad[:, ~batch_eligible] = 0.0
                batch_wavelet[:, ~batch_eligible] = 0.0
                tenengrad_curves[:, batch_start:batch_stop] = batch_tenengrad
                wavelet_curves[:, batch_start:batch_stop] = batch_wavelet

            tile_scores_batch = _tile_focus_scores_batch(focus_planes)
            reconstructor._record_gpu_memory_peak()
            for local_index, (depth, field, focus_plane) in enumerate(
                zip(batch_depths, fields, focus_planes)
            ):
                check_cancelled()
                global_index = batch_start + local_index
                index = global_index + 1
                z_mm = float(depth)
                if particle_review is not None and batch_eligible[local_index]:
                    particle_review.observe(z_mm, _as_host(focus_plane), config)
                score = float(batch_global_scores[0, local_index])
                clarity_score = float(batch_global_scores[1, local_index])
                if config.output_quantity == "amplitude":
                    plane = xp.sqrt(physical_planes[local_index]) if focus_quantity == "intensity" else physical_planes[local_index]
                elif config.output_quantity == "intensity":
                    plane = physical_planes[local_index] if focus_quantity == "intensity" else xp.square(physical_planes[local_index])
                else:
                    plane = reconstructor._to_quantity_device(field, z_mm)
                filename = (
                    f"{source.stem}_{safe_depth_name(z_mm)}_{config.output_quantity}.png"
                )
                rows.append({
                    "depth_mm": z_mm,
                    "focus_score": score,
                    "particle_clarity_raw": clarity_score,
                    "plane_file": filename if config.save_all_planes else "",
                })
                clarity_scores.append(clarity_score)
                focus_scores.append(score)
                if reference_eligible[global_index]:
                    tile_scores = tile_scores_batch[local_index]
                    improved = tile_scores > tile_best
                    pixel_improved = xp.repeat(xp.repeat(improved, 64, axis=0), 64, axis=1)
                    pixel_improved = pixel_improved[: frame_shape[0], : frame_shape[1]]
                    all_focus_device = xp.where(
                        pixel_improved, focus_plane, all_focus_device
                    )
                    tile_best = xp.maximum(tile_best, tile_scores)
                if reference_eligible[global_index] and score > best_score:
                    best_index = global_index
                    best_score = score
                    if residual is None:
                        best_plane = plane.copy()
                        if config.output_quantity == "phase":
                            best_complex_plane = cropped_fields[local_index].copy()
                if config.save_all_planes:
                    if residual is not None:
                        name = f"{safe_depth_name(z_mm)}_detection.png"
                        image_writer.submit(save_image, residual_dir / name,
                                            normalize_for_save(focus_plane, 0, 100, 8, fixed_range=(0, 1)))
                    if config.output_quantity == "phase":
                        bundle_dir = frame_output / "scientific_phase" / f"plane_{index:05d}_{safe_depth_name(z_mm)}"
                        phase_exports.append({"kind": "scan_plane", "z_mm": z_mm,
                                              "directory": str(bundle_dir.resolve())})
                        image_writer.submit(
                            save_phase_bundle, bundle_dir,
                            _as_host(cropped_fields[local_index]).copy(), z_mm, config,
                            preview_path=frame_output / f"{Path(filename).stem}_display.png",
                            **phase_export_context,
                        )
                    mapped = map_png(plane, config, wrapped_phase=config.output_quantity == "phase")
                    image_writer.submit(
                        save_reconstructed_image,
                        frame_output / filename,
                        mapped,
                        config.pixel_size_um,
                        config.scale_bar_enabled,
                        config.scale_bar_fraction,
                    )
                if progress:
                    progress(index, len(depths), z_mm)
            processed_layers = batch_stop
            del tile_scores_batch, focus_planes, physical_planes, cropped_fields, fields
            del field, focus_plane, plane

    # z=0 是相机记录的传感器全息图，不是传播后的物平面。原始尖锐条纹容易主导
    # 梯度指标，使自动结果错误集中在 z=0；只要扫描中存在有效非零深度，就按配置
    # 排除传感器面附近区域，但仍允许保存该层供人工查看。
    focus_array = np.asarray(focus_scores, dtype=np.float64)
    if best_index < 0:
        raise RuntimeError("深度扫描没有生成有效重建平面")
    if residual is None:
        best_plane = _as_host(best_plane)
        if best_complex_plane is not None:
            best_complex_plane = _as_host(best_complex_plane)
    all_focus = _as_host(all_focus_device)
    del all_focus_device, tile_best
    if reconstructor.use_gpu and cp.get_default_memory_pool().free_bytes() >= 1024**3:
        release_cupy_work_cache(cp)
    all_focus_name = f"{source.stem}_ALL_FOCUS_{'residual' if residual is not None else focus_quantity}.png"
    all_focus_png = (map_png(all_focus, config) if residual is None else
                     normalize_for_save(all_focus, 0, 100, 8, fixed_range=(0, 1)))
    save_image(frame_output / all_focus_name, all_focus_png)
    del all_focus_png
    check_cancelled()
    substrate_mask = None
    if substrate_mode != "off":
        mask = frame_substrate_mask
        mask_name = "substrate_mask.png"
        save_image(frame_output / mask_name, mask.astype(np.uint8) * 255)
        masked_pixels = int(mask.sum())
        physics_metadata["substrate_mask"] = {
            "mode_requested": substrate_mode,
            **substrate_reference.metadata(),
            "file": mask_name,
            "masked_pixels": masked_pixels,
            "masked_fraction": masked_pixels / mask.size,
            "mask_pixels_added_from_reference": int(np.count_nonzero(mask & ~substrate_reference.mask)),
            "mask_pixels_removed_from_reference": int(np.count_nonzero(substrate_reference.mask & ~mask)),
            "scope": "particle_candidates_and_measured_contours",
        }
        if masked_pixels:
            substrate_mask = mask
            exclusion_mask = mask if exclusion_mask is None else (exclusion_mask | mask)
    if particle_review is not None:
        candidate_records = particle_review.propose(all_focus, exclusion_mask, config)
    elif candidate_provider is not None:
        candidate_records = candidate_provider(all_focus, exclusion_mask, frame_output, reconstructor.use_gpu)
    elif exclusion_mask is None:
        candidate_records = detect_all_focus_candidates(all_focus, config)
    else:
        candidate_records = detect_all_focus_candidates(all_focus, config, exclusion_mask=exclusion_mask)
    if substrate_mask is not None:
        # Apply the same final center test to third-party proposals and native bodies.
        def outside_substrate(item):
            x0, y0, x1, y1 = item["bbox_xyxy_px"]
            return not substrate_mask[(y0 + y1) // 2, (x0 + x1) // 2]

        candidate_records = [item for item in candidate_records if outside_substrate(item)]
    check_cancelled()
    windows = [tuple(item["focus_window_xyxy_px"]) for item in candidate_records]
    # ALL_FOCUS 在完成粗扫后才产生，因此用共享批次为最终候选补算一次完整 ROI
    # 曲线。这样候选定位始终来自同一可靠图像，小颗粒也不会受传感器面环纹影响。
    tenengrad_curves, wavelet_curves = _batched_roi_focus_curves(
        reconstructor, depths, windows, eligible, residual=residual
    )
    plane_tenengrad_scores = (
        np.max(tenengrad_curves, axis=0)
        if len(windows)
        else np.zeros(len(depths), dtype=np.float64)
    )

    # Haar 高频细节方差是主要、可解释的颗粒对焦指标。粗扫峰值相同的候选共享一套
    # 细扫传播栈，避免每个颗粒单独重复整幅图的 FFT，大幅降低细扫计算量。
    coarse_results: list[dict[str, object]] = []
    refinement_groups: dict[tuple[int, ...], list[int]] = {}
    for particle_index, window in enumerate(windows, 1):
        check_cancelled()
        curve_index = particle_index - 1
        candidate = candidate_records[curve_index]
        is_small = candidate["source"] in SMALL_PARTICLE_SOURCES
        primary_curve = (
            tenengrad_curves[curve_index] if is_small else wavelet_curves[curve_index]
        )
        candidate_eligible = eligible
        if "axial_seed_mm" in candidate:
            candidate_eligible = eligible & (np.abs(depths - candidate["axial_seed_mm"]) <= 2 * abs(config.z_step_mm) + 1e-9)
        result = evaluate_particle_peak(primary_curve, depths, candidate_eligible, config)
        result["focus_metric"] = "tenengrad" if is_small else "haar_wavelet"
        coarse_results.append(result)
        peak_indices = tuple(sorted(result["competing_peak_indices"]))
        refinement_groups.setdefault(peak_indices, []).append(curve_index)

    fine_curves: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    fine_group_depths = []
    fine_unique_count = 0
    if coarse_only:
        # Reuse only sampled coarse layers for peak and morphology review.
        # Screening must never propagate a refined or fitted substep depth.
        for curve_index in range(len(windows)):
            fine_curves[curve_index] = (
                depths, eligible, wavelet_curves[curve_index], tenengrad_curves[curve_index]
            )
    for coarse_peak_indices, member_indices in ([] if coarse_only else refinement_groups.items()):
        # Refine all competing coarse peaks, including remote and mirror peaks.
        # A local scan around only one peak cannot establish global uniqueness.
        check_cancelled()
        fine_depths = np.unique(np.concatenate([
            _fine_depths_around(float(depths[i]), config) for i in coarse_peak_indices
        ]))
        fine_group_depths.append((member_indices, fine_depths))
    if fine_group_depths:
        fine_curves, fine_unique_count = _shared_refinement_curves(
            reconstructor, windows, fine_group_depths, residual=residual)

    particles = []
    reason_names = {
        "scan_boundary": "refine_scan_boundary",
        "ambiguous_second_peak": "ambiguous_refine_peak",
    }
    valid_coarse = np.flatnonzero(eligible)
    for curve_index, window in enumerate(windows):
        check_cancelled()
        coarse = coarse_results[curve_index]
        fine_depths, fine_eligible, fine_wavelet, fine_tenengrad = fine_curves[curve_index]
        primary_fine_curve = (
            fine_tenengrad if coarse["focus_metric"] == "tenengrad" else fine_wavelet
        )
        refined = evaluate_particle_peak(primary_fine_curve, fine_depths, fine_eligible, config,
                                         max_gap_mm=1.5*(abs(config.z_step_mm) if coarse_only
                                                         else config.effective_fine_step_mm))
        fit = fit_focus_peak_substep(
            primary_fine_curve, fine_depths, int(refined["peak_index"]),
            config.autofocus_fit_points, eligible=fine_eligible,
            max_gap_mm=1.5*config.effective_fine_step_mm,
        )
        if coarse_only:
            fit.update(depth_mm=float(refined["depth_mm"]), substep_fit_success=False,
                       substep_fit_reason="disabled_for_coarse_screening")
        tenengrad_best = (int(valid_coarse[np.argmax(tenengrad_curves[curve_index, eligible])])
                          if len(valid_coarse) else 0)
        # 峰顶用细扫定位，峰显著性用整个有效粗扫的均值作基线。峰顶附近的局部
        # 均值会把正常宽峰误判为平坦，尤其是细扫范围随粗扫步长缩小时。
        primary_coarse_curve = (tenengrad_curves[curve_index]
                                if coarse["focus_metric"] == "tenengrad" else wavelet_curves[curve_index])
        coarse_baseline = float(np.mean(primary_coarse_curve[valid_coarse])) if len(valid_coarse) else 0.0
        peak_over_baseline = float(refined["peak_score"]) / max(coarse_baseline, 1e-12)
        rejection_reasons = [
            reason_names.get(str(reason), f"refine_{reason}")
            for reason in refined["rejection_reasons"]
            if reason != "weak_peak_over_mean"
        ]
        if (config.particle_peak_mode == "thresholded"
                and peak_over_baseline < config.particle_peak_mean_ratio):
            rejection_reasons.append("weak_peak_over_coarse_baseline")
        # 在去除重复拒绝原因的同时保持首次出现顺序，便于结果稳定比较和人工审计。
        rejection_reasons = list(dict.fromkeys(rejection_reasons))
        fine_peak_index = int(refined["peak_index"])
        absolute_tenengrad = float(fine_tenengrad[fine_peak_index])
        tenengrad_clear = absolute_tenengrad >= tenengrad_threshold
        if config.focus_object_model == "transparent_phase" and not config.amplitude_focus_calibrated:
            rejection_reasons.append(f"transparent_phase_{focus_quantity}_focus_not_calibrated")
        if not bool(config.focus_eligible([fit["depth_mm"]])[0]):
            rejection_reasons.append("fitted_depth_outside_allowed_region")
        x0, y0, x1, y1 = window
        particle = {
            "particle_id": curve_index + 1,
            "window_xyxy_px": list(window),
            "window_size_px": [x1 - x0, y1 - y0],
            "focus_window_scale": config.focus_window_scale,
            "candidate_bbox_xyxy_px": list(
                candidate_records[curve_index]["bbox_xyxy_px"]
            ),
            "candidate_apparent_size_px": int(
                candidate_records[curve_index]["apparent_size_px"]
            ),
            "candidate_response_score": float(
                candidate_records[curve_index]["response_score"]
            ),
            "focus_metric": coarse["focus_metric"],
            "particle_peak_mode": config.particle_peak_mode,
            "coarse_depth_mm": float(coarse["depth_mm"]),
            "coarse_peak_at_scan_boundary": coarse["peak_at_scan_boundary"],
            "coarse_peak_index": int(coarse["peak_index"]),
            "coarse_peak_score": float(coarse["peak_score"]),
            "coarse_peak_mean_ratio": float(coarse["peak_mean_ratio"]),
            "coarse_peak_second_ratio": float(coarse["peak_second_ratio"]),
            "tenengrad_comparison_depth_mm": float(depths[tenengrad_best]),
            "tenengrad_depth_difference_mm": float(depths[tenengrad_best] - coarse["depth_mm"]),
            "fine_scan_start_mm": float(fine_depths[0]),
            "fine_scan_end_mm": float(fine_depths[-1]),
            "fine_scan_contains_gaps": bool(np.any(np.diff(fine_depths) > 1.5*config.effective_fine_step_mm)),
            "fine_step_mm": config.effective_fine_step_mm,
            "peak_index": int(refined["peak_index"]),
            "peak_at_scan_boundary": refined["peak_at_scan_boundary"],
            "peak_score": float(refined["peak_score"]),
            "peak_mean_ratio": peak_over_baseline,
            "fine_local_peak_mean_ratio": float(refined["peak_mean_ratio"]),
            "focus_peak_baseline": "eligible_coarse_mean",
            "coarse_peak_width_mm": float(coarse["peak_width_mm"]),
            "peak_second_ratio": float(refined["peak_second_ratio"]),
            "tenengrad_absolute": absolute_tenengrad,
            "tenengrad_absolute_roi": absolute_tenengrad,
            "tenengrad_measurement_support": "whole_focus_window",
            "tenengrad_absolute_threshold": tenengrad_threshold,
            "tenengrad_absolute_passed": tenengrad_clear,
            "clarity_acceptance_mode": config.clear_selection_mode,
            "coarse_ambiguous_focus": bool(coarse["ambiguous_focus"]),
            "refined_coarse_peak_indices": coarse["competing_peak_indices"],
            "global_peak_comparison_performed": config.particle_peak_mode == "thresholded",
            "ambiguous_focus": bool(refined["ambiguous_focus"]),
            "focus_object_model": config.focus_object_model,
            "amplitude_focus_calibrated": config.amplitude_focus_calibrated,
            "physical_depth_validated": False,
            **fit,
            "accepted": not rejection_reasons,
            "rejection_reasons": rejection_reasons,
        }
        particle["candidate_source"] = candidate_records[curve_index]["source"]
        particle["candidate_area_px"] = int(candidate_records[curve_index]["area_px"])
        if particle_review is not None:
            particle["physics_layer_seed_mm"] = candidate_records[curve_index].get("axial_seed_mm")
        particles.append(particle)

    # Fitted depths are usually unique. Keep one host plane rather than a
    # camera-sized image per accepted particle for the rest of this function.
    focused_plane_key = None
    focal_plane = None
    sampled_review_depths = {}
    if residual is not None and residual.temporal is not None:
        sampled_review_depths = {float(p["depth_mm"]): float(p["sampled_depth_mm"]) for p in particles}
        for particle in particles:
            particle["morphology_plane_z_mm"] = sampled_review_depths[float(particle["depth_mm"])]

    def focus_plane_at(depth):
        nonlocal focal_plane, focused_plane_key
        depth = sampled_review_depths.get(depth, depth)
        cache_key = round(depth, 12)
        if cache_key != focused_plane_key:
            if residual is None:
                focal_plane = _focus_image(reconstructor.propagate_field(depth), focus_quantity)
            else:
                plane = _focus_image(reconstructor.propagate_field_device(depth), focus_quantity)
                focal_plane = _as_host(residual.detection_image(residual.signed(plane, depth)))
            focused_plane_key = cache_key
        return focal_plane

    contours = review_particle_instances(
        candidate_records, particles, focus_plane_at, config.z_step_mm,
        axial_resolution_mm=config.particle_overlap_axial_resolution_mm,
        contrast_scale=config.focus_contrast_scale,
    )
    instance_counts = dict(Counter(particle["instance_status"] for particle in particles))
    crop_directory = frame_output / "particle_focus_crops"
    accepted_crops = []
    with TemporaryDirectory(prefix=".particle_focus_crops_", dir=frame_output) as staging:
        staged_crops = Path(staging)
        for index, particle in enumerate(particles):
            check_cancelled()
            particle["focus_morphology_reviewed"] = False
            particle["focus_morphology_passed"] = None
            window = tuple(particle["window_xyxy_px"])
            body = contours.get(index)
            if body is not None and particle["candidate_source"] == BODY_SOURCE:
                score = body_boundary_tenengrad(focus_plane_at(float(particle["depth_mm"])), window, body)
                particle["tenengrad_absolute"] = score
                particle["tenengrad_absolute_passed"] = score >= tenengrad_threshold
                particle["tenengrad_measurement_support"] = "confirmed_body_boundary"
            if config.clear_selection_mode == "absolute_tenengrad" and not particle["tenengrad_absolute_passed"]:
                particle["rejection_reasons"].append("tenengrad_below_absolute_threshold")
                particle["accepted"] = False
            if not particle["accepted"]:
                continue
            focal_plane = focus_plane_at(float(particle["depth_mm"]))
            measurement_window = window
            if body is not None:
                measurement_window = _scaled_focus_window(body[0], focal_plane.shape, config.focus_window_scale)
            measurement = measure_focused_particle(
                focal_plane, measurement_window, config.pixel_size_um, body=body, include_contour=True,
                contrast_scale=config.focus_contrast_scale
            )
            # 轮廓碰到测量窗时扩大窗口，再重新测量完整轮廓。
            for _attempt in range(2):
                check_cancelled()
                if measurement.get("size_reason") != "contour_touches_window":
                    break
                expanded = _scaled_focus_window(measurement_window, focal_plane.shape, 1.5)
                if expanded == measurement_window:
                    break
                measurement_window = expanded
                measurement = measure_focused_particle(
                    focal_plane, measurement_window, config.pixel_size_um, include_contour=True,
                    contrast_scale=config.focus_contrast_scale
                )
            contour = measurement.pop("focus_contour", None)
            if substrate_mask is not None and contour is not None and contour_overlaps_substrate(contour, substrate_mask):
                particle["accepted"] = False
                particle["size_valid"] = False
                particle["rejection_reasons"].append("focus_contour_overlaps_substrate_mask")
                continue
            measurement.update(review_focused_candidate_morphology(
                measurement, contour, focal_plane.shape, config.particle_min_area_px
            ))
            particle["measurement_window_xyxy_px"] = list(measurement_window)
            particle.update(measurement)
            brightness_passed = measurement.get("interior_brightness_passed")
            particle["interior_brightness_passed"] = brightness_passed
            if brightness_passed is not True or contour is None:
                reason = ("interior_bright_area_exceeds_limit" if brightness_passed is False
                          else "interior_brightness_unverified")
                particle["rejection_reasons"].append(reason)
                particle["accepted"] = False
            if morphology_rejection := measurement.get("focus_morphology_rejection"):
                particle["rejection_reasons"].append(morphology_rejection)
                particle["accepted"] = False
            if (boundary_rejection := measurement.get("focus_boundary_rejection")) and boundary_rejection not in particle["rejection_reasons"]:
                particle["rejection_reasons"].append(boundary_rejection)
                particle["accepted"] = False
            if not particle["accepted"]:
                continue
            # Local proposals come after the original streams. Use measured
            # silhouettes here because candidate centers can shift at focus.
            if particle["candidate_source"] == LOCAL_DARK_SOURCE and any(
                box_overlap(contour[0], prior["focus_crop_bbox_xyxy_px"]) >= 0.50
                and math.hypot(particle["centroid_x_px"] - prior["centroid_x_px"],
                               particle["centroid_row_px_from_top"] - prior["centroid_row_px_from_top"]) <= 2
                for prior in accepted_crops
            ):
                particle["accepted"] = False
                particle["rejection_reasons"].append("local_dark_redundant_projection")
                continue
            if particle_review is not None:
                particle_review.review(particle, candidate_records[index], focal_plane, contour,
                                       tenengrad_curves[index], wavelet_curves[index], depths, config)
                if not particle["accepted"]:
                    continue
            crop_name = f"particle_{particle['particle_id']:04d}_focus.png"
            save_particle_crop(
                staged_crops / crop_name, focal_plane, contour, measurement_window,
                config.display_low_percentile, config.display_high_percentile, config.save_bit_depth,
                fixed_range=config.png_fixed_range(),
            )
            particle["focus_crop"] = str(Path(crop_directory.name) / crop_name)
            if residual is not None:
                particle["focus_crop_domain"] = "residual_detection"
            particle["focus_crop_bbox_xyxy_px"] = list(contour[0])
            particle["focus_mask"] = str(Path(crop_directory.name) / (Path(crop_name).stem + "_mask.npy"))
            particle["focus_mask_bbox_xyxy_px"] = list(contour[0])
            particle["focus_mask_convention"] = "uint8 local array[row,column]; 1=particle; bbox in full reconstruction pixels; at particle fitted focus depth"
            accepted_crops.append(particle)
        check_cancelled()
        publish_particle_crops(staged_crops, crop_directory)
    if particle_review is not None:
        particle_review.export(frame_output, particles)
    particle_measurement_files = write_focused_particle_measurements(
        particles, frame_output, source.name, config.pixel_size_um
    )
    candidate_image = Image.fromarray(map_png(all_focus, config, bit_depth=8)).convert("RGB")
    if substrate_mask is not None:
        candidate_image.paste((255, 100, 30), (0, 0, *candidate_image.size),
                              Image.fromarray(substrate_mask.astype(np.uint8) * 80))
    drawer = ImageDraw.Draw(candidate_image)
    if segmentation is not None:
        for substrate in segmentation.substrate_components:
            check_cancelled()
            x0, y0, x1, y1 = substrate["bbox_xyxy_px"]
            drawer.rectangle((x0, y0, x1-1, y1-1), outline=(255, 165, 0), width=3)
            drawer.text(
                (x0+3, y0+3), f"SUBSTRATE {substrate['edge_direction']}", fill=(255, 165, 0)
            )
        for component in segmentation.excluded_large_components:
            check_cancelled()
            x0, y0, x1, y1 = component["bbox_xyxy_px"]
            drawer.rectangle((x0, y0, x1-1, y1-1), outline=(180, 80, 220), width=2)
    for index, particle in enumerate(particles):
        check_cancelled()
        if (particle["instance_status"] in {"body_edge_fragment", "duplicate_body"}
                or (particle_review is not None and not particle["accepted"])):
            continue
        body = contours.get(index)
        if (particle["accepted"] or particle.get("focus_morphology_rejection") or particle.get("focus_boundary_rejection")) and "focused_bbox_xyxy_px" in particle:
            x0, y0, x1, y1 = particle["focused_bbox_xyxy_px"]
        else:
            x0, y0, x1, y1 = body[0] if body is not None else particle["window_xyxy_px"]
        color = (0, 180, 0) if particle["accepted"] else (220, 40, 40)
        if particle["instance_status"] == "overlap_unresolved":
            color = (255, 220, 0)
        drawer.rectangle((x0, y0, x1-1, y1-1), outline=color, width=2)
        drawer.text((x0+2, y0+2), str(particle["particle_id"]), fill=color)
    candidate_image.save(frame_output / "particle_candidates.png")
    if particle_review is not None:
        particle_review.save_pending_overlay(frame_output, candidate_image, particles)
    with (frame_output / "particle_focus_curves.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "particle_id", "scan_stage", "depth_mm", "primary_focus_metric",
            "normalized_primary_focus", "normalized_wavelet_focus",
            "haar_detail_gradient_variance", "tenengrad_variance",
        ])
        for particle in particles:
            check_cancelled()
            pid = int(particle["particle_id"])
            coarse_max = max(float(np.max(wavelet_curves[pid-1])), 1e-15)
            coarse_primary = (
                tenengrad_curves[pid-1]
                if particle["focus_metric"] == "tenengrad"
                else wavelet_curves[pid-1]
            )
            coarse_primary_max = max(float(np.max(coarse_primary)), 1e-15)
            for depth_index, depth in enumerate(depths):
                check_cancelled()
                writer.writerow([
                    pid, "coarse", float(depth), particle["focus_metric"],
                    float(coarse_primary[depth_index] / coarse_primary_max),
                    float(wavelet_curves[pid-1, depth_index] / coarse_max),
                    float(wavelet_curves[pid-1, depth_index]),
                    float(tenengrad_curves[pid-1, depth_index]),
                ])
            fine_depths, _fine_eligible, fine_wavelet, fine_tenengrad = fine_curves[pid-1]
            fine_max = max(float(np.max(fine_wavelet)), 1e-15)
            fine_primary = (
                fine_tenengrad if particle["focus_metric"] == "tenengrad" else fine_wavelet
            )
            fine_primary_max = max(float(np.max(fine_primary)), 1e-15)
            for depth_index, depth in enumerate(fine_depths):
                check_cancelled()
                writer.writerow([
                    pid, "fine", float(depth), particle["focus_metric"],
                    float(fine_primary[depth_index] / fine_primary_max),
                    float(fine_wavelet[depth_index] / fine_max),
                    float(fine_wavelet[depth_index]), float(fine_tenengrad[depth_index]),
                ])
    if residual is not None:
        # Select the sampled layer supported by the most accepted fitted particle foci.
        eligible_indices = np.flatnonzero(reference_eligible)
        votes = Counter(int(eligible_indices[np.argmin(np.abs(depths[eligible_indices] - p["depth_mm"]))])
                        for p in particles if p["accepted"])
        if votes:
            best_index = max(votes, key=lambda i: (votes[i], focus_array[i], -i))
        best_depth = float(depths[best_index])
        field = reconstructor.propagate_field_device(best_depth)
        observed = _focus_image(field, focus_quantity)
        signed = residual.signed(observed, best_depth)
        np.save(residual_dir / "best_signed.npy", _as_host(signed), allow_pickle=False)
        save_image(residual_dir / "best_detection.png",
                   normalize_for_save(residual.detection_image(signed), 0, 100, 8, fixed_range=(0, 1)))
        residual.metadata.update(best_z_mm=best_depth, signed_file="residual_focus/best_signed.npy",
                                 detection_file="residual_focus/best_detection.png",
                                 best_selection="accepted_particle_depth_votes" if votes else "global_residual_fallback",
                                 best_supporting_particle_count=votes[best_index])
        if config.output_quantity == "phase":
            best_complex_plane = _as_host(field)
            best_plane = xp.angle(field).astype(xp.float32, copy=False)
        else:
            best_plane = _focus_image(field, config.output_quantity)
        best_plane = _as_host(best_plane)
        del field, observed, signed
    best_depth = float(depths[best_index])
    if off_axis or residual is not None:
        physics_metadata["best_at_scan_boundary"] = best_index in (0, len(depths) - 1)
    best_filename = f"{source.stem}_BEST_{safe_depth_name(best_depth)}_{config.output_quantity}.png"
    best_score = float(focus_array[best_index])
    best_phase_files: dict[str, str] = {}
    if config.output_quantity == "phase":
        best_dir = frame_output / "scientific_phase" / "best"
        best_phase_files = save_phase_bundle(
            best_dir, best_complex_plane, best_depth, config,
            preview_path=frame_output / f"{Path(best_filename).stem}_display.png",
            **phase_export_context,
        )
        phase_exports.append({"kind": "best_focus_plane", "z_mm": best_depth,
                              "directory": str(best_dir.resolve())})
        del best_complex_plane
    (frame_output / "particle_depths.json").write_text(json.dumps({
        "particle_mask_schema": "holography.focused_particle_binary_mask.v1",
        "method": (
            ("all_focus_dual_channel_candidates_with_3_to_6px_log_then_"
             if config.prefocus_morphology_enabled else
             "legacy_postfocus_detection_upgraded_with_3_to_6px_log_then_")
            + "coarse_to_fine_size_aware_focus_and_parabolic_substep_fit"
        ),
        "comparison_method": "local_sobel_tenengrad_gradient_magnitude_variance",
        "candidate_image": all_focus_name,
        "candidate_detection_image": all_focus_name,
        "candidate_display_image": all_focus_name,
        "candidate_overlay": "particle_candidates.png",
        "prefocus_morphology_enabled": config.prefocus_morphology_enabled,
        "morphology_manifest": morphology_files.get("manifest", ""),
        "postfocus_morphology_review": {
            "image": "particle_fitted_focus_plane",
            "minimum_area_px": max(3, config.particle_min_area_px),
            "maximum_bbox_aspect_ratio": 1 / 0.30,
            "minimum_bbox_fill_ratio": 0.48,
            "reviewed_count": sum(p.get("focus_morphology_reviewed", False) for p in particles),
            "passed_count": sum(p.get("focus_morphology_passed") is True for p in particles),
        },
        "substrate_count": (
            len(segmentation.substrate_components) if segmentation is not None else 0
        ),
        "substrates": segmentation.substrate_components if segmentation is not None else [],
        "excluded_large_components": (
            segmentation.excluded_large_components if segmentation is not None else []
        ),
        "substrates_excluded_from_autofocus": segmentation is not None,
        "coarse_full_frame_propagation_passes": 2,
        "fine_scan_group_layer_requests": sum(len(z) for _, z in fine_group_depths),
        "fine_scan_unique_propagated_layers": fine_unique_count,
        "all_focus_candidate_count": len(candidate_records),
        "candidate_instance_counts": instance_counts,
        "small_particle_candidate_count": sum(
            item["source"] in SMALL_PARTICLE_SOURCES for item in candidate_records
        ),
        "coarse_step_mm": abs(config.z_step_mm),
        "fine_step_mm": config.effective_fine_step_mm,
        "refine_half_width_mm": config.effective_refine_half_width_mm,
        "particle_peak_mode": config.particle_peak_mode,
        "depth_step_is_search_spacing_not_accuracy": True,
        **physics_metadata,
        "z_sigma_method": "not_estimated; z_sigma_proxy_mm_is_response_width_not_position_uncertainty",
        "clarity_acceptance_mode": config.clear_selection_mode,
        "tenengrad_absolute_threshold": tenengrad_threshold,
        "particles": particles,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    normalized_clarity, _legacy_selected_clear = select_clear_particle_planes(
        clarity_scores, config.clear_particle_threshold, eligible
    )
    tenengrad_threshold_ratio, _absolute_selected_clear = select_clear_particle_planes_absolute(
        plane_tenengrad_scores, tenengrad_threshold, eligible
    )
    # plane-level 最大 ROI 分数仅保留作诊断，不再直接生成 CLEAR 图片。旧逻辑会被
    # 任意一个条纹/噪声 ROI 触发，因而产生大量没有已对焦颗粒的空图片。
    selected_clear = np.zeros(len(depths), dtype=bool)
    focused_particles_by_coarse_plane: dict[int, list[dict[str, object]]] = {}
    focused_particles_by_depth = group_accepted_particles_by_focus_depth(particles)
    for particle in particles:
        check_cancelled()
        if not particle["accepted"] or "focused_bbox_xyxy_px" not in particle:
            continue
        focus_depth = float(particle["depth_mm"])
        nearest_index = int(np.argmin(np.abs(depths - focus_depth)))
        focused_particles_by_coarse_plane.setdefault(nearest_index, []).append(particle)
        selected_clear[nearest_index] = True
    selected_depths: list[float] = []
    selected_files: list[str] = []
    selected_file_by_index: dict[int, str] = {}
    clear_output = (
        Path(output_root) / "all_clear_particle_planes"
        if config.clear_output_mode == "consolidated"
        else frame_output / "clear_particle_planes"
    )
    if config.save_focus_prelabel_planes:
        # Use the same rounded, propagated focal depths as the CLEAR output.
        # These images retain the sensor-grid coordinates and contain no artwork.
        prelabel_planes = []

        def clean_label_plane(depth):
            return (focus_plane_at(depth) if residual is None else
                    _focus_image(reconstructor.propagate_field(depth), focus_quantity))
        for z_mm, focused in sorted(focused_particles_by_depth.items()):
            check_cancelled()
            relative = Path("focus_prelabel_planes") / f"{safe_depth_name(z_mm)}.png"
            save_image(frame_output / relative, map_png(clean_label_plane(z_mm), config, bit_depth=8))
            prelabel_planes.append({
                "file": relative.as_posix(), "depth_mm": z_mm,
                "particle_ids": [p["particle_id"] for p in focused],
            })
        best_relative = Path("focus_prelabel_planes") / f"best_{safe_depth_name(best_depth)}.png"
        check_cancelled()
        save_image(frame_output / best_relative, map_png(clean_label_plane(best_depth), config, bit_depth=8))
        prelabel_manifest.write_text(
            json.dumps({"source": source.name, "focus_quantity": focus_quantity, "planes": prelabel_planes,
                        "best_plane": {"file": best_relative.as_posix(), "depth_mm": best_depth}},
                       ensure_ascii=False, indent=2), encoding="utf-8"
        )
    if config.save_clear_particle_planes:
        output_depths = np.asarray(sorted(focused_particles_by_depth), dtype=np.float64)
        selected_planes = reconstructor.propagate_layers(output_depths)
        with AsyncImageWriter(max_pending=4, workers=2) as image_writer:
            for z_mm, plane in zip(output_depths, selected_planes):
                check_cancelled()
                z_mm = float(z_mm)
                if config.output_quantity == "phase":
                    # Fine-focus depths may not belong to the coarse scan. Export their
                    # own single-plane complex field, never an all-focus phase mosaic.
                    bundle_dir = frame_output / "scientific_phase" / f"focused_{len(phase_exports):05d}_{safe_depth_name(z_mm)}"
                    save_phase_bundle(bundle_dir, reconstructor.propagate_field(z_mm), z_mm,
                                      config, **phase_export_context)
                    phase_exports.append({"kind": "particle_focus_plane", "z_mm": z_mm,
                                          "directory": str(bundle_dir.resolve())})
                focused_particles = focused_particles_by_depth[z_mm]
                nearest_index = int(np.argmin(np.abs(depths - z_mm)))
                annotated_name = (
                    f"{source.stem}_{safe_depth_name(z_mm)}_CLEAR_PARTICLES_annotated.png"
                )
                image_writer.submit(
                    save_annotated_plane,
                    clear_output / annotated_name,
                    plane,
                    z_mm,
                    float(normalized_clarity[nearest_index]),
                    float(rows[nearest_index]["focus_score"]),
                    config.display_low_percentile,
                    config.display_high_percentile,
                    config.pixel_size_um,
                    config.scale_bar_enabled,
                    config.scale_bar_fraction,
                    focused_particles,
                    fixed_range=config.png_fixed_range(wrapped_phase=config.output_quantity == "phase"),
                    absolute_tenengrad_score=(
                        max(float(item["tenengrad_absolute"]) for item in focused_particles)
                        if config.clear_selection_mode == "absolute_tenengrad" else None
                    ),
                    absolute_tenengrad_threshold=(
                        tenengrad_threshold
                        if config.clear_selection_mode == "absolute_tenengrad" else None
                    ),
                )
                selected_depths.append(z_mm)
                annotated_path = str((clear_output / annotated_name).resolve())
                selected_files.append(annotated_path)
                selected_file_by_index[nearest_index] = annotated_path

    for index, row in enumerate(rows):
        check_cancelled()
        row["eligible_for_auto_selection"] = bool(eligible[index])
        row["particle_clarity_normalized"] = float(normalized_clarity[index])
        row["particle_tenengrad_absolute"] = float(plane_tenengrad_scores[index])
        row["tenengrad_threshold_ratio"] = float(tenengrad_threshold_ratio[index])
        row["clear_particle_plane"] = bool(selected_clear[index])
        row["focused_particle_count"] = len(focused_particles_by_coarse_plane.get(index, []))
        row["clear_annotated_file"] = selected_file_by_index.get(index, "")

    best_mapped = map_png(best_plane, config, wrapped_phase=config.output_quantity == "phase")
    save_reconstructed_image(
        frame_output / best_filename,
        best_mapped,
        config.pixel_size_um,
        config.scale_bar_enabled,
        config.scale_bar_fraction,
    )
    with (frame_output / "focus_curve.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "depth_mm",
                "focus_score",
                "particle_clarity_raw",
                "particle_clarity_normalized",
                "particle_tenengrad_absolute",
                "tenengrad_threshold_ratio",
                "eligible_for_auto_selection",
                "clear_particle_plane",
                "focused_particle_count",
                "plane_file",
                "clear_annotated_file",
            ]
        )
        for row in rows:
            check_cancelled()
            writer.writerow(
                [
                    row["depth_mm"],
                    row["focus_score"],
                    row["particle_clarity_raw"],
                    row["particle_clarity_normalized"],
                    row["particle_tenengrad_absolute"],
                    row["tenengrad_threshold_ratio"],
                    row["eligible_for_auto_selection"],
                    row["clear_particle_plane"],
                    row["focused_particle_count"],
                    row["plane_file"],
                    row["clear_annotated_file"],
                ]
            )
    clear_manifest = {
        "selection_method": "accepted_particle_refined_focus_depth",
        "threshold": (
            tenengrad_threshold
            if config.clear_selection_mode == "absolute_tenengrad"
            else config.clear_particle_threshold
        ),
        "threshold_is_absolute": config.clear_selection_mode == "absolute_tenengrad",
        "focus_quantity": focus_quantity,
        "plane_level_scores_are_diagnostic_only": True,
        "auto_select_min_abs_z_mm": config.auto_select_min_abs_z_mm,
        "output_mode": config.clear_output_mode,
        "effective_pixel_size_um": config.pixel_size_um,
        "camera_pixel_size_um": config.camera_pixel_size_um,
        "optical_magnification": config.optical_magnification,
        "selected_plane_count": len(selected_depths),
        "selected_depths_mm": selected_depths,
        "green_box_method": "accepted_autofocus_particle_contour_bbox_with_safety_padding",
        "green_boxes_may_overlap": True,
        "boxed_particle_count": sum(len(items) for items in focused_particles_by_depth.values()),
        "annotated_files": selected_files,
    }
    (frame_output / "clear_particle_depths.json").write_text(
        json.dumps(clear_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    config.save_json(frame_output / "parameters.json")
    phase_manifest = None
    best_unwrapped_phase = best_unwrapped_display = None
    unwrap_completed = unwrap_skipped = 0
    if config.output_quantity == "phase":
        selected_exports = [
            entry for entry in phase_exports
            if config.phase_unwrap_scope == "all"
            or (config.phase_unwrap_scope == "best" and entry["kind"] == "best_focus_plane")
        ]
        unwrap_backend = config.compute_backend if reconstructor.use_gpu else "cpu"
        for index, entry in enumerate(selected_exports, 1):
            directory = Path(entry["directory"])
            z_mm = float(entry["z_mm"])

            def report_unwrap(fraction: float, message: str) -> None:
                if unwrap_progress is not None:
                    unwrap_progress(index, len(selected_exports), z_mm, fraction, message)

            report_unwrap(0.0, "读取科学弧度与掩膜")
            record = unwrap_phase_bundle(directory, config, backend=unwrap_backend, progress=report_unwrap)
            entry["unwrap_status"] = record["status"]
            entry["unwrap_metadata"] = str(directory / UNWRAP_METADATA)
            if record["status"] == "completed":
                unwrap_completed += 1
                entry["unwrapped_phase"] = str(directory / UNWRAP_ARRAY)
                entry["unwrapped_display"] = str(directory / UNWRAP_DISPLAY)
                if entry["kind"] == "best_focus_plane":
                    best_unwrapped_phase = entry["unwrapped_phase"]
                    best_unwrapped_display = entry["unwrapped_display"]
            else:
                unwrap_skipped += 1
            report_unwrap(1.0, "已保存" if record["status"] == "completed" else record["reason"])

        phase_manifest = frame_output / "scientific_phase" / "manifest.json"
        phase_manifest.write_text(json.dumps({
            "schema": "holography.phase_export_manifest.v1",
            "source": str(source.resolve()),
            "sample_phase_retrieval_performed": False,
            "quantitative_opd_validated": False,
            "default_unwrap_input": str(Path(best_phase_files["wrapped_phase"]).resolve()),
            "default_unwrap_mask": str(Path(best_phase_files["valid_mask"]).resolve()),
            "input_scale": "radian",
            "previews_are_not_unwrap_inputs": True,
            "unwrap_scope": config.phase_unwrap_scope,
            "planes": phase_exports,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    pair_planes = []
    if not coarse_only and config.pair_depths_mm:
        for index, z_mm in enumerate(sorted(config.pair_depths_mm)):
            check_cancelled()
            name = f"plane_{index:05d}_{safe_depth_name(z_mm)}"
            save_phase_bundle(pair_root / name, reconstructor.propagate_field(z_mm), z_mm,
                              config, **phase_export_context)
            pair_planes.append(name)
        pending = pair_root / "manifest.json.tmp"
        pending.write_text(json.dumps({"schema": "holography.pair_common_planes.v1",
                                       "planes": pair_planes}, indent=2), encoding="utf-8")
        pending.replace(pair_manifest)
    return {
        **physics_metadata,
        "source": str(source),
        "pair_scientific_manifest": str(pair_manifest) if pair_planes else None,
        "planes": len(depths),
        "best_depth_mm": best_depth,
        "best_focus_score": best_score,
        "best_image": str(frame_output / best_filename),
        "phase_scientific_manifest": str(phase_manifest) if phase_manifest else None,
        "phase_unwrap_input": best_phase_files.get("wrapped_phase"),
        "phase_unwrap_mask": best_phase_files.get("valid_mask"),
        "phase_unwrapped": best_unwrapped_phase,
        "phase_unwrapped_display": best_unwrapped_display,
        "phase_unwrap_completed": unwrap_completed,
        "phase_unwrap_skipped": unwrap_skipped,
        "phase_output_semantics": "carrier_free_numerical_reconstruction_not_validated_opd" if phase_manifest else None,
        "all_focus_image": str(frame_output / all_focus_name),
        "particle_count": len(particles),
        "substrate_count": len(segmentation.substrate_components) if segmentation is not None else 0,
        "morphology_overlay": (
            str(frame_output / morphology_files["overlay"]) if morphology_files else ""
        ),
        "legacy_autofocus_path_used": not config.prefocus_morphology_enabled,
        "coarse_full_frame_propagation_passes": 2,
        "fine_scan_group_layer_requests": sum(len(z) for _, z in fine_group_depths),
        "fine_scan_unique_propagated_layers": fine_unique_count,
        "small_particle_candidate_count": sum(
            item["source"] in SMALL_PARTICLE_SOURCES for item in candidate_records
        ),
        "accepted_particle_count": sum(bool(p["accepted"]) for p in particles),
        "particle_depths_file": str(frame_output / "particle_depths.json"),
        "focus_prelabel_planes_file": str(prelabel_manifest) if config.save_focus_prelabel_planes else None,
        "focused_particle_measurements_csv": particle_measurement_files["csv"],
        "focused_particle_measurements_npz": particle_measurement_files["npz"],
        "focused_particle_measurements_metadata": particle_measurement_files["metadata"],
        "clear_particle_plane_count": len(selected_depths),
        "clear_particle_depths_mm": selected_depths,
        "clear_selection_mode": config.clear_selection_mode,
        "tenengrad_absolute_threshold": tenengrad_threshold,
        "clear_particle_directory": str(clear_output),
        "clear_particle_files": selected_files,
        "dust_correction_enabled": config.dust_correction_enabled,
        "dust_phase_retrieval_plane_residuals": list(dust_calibration.phase_retrieval_plane_residuals) if dust_calibration else [],
        "dust_phase_retrieval_residual_history": list(dust_calibration.phase_retrieval_residual_history) if dust_calibration else [],
        "fft_backend": reconstructor.fft_backend,
        "compute_backend_requested": config.compute_backend,
        "compute_backend_effective": "gpu" if reconstructor.use_gpu else "cpu",
        "gpu_fallback_reason": reconstructor.gpu_fallback_reason,
        "gpu_device": config.gpu_device if reconstructor.use_gpu else None,
        "gpu_device_name": reconstructor.gpu_device_name,
        "gpu_memory_limit_bytes": reconstructor.gpu_memory_limit_bytes,
        "gpu_memory_limit_gib": (
            reconstructor.gpu_memory_limit_bytes / 1024**3
            if reconstructor.gpu_memory_limit_bytes is not None else None
        ),
        "gpu_array_memory_limit_bytes": reconstructor.gpu_array_memory_limit_bytes,
        "gpu_fft_plan_cache_limit_bytes": reconstructor.gpu_fft_plan_cache_limit_bytes,
        "gpu_runtime_reserve_bytes": reconstructor.gpu_runtime_reserve_bytes,
        "gpu_peak_array_bytes": reconstructor.gpu_peak_array_bytes,
        "gpu_oom_retries": reconstructor.gpu_oom_retries,
        "propagation_transfer_cache_peak_bytes": reconstructor.transfer_cache_peak_bytes,
        "gpu_peak_array_gib": (
            reconstructor.gpu_peak_array_bytes / 1024**3
            if reconstructor.use_gpu else None
        ),
        "shared_complex_field_pipeline": True,
        "batched_focus_metrics": True,
        "async_png_writes": bool(config.save_all_planes),
        "connected_component_backend": "scipy.ndimage",
        "gpu_device_resident_pipeline": reconstructor.use_gpu,
        "gpu_accelerated_stages": (
            [
                "background_correction_and_gaussian_filtering",
                "field_preparation_apodization_and_padding",
                "frequency_grid_and_transfer_functions",
                "forward_and_batched_inverse_fft",
                "single_inverse_fft_shared_by_output_and_focus",
                "amplitude_intensity_or_phase_conversion",
                "batched_global_local_and_roi_focus_metrics",
                "all_focus_tile_composition",
                "percentile_display_mapping",
                "dust_complex_correction_and_multiplane_phase_retrieval",
            ]
            if reconstructor.use_gpu else []
        ),
        "effective_layer_batch_size": reconstructor.last_layer_batch_size,
        "fft_workers_requested": config.fft_workers,
        "fft_workers_effective": (
            reconstructor.fft_workers
            if reconstructor.fft_backend == "scipy.fft"
            else None if reconstructor.use_gpu else 1
        ),
        "dust_phase_retrieval_mode": (
            "multiplane" if dust_calibration and dust_calibration.used_multiplane_phase_retrieval
            else "single_plane_approximation" if dust_calibration else "disabled"
        ),
        "dust_phase_retrieval_residual": (
            dust_calibration.phase_retrieval_residual if dust_calibration else None
        ),
    }


# ============================== 批处理汇总与连续性审计 ==============================
# 目的：跨帧汇总清晰颗粒平面，并检查相邻帧候选的轴向跳变；这里只处理小型元数据，
# GPU 并行收益很低，因此使用 CPU 完成 CSV/JSON 整理和可追溯性记录。
def write_batch_clear_catalog(summaries: Sequence[dict[str, object]], output_root: str | Path) -> None:
    """把所有帧已保存的清晰颗粒平面汇总为统一 JSON 和 CSV 目录。"""

    output = Path(output_root)
    records: list[dict[str, object]] = []
    for summary in summaries:
        source = str(summary["source"])
        depths = list(summary.get("clear_particle_depths_mm", []))
        files = list(summary.get("clear_particle_files", []))
        for z_mm, filename in zip(depths, files):
            records.append(
                {
                    "source_image": source,
                    "frame_name": Path(source).stem,
                    "depth_mm": float(z_mm),
                    "annotated_file": str(filename),
                }
            )
    (output / "all_clear_particle_depths.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (output / "all_clear_particle_depths.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["source_image", "frame_name", "depth_mm", "annotated_file"],
        )
        writer.writeheader()
        writer.writerows(records)


def write_particle_continuity_audit(summaries: Sequence[dict[str, object]],
                                    output_root: str | Path, z_step_mm: float) -> None:
    """报告相邻处理帧间暂定的最近 XY 匹配和轴向跳变。

    该审计不声明真实轨迹：高颗粒密度会使最近邻匹配出错，而且此处没有可靠的帧间
    时间信息；结果仅用于发现值得复核的不连续现象。
    """

    records: list[dict[str, object]] = []
    previous: list[dict[str, object]] = []
    previous_source = ""
    for summary in summaries:
        current_source = str(summary["source"])
        path = Path(str(summary["particle_depths_file"]))
        particles = json.loads(path.read_text(encoding="utf-8"))["particles"]
        current = [particle for particle in particles if particle["accepted"]]
        available = previous.copy()
        for particle in current:
            x0, y0, x1, y1 = particle["window_xyxy_px"]
            cx, cy = (x0+x1)/2, (y0+y1)/2
            if not available:
                continue
            match = min(available, key=lambda prior: (
                cx-(prior["window_xyxy_px"][0]+prior["window_xyxy_px"][2])/2)**2 +
                (cy-(prior["window_xyxy_px"][1]+prior["window_xyxy_px"][3])/2)**2)
            available.remove(match)
            a, b, c, d = match["window_xyxy_px"]
            dx, dy = cx-(a+c)/2, cy-(b+d)/2
            dz = float(particle["depth_mm"]) - float(match["depth_mm"])
            records.append({"previous_source": previous_source, "current_source": current_source,
                            "previous_particle_id": match["particle_id"],
                            "current_particle_id": particle["particle_id"],
                            "xy_displacement_px": math.hypot(dx, dy), "z_displacement_mm": dz,
                            "axial_jump_over_two_scan_steps": abs(dz) > 2 * abs(z_step_mm),
                            "match_type": "tentative_nearest_xy"})
        previous, previous_source = current, current_source
    output = Path(output_root)
    (output / "particle_continuity_audit.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    with (output / "particle_continuity_audit.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=["previous_source", "current_source",
            "previous_particle_id", "current_particle_id", "xy_displacement_px",
            "z_displacement_mm", "axial_jump_over_two_scan_steps", "match_type"])
        writer.writeheader()
        writer.writerows(records)



