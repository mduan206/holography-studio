"""Run one POD-attention batch in the workspace PyTorch environment."""

import argparse
from collections import Counter
import csv
from dataclasses import replace
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import time
import traceback


ROOT = Path(__file__).resolve().parent
ASSETS = ROOT.parent / "codexing file" / "pod_background_reconstruction_20261127"
MODEL_FILES = {
    "detector": ASSETS / "refocus_finetune_20261128" / "best_refocus_finetuned.pt",
    "depth": ASSETS / "depth_detection" / "best_depth.pt",
    "attention": ASSETS / "attention_autofocus" / "attention_mask.pt",
}
DETECTOR_SHA256 = "9612dcc847a7eafaa1a7ca83842c442c159adc9e4df1a715b478fcee4ba6f6ca"
FIELDS = (
    "source_image", "frame_index", "particle_id", "confidence",
    "box_left_px", "box_top_px", "box_right_px", "box_bottom_px",
    "detection_x_px", "detection_row_px_from_top", "coarse_z_mm", "focus_peak_z_mm",
    "reconstruction_z_mm", "refinement_applied", "measurement_valid", "size_reason",
    "centroid_x_px", "centroid_y_px", "centroid_row_px_from_top", "centroid_x_um", "centroid_y_um",
    "image_area_px", "image_area_um2", "apparent_equivalent_diameter_um",
    "longest_diameter_um", "shortest_diameter_um",
    "candidate_source", "track_id", "parent_track_id", "microburst_event_id",
)
CONTOUR_FIELDS = ("contour_left_px", "contour_top_px", "contour_right_px", "contour_bottom_px")
RADIAL_FIELDS = ("depth_method", "radial_fit_z_mm", "radial_fit_diameter_um", "radial_fit_correlation")
TINY_FIELDS = ("small_depth_eligible", "small_probability", "small_depth_action", "small_depth_budget",
               "small_depth_observations", "small_depth_changed")
MODEL_SIZE_FIELDS = ("model_equivalent_diameter_um", "contour_equivalent_diameter_um", "contour_valid")
MERGE_FIELDS = ("merged_box_count", "merged_source_particle_ids")


class StopRequested(Exception):
    pass


def write_json(path, data):
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    for attempt in range(5):
        try:
            pending.replace(path)
            break
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.04)


def write_csv(path, records, *, include_bbox=False, include_radial=False, include_tiny=False, include_model_size=False,
              include_calibration=False, include_physical_focus=False, include_model_depth=False,
              include_soot_review=False):
    fields = FIELDS + (CONTOUR_FIELDS + MERGE_FIELDS if include_bbox else ()) + (RADIAL_FIELDS if include_radial else ())
    if include_tiny:
        fields += TINY_FIELDS
    if include_model_size:
        fields += MODEL_SIZE_FIELDS
    if include_bbox:
        fields += ("circularity",)
    if include_calibration:
        from calibration_profile import CALIBRATION_COLUMNS
        fields += CALIBRATION_COLUMNS
    if include_physical_focus:
        from hybrid_physical_focus import FOCUS_FIELDS
        fields += FOCUS_FIELDS
    if include_model_depth:
        fields += ("candidate_z_mm",)
    if include_soot_review:
        from large_particle_soot_review import SOOT_REVIEW_FIELDS
        fields += SOOT_REVIEW_FIELDS
    if any("prior_diameter_px" in r for r in records):
        fields += ("prior_diameter_px",)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def name_key(path):
    key = path.parent.name if path.stem.casefold() == "fused" else path.stem
    return re.sub(r"_pod(?:\d+)?$", "", key.split("__")[-1], flags=re.I).casefold()


def adjacent_path(previous, current):
    """Pair consecutive frame indices within one source sequence."""
    if previous.parent != current.parent:
        return False
    a = re.fullmatch(r"(.*?)(\d+)", previous.stem)
    b = re.fullmatch(r"(.*?)(\d+)", current.stem)
    return bool(a and b and a[1].casefold() == b[1].casefold() and int(b[2]) - int(a[2]) == 1)


def paired_references(images, backgrounds):
    if len(backgrounds) == 1:
        return dict.fromkeys(images, backgrounds[0])
    by_name = {}
    for background in backgrounds:
        key = name_key(background)
        if key in by_name:
            raise ValueError(f"POD 背景文件名重复，无法配对：{background.name}")
        by_name[key] = background
    pairs = {}
    for image in images:
        match = by_name.get(name_key(image))
        if match is None:
            raise ValueError(f"找不到 {image.name} 对应的 POD 背景。请用同名背景，或选一张共用背景。")
        pairs[image] = match
    return pairs


def diameter_summary(records, np):
    diameters = [row["apparent_equivalent_diameter_um"] for row in records if row["measurement_valid"]]
    quantiles = np.quantile(diameters, (0.1, 0.5, 0.9)).tolist() if diameters else (None, None, None)
    depths = [row["reconstruction_z_mm"] for row in records if row["reconstruction_z_mm"] is not None]
    return dict(
        particle_count=len(records), sized_particle_count=len(diameters),
        refined_particle_count=sum(row["refinement_applied"] for row in records),
        d10_um=quantiles[0], d50_um=quantiles[1], d90_um=quantiles[2],
        mean_diameter_um=float(np.mean(diameters)) if diameters else None,
        min_z_mm=min(depths, default=None), max_z_mm=max(depths, default=None),
    )


def run_batch(job, output, progress, check_stop, *, hybrid_events=None, optical_settings=None, substrate=None):
    hybrid = job.get("method") == "depth_reconstruction_hybrid"
    if hybrid:
        from hybrid_all_focus import (ALL_FOCUS_CLEAN_NAME, ALL_FOCUS_NAME, FOCUS_BOX_MARGIN_PX, INTENSITY_DISPLAY_MAPPING,
                                      all_focus_options, copy_all_focus, draw_particle_boxes,
                                      export_all_focus, merge_options, merge_particles)
        from hybrid_release import (ASSETS, RADIAL_PIPELINE, RADIAL_PIPELINE_ASSETS, RADIAL_PIPELINES, RADIAL_SPECS,
                                    B5_PIPELINE, B5_PIPELINES, B5_RELEASE, B5_CANDIDATE_BUDGET, B5_DECODE_LIMIT,
                                    V4_PGA_PIPELINE, V4_RAW_PIPELINE, V4_B5_RELEASE, V5_PHYS_PIPELINE, V5_RELEASE,
                                    ORTHO_PGA_PIPELINE, CLEAN_POD4_PIPELINE, TRAIN009_RELEASE,
                                    PLANB_PIPELINES, TRAIN010_RELEASE,
                                    b5_score_threshold,
                                    OVERLAP3D_PIPELINES, OVERLAP3D_RELEASE,
                                    PHYS_DEFORM_PIPELINE, PHYS_DEFORM_RELEASE,
                                    RELEASE, TINY_ASSET_KEYS,
                                    TINY_SENSOR_SHAPE, TINY_RELEASES, tiny_windows, upgrade_hybrid_pipeline, verify_assets)
        from hybrid_planes import export_planes, plane_options
        from hybrid_physical_focus import (POINT_PRIOR_RADIUS_MM, POINT_SPANS_UM, find_reconstructed_board, focus_options,
                                           make_reconstructor, measure_at_focus, search_focus, search_point_focus)

        pipeline = upgrade_hybrid_pipeline(job.get("pipeline", PHYS_DEFORM_PIPELINE))
        valid_pipelines = (*RADIAL_PIPELINES, "current", *B5_PIPELINES, *OVERLAP3D_PIPELINES, PHYS_DEFORM_PIPELINE)
        planes = plane_options(job.get("scientific_planes"))
        fusion = all_focus_options(job.get("all_focus", {"direction": planes["direction"] if planes else 1}))
        merge = merge_options(job.get("particle_merge"))
        from calibration_profile import calibrated_particle, calibration_covers_magnification, resolve_hybrid_optics

        if optical_settings is None:
            optical_settings = resolve_hybrid_optics(job["optics"], job.get("optical_magnification"),
                                                    job.get("lens_calibration"), direction=fusion["direction"])
        if job["optics"] in ("CF4", "CF5") and job.get("budgeted_small_depth"):
            raise ValueError("小颗粒预算精对焦权重支持 CF2 和 CF3。")
    else:
        pipeline = job.get("pipeline", "legacy")
        valid_pipelines = ("legacy", "automatic", "difference_only", "microburst")
    if pipeline not in valid_pipelines:
        raise ValueError("不支持的 POD + 注意力定位模式")
    single_radial = hybrid and pipeline in RADIAL_PIPELINES
    scan = focus_options(job.get("physical_focus")) if hybrid else None
    physical_focus = scan is not None and scan["mode"] != "learned"
    plate_focus = physical_focus and scan["mode"] == "board"
    use_yolo = single_radial or plate_focus
    b5_v4_dual = hybrid and pipeline == V4_PGA_PIPELINE and not plate_focus
    b5_v4_raw = hybrid and pipeline == V4_RAW_PIPELINE and not plate_focus
    b5_v5_phys = hybrid and pipeline == V5_PHYS_PIPELINE and not plate_focus
    b5_ortho_pga = hybrid and pipeline == ORTHO_PGA_PIPELINE and not plate_focus
    b5_clean_pod4 = hybrid and pipeline == CLEAN_POD4_PIPELINE and not plate_focus
    b5_planb = hybrid and pipeline in PLANB_PIPELINES and not plate_focus
    b5_v5_family = b5_v5_phys or b5_ortho_pga or b5_clean_pod4 or b5_planb
    b5 = hybrid and pipeline in B5_PIPELINES and not plate_focus
    b5_threshold = b5_score_threshold(job.get("b5_score_threshold")) if b5 else None
    overlap3d = hybrid and pipeline in OVERLAP3D_PIPELINES and not plate_focus
    phys_deform = hybrid and pipeline == PHYS_DEFORM_PIPELINE and not plate_focus
    direct_model_depth = phys_deform or b5
    has_depth_prior = overlap3d or direct_model_depth
    from large_particle_soot_review import (
        build_review_bodies_at_depths,
        config_to_manifest as soot_review_manifest,
        measure_contours_guarded,
        parse_soot_review_options,
        review_large_particles_frame,
    )
    soot_review_cfg = parse_soot_review_options(
        job.get("large_particle_soot_review"),
        default_enabled=bool(hybrid and not plate_focus),
    )
    if plate_focus or not hybrid:
        soot_review_cfg = parse_soot_review_options(False, default_enabled=False)
    if overlap3d:
        if job["optics"] not in ("CF2", "CF3"):
            raise ValueError("3D20 粗定位权重支持 CF2 和 CF3。")
    detector_pipeline = pipeline if single_radial else RADIAL_PIPELINE if plate_focus else None
    radial_spec = RADIAL_SPECS[detector_pipeline] if use_yolo else None
    legacy = pipeline == "legacy"
    model_files = MODEL_FILES if legacy else {}
    if not legacy and not use_yolo and not has_depth_prior:
        from pod_temporal import MODEL_PATHS
        model_files = dict(model_files, refocus=MODEL_PATHS["refocus"])
        if pipeline in ("automatic", "difference_only"):
            branch = "difference" if pipeline == "automatic" else "difference_only"
            model_files[branch] = MODEL_PATHS[branch]
    if not legacy and not use_yolo and not physical_focus and not direct_model_depth:
        model_files["attention"] = ASSETS["attention"][0] if hybrid else MODEL_FILES["attention"]
    if has_depth_prior:
        model_paths = verify_assets(pipeline)
    elif use_yolo:
        keys = (f'{radial_spec["prefix"]}_yolo',) if physical_focus else RADIAL_PIPELINE_ASSETS[detector_pipeline]
        model_paths = verify_assets(*keys)
    else:
        model_paths = {}
    for key, path in model_files.items():
        if hybrid and key == "attention":
            model_paths.update(verify_assets(key))
            continue
        if not path.is_file():
            raise FileNotFoundError(f"缺少 POD + 注意力模型：{path}")
        with path.open("rb") as stream:
            model_paths[key] = dict(path=str(path), sha256=file_digest(stream, "sha256").hexdigest())
    if legacy and model_paths["detector"]["sha256"] != DETECTOR_SHA256:
        raise ValueError("微调检测权重的校验值与已归档版本不一致。")

    check_stop()
    os.environ["YOLO_OFFLINE"] = "True"
    model_cache = ROOT / "cache" / "pod_attention_ultralytics"
    (model_cache / "Ultralytics").mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(model_cache)
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw
    import torch
    from hybrid_masks import fixed_substrate
    from holography_core.substrate_reference import tracked_substrate_mask
    from pod_attention_inference import (
        AttentionCNN, EXTENTS, FLOW_POD_FRAME_CAP, FLOW_POD_SMOOTHING_PX, FLOW_RELIABILITY_FLOOR, FLOW_SIGNAL_FLOOR,
        PITCH, PodBackground, RawDepthCNN, box_centers, detect_particles,
        estimate_depth, focus_peaks, measure_contours, raw_signal, read_gray, refocus_features, relative_signal,
    )
    from pod_temporal import (
        DEPTH_MM, MicroburstTracks, add_candidates, candidate_boxes, difference_features,
        load_coarse, predict, registered_previous, spatial_features,
    )

    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    optics = job["optics"]
    group = optics
    if hybrid and optics == "CF2":
        group = "CF2_ordinary" if use_yolo else "CF2_calibrated"
    elif hybrid and optics in ("CF4", "CF5"):
        group = "CF3"
    # Preserve the frozen feature grid and convert its depths to the resolved run grid.
    model_pitch = PITCH[group]
    profile = optical_settings.profile if hybrid else None
    skipped_calibration = None
    if physical_focus and not calibration_covers_magnification(optical_settings):
        skipped_calibration = dict(status="magnification_outside_calibration", source=str(optical_settings.profile_path),
                                   nominal_magnification=profile["geometry"]["nominal_magnification"])
        profile = None
    if hybrid and not physical_focus and not has_depth_prior and optics in ("CF4", "CF5"):
        # Legacy learned features retain their own reference geometry.
        model_pitch = 20. / profile["geometry"]["nominal_magnification"] if profile else optical_settings.pitch_um
    pitch = optical_settings.pitch_um if hybrid else model_pitch
    if has_depth_prior:
        group, model_pitch = optics, pitch
    diameter_scale = pitch / model_pitch
    depth_scale = diameter_scale ** 2
    gpu = job["gpu_device"]
    if not torch.cuda.is_available() or not 0 <= gpu < torch.cuda.device_count():
        raise RuntimeError(f"POD + 注意力页需要可用的 PyTorch CUDA 设备，当前选择 CUDA {gpu}。")
    device = torch.device(f"cuda:{gpu}")
    progress(0, f"正在加载模型 · {torch.cuda.get_device_name(device)}")
    radial_chain = None
    images = [Path(name) for name in job["images"]]
    if has_depth_prior:
        context = [Path(name) for name in job.get("temporal_context", job.get("gated_a2_context", []))]
    if b5:
        from holoresnet_b5 import (
            B5_REFERENCE_COUNT, B5_WINDOW, HoloResNetB5Detector,
            HoloResNetCleanPod4Detector, HoloResNetOrthoDualPGADetector,
            HoloResNetPlanBDetector,
            HoloResNetV4DualPGADetector, HoloResNetV4RawDetector, HoloResNetV5PhysDetector,
        )

        if b5_v5_family:
            v5_cls = (
                HoloResNetPlanBDetector if b5_planb else
                HoloResNetOrthoDualPGADetector if b5_ortho_pga else
                HoloResNetCleanPod4Detector if b5_clean_pod4 else
                HoloResNetV5PhysDetector
            )
            b5_detector = v5_cls(
                model_paths[pipeline]["path"], device, optics,
                optical_settings.magnification, images, context,
                v5_band_mode=str(job.get("v5_band_mode", "full100")),
                v5_z_min_mm=float(job.get("v5_z_min_mm", 0.0)),
                v5_z_max_mm=float(job.get("v5_z_max_mm", 100.0)),
            )
        else:
            detector_cls = (HoloResNetV4DualPGADetector if b5_v4_dual else
                            HoloResNetV4RawDetector if b5_v4_raw else
                            HoloResNetB5Detector)
            b5_detector = detector_cls(model_paths[pipeline]["path"], device, optics,
                                       optical_settings.magnification, images, context)
    elif overlap3d:
        from overlap3d_v2.runtime import Overlap3DDetector

        overlap_detector = Overlap3DDetector(model_paths[pipeline]["path"], pipeline, device, optics,
                                             optical_settings.magnification, images, context)
    elif phys_deform:
        from phys_deform_v2.runtime import PhysDeformDetector

        phys_deform_detector = PhysDeformDetector(model_paths[pipeline]["path"], device, optics,
                                                  optical_settings.magnification, images, context)
    elif use_yolo:
        from hybrid_radial_focus import EXTENT as RADIAL_EXTENT, RadialFocus

        radial_chain = RadialFocus(model_paths, group, device, pitch_um=model_pitch,
                                   prefix=radial_spec["prefix"], layers=radial_spec["layers"],
                                   adaptive=radial_spec["adaptive"], detector_only=physical_focus)
    elif legacy:
        from ultralytics import YOLO

        detector = YOLO(str(MODEL_FILES["detector"]))
        checkpoint = torch.load(MODEL_FILES["depth"], map_location="cpu", weights_only=True)
        if checkpoint["architecture"] != "two_view_cnn_v1":
            raise ValueError("粗深度权重与模型结构不匹配")
        depth_model = RawDepthCNN()
        depth_model.load_state_dict(checkpoint["model"])
        depth_model = depth_model.to(device, memory_format=torch.channels_last).eval()
    else:
        spatial_model = load_coarse("refocus", device)
        temporal_model = load_coarse(branch, device) if pipeline in ("automatic", "difference_only") else None
    if not use_yolo and not physical_focus and not direct_model_depth:
        attention = AttentionCNN()
        checkpoint = torch.load(model_files["attention"], map_location="cpu", weights_only=True)
        attention.load_state_dict(checkpoint["state"])
        attention = attention.to(device).eval()
        focus_policy = checkpoint["policy"] if hybrid else dict(
            flow=1., gain=1. if legacy else .75, radius=2 if legacy else 4,
        )
    radial_model = None
    tiny_requested = hybrid and not physical_focus and pipeline == "current" and job.get("budgeted_small_depth", False)
    tiny_refiner = None
    large_requested = hybrid and not physical_focus and job.get("large_particle_refine", False)
    if large_requested:
        from large_particle_depth import LargeParticleRefiner, PARAMETERS

        progress(0, "正在准备大颗粒条纹模板")
        radial_model = LargeParticleRefiner("CF2" if optics == "CF2" else "CF3", device, pitch_um=model_pitch)

    backgrounds = [Path(name) for name in job["backgrounds"]]
    background_mode = job["background_mode"]
    if background_mode not in ("paired", "sequence", "raw", "combustion_flow"):
        raise ValueError("无效的背景方式")
    uses_reference = background_mode in ("paired", "sequence")
    combustion_flow = background_mode == "combustion_flow"
    if not images or (uses_reference and not backgrounds) or (legacy and not uses_reference):
        raise ValueError("请选择待处理图和同光路背景图")
    flow_windows = {}
    neural_flow = None
    flow_rank = 1
    if combustion_flow:
        source = list(dict.fromkeys(path.resolve() for path in images))
        if len(source) < 3:
            raise ValueError("燃烧时序 POD 需要至少 3 张不同的燃烧帧。")
        if not physical_focus and optics in ("CF2", "CF3") and len(source) == len(images) and job.get("neural_flame_pod", True):
            from neural_flame_background import NeuralFlameBackground, raw_reference

            reference_paths, provenance = raw_reference(source, backgrounds)
            neural_flow = NeuralFlameBackground(
                reference_paths, provenance or "no_same_recording_reference", device, read_gray,
                version=job.get("neural_flame_model_version", "v2"),
            )
            flow_rank = neural_flow.pod_rank
        if single_radial or physical_focus or neural_flow is not None:
            flow_frames = source
            for ids in np.array_split(np.arange(len(source)), (len(source) + 5) // 6):
                flow_windows[int(ids[0]) + 1] = [source[i] for i in ids]
        else:
            indices = np.linspace(0, len(source) - 1, min(len(source), FLOW_POD_FRAME_CAP), dtype=int)
            flow_frames = [source[i] for i in indices]
    paired = background_mode == "paired"
    references = paired_references(images, backgrounds) if paired else {}
    if "previous_images" in job:
        previous_images = [Path(name) if name else None for name in job["previous_images"]]
        if len(previous_images) != len(images) or any(a == b for a, b in zip(images, previous_images)):
            raise ValueError("前一帧列表必须与当前帧一一对应")
    else:
        previous_images = [None] + [a if adjacent_path(a, b) else None for a, b in zip(images, images[1:])]
    cap = int(job.get("candidate_cap", B5_CANDIDATE_BUDGET if b5 else 250))
    if not 1 <= cap <= 600:
        raise ValueError("候选数须为 1–600")
    if b5 and b5_threshold is None:
        cap = min(cap, B5_CANDIDATE_BUDGET)
    background_set = None
    flow_model = None
    window_flame = {}
    flame_weight_dir = output / "flame_flow_weights"
    frame_results, particles = [], []
    prior_path, prior_gray, prior_points = None, None, None
    tracker = MicroburstTracks() if pipeline == "microburst" else None
    event_results = []
    confidence = job.get("confidence", .476) if hybrid else job["confidence"]
    frames = output / "frames"
    frames.mkdir()
    focus_copies = None
    if hybrid:
        magnification = optical_settings.magnification
        if profile is not None:
            write_json(output / "lens_calibration.json", profile)
        if fusion["copy_folder"]:
            focus_copies = Path(fusion["copy_folder"]) / f"{output.name}_ALL_FOCUS"
            focus_copies.mkdir(parents=True, exist_ok=False)
    with torch.inference_mode():
        use_complex_focus = (
            physical_focus and not use_yolo and b5 and (b5_v4_dual or b5_v4_raw or b5_v5_family)
            and has_depth_prior and bool(job.get("complex_physical_focus", True))
        )
        need_flow_model = not (b5 and ((direct_model_depth and not physical_focus) or use_complex_focus))
        if combustion_flow and not flow_windows and need_flow_model:
            progress(0, f"正在从 {len(flow_frames)} 张燃烧帧拟合流场 POD")
            flow_model = PodBackground.from_images(
                flow_frames, device, check_stop, smoothing_px=FLOW_POD_SMOOTHING_PX, max_rank=flow_rank,
            )
        elif background_mode == "sequence":
            progress(0, f"正在从 {len(backgrounds)} 张参考帧拟合线性 POD")
            background_set = PodBackground.from_images(backgrounds, device, check_stop)
        initial_mask, substrate_metadata, substrate_reference = substrate if substrate is not None else fixed_substrate(job, pitch)
        excluded = initial_mask
        substrate_mode = substrate_metadata["mode"]
        substrate_source = substrate_metadata["reference_source"]
        substrate_threshold = substrate_metadata["threshold_uint8"]
        if excluded is not None and excluded.any():
            Image.fromarray(excluded.astype(np.uint8) * 255).save(output / "substrate_mask.png")

        manifest = dict(
            method=job.get("method", "pod_attention"), pipeline=pipeline, optics=optics, wavelength_nm=532,
            pixel_size_um=pitch,
            z_extent_mm=scan["stop_mm"] if physical_focus else
            (100.0 if direct_model_depth else (RADIAL_EXTENT if single_radial else EXTENTS[group] if legacy else DEPTH_MM) * depth_scale),
            z_representation="absolute_distance", models=model_paths,
            background_mode=background_mode, background_files=job["backgrounds"] if uses_reference else [],
            background_pairs={str(p): str(b) for p, b in references.items()},
            pod_rank=len(background_set.modes) if background_set is not None else None,
            substrate_mode=substrate_mode, substrate_source=substrate_source, substrate_reference=substrate_metadata,
            confidence=b5_threshold if b5 else scan["detector_confidence"] if physical_focus else .001 if single_radial else confidence,
            candidate_cap=None if legacy or b5_threshold is not None else cap,
            previous_images=[str(p) if p else None for p in previous_images] if not legacy else None,
            measurement_signal="raw_relative_signal_at_selected_depth",
        )
        if physical_focus:
            manifest.update(coarse_model="shared_angular_spectrum_scan", physical_focus=scan,
                            physical_focus_revision=5 if use_complex_focus else 3,
                            candidate_model=(radial_spec["source"] if use_yolo else pipeline),
                            candidate_feature_grid=(None if use_yolo else
                                                    dict(model_group=group, pixel_size_um=model_pitch,
                                                         role="xy_candidates_only")),
                            local_focus=dict(
                                method=("complex_v2_consensus_tog_dubois" if use_complex_focus else
                                        "board_radial_consensus" if plate_focus else "roi_dark_core_signed_edge"),
                                clean_wavefield=bool(use_complex_focus),
                                coarse_step_mm=0.25 if use_complex_focus else scan["coarse_step_mm"],
                                fine_step_mm=0.06 if use_complex_focus else scan["fine_step_mm"],
                            ),
                            diameter_method=(
                                "complex_morph_s3v2_on_clean_complex_plane"
                                if (use_complex_focus and bool(job.get("morph_contour_sizing", True)))
                                else "contour_on_selected_clean_complex_intensity" if use_complex_focus
                                else "contour_on_selected_full_frame_intensity"
                            ),
                            calibration_compatibility=skipped_calibration)
        elif single_radial and radial_spec["adaptive"]:
            manifest.update(coarse_model="YOLO26n-P2_epoch_140_and_two_view_CNN",
                            local_focus=dict(planes=13, step_mm_by_estimated_diameter={"up_to_100_um": .5, "above_100_um": .25},
                                             response_channels=7, flow_damping_strength=.5,
                                             radial_depth_step_mm=1., radial_template_diameter_um=[30., 290.],
                                             radial_template_diameter_step_um=5.),
                            diameter_method="SizeNet_on_96px_reconstruction")
        elif single_radial:
            manifest.update(coarse_model="YOLO26n-P2_epoch_150_irregular_and_two_view_CNN",
                            local_focus=dict(planes=radial_spec["layers"], step_mm=1, response_channels=7,
                                             flow_damping_strength=.5, radial_depth_step_mm=1.,
                                             radial_template_diameter_um=[30., 290.],
                                             radial_template_diameter_step_um=5.),
                            diameter_method="SizeNet_on_96px_reconstruction")
        elif direct_model_depth:
            focus_method = (f"direct_{pipeline}_3d_depth" if b5_planb else
                            "direct_ortho_dual_pga_3d_depth" if b5_ortho_pga else
                            "direct_clean_pod4_3d_depth" if b5_clean_pod4 else
                            "direct_holoresnet_v5_phys_3d_depth" if b5_v5_phys else
                            "direct_holoresnet_v4_dual_pga_3d_depth" if b5_v4_dual else
                            "direct_holoresnet_v4_raw_only_3d_depth" if b5_v4_raw else
                            "direct_holoresnet_b5_3d_depth" if b5 else
                            "direct_phys_deform_v2_3d_depth")
            manifest["local_focus"] = dict(method=focus_method,
                                           axial_slabs=20,
                                           optical_planes=160 if model_pitch <= 4.5 else 80)
            manifest["diameter_method"] = "contour_on_selected_full_frame_intensity"
        else:
            manifest["local_focus"] = dict(planes=9, step_mm=1, acceptance_radius_mm=focus_policy["radius"],
                                           refinement_gain=focus_policy["gain"])
        if overlap3d:
            manifest.update(candidate_model=pipeline, candidate_feature_grid=dict(model_group=group,
                            pixel_size_um=model_pitch, xy_stride_px=2, axial_slabs=20, optical_planes=80,
                            role="xy_candidates_and_object_depth_prior"),
                            overlap3d_v2=dict(release=OVERLAP3D_RELEASE, precision=str(overlap_detector.dtype),
                                              candidate_depth_mm=[0, 100], background="protected_svd6_24_references",
                                              context="same_recording_within_selected_stage",
                                              t3=overlap_detector.net.use_t3,
                                              physical_prior_half_width_mm=POINT_PRIOR_RADIUS_MM if physical_focus else None))
            if not physical_focus:
                manifest["coarse_model"] = pipeline
        elif b5:
            b5_key = (pipeline if b5_planb else
                      "ortho_dual_pga" if b5_ortho_pga else
                      "clean_pod4" if b5_clean_pod4 else
                      "holoresnet_v5_phys" if b5_v5_phys else
                      "holoresnet_v4_dual_pga" if b5_v4_dual else
                      "holoresnet_v4_raw_only" if b5_v4_raw else
                      "holoresnet_b5")
            b5_info = dict(
                release=(TRAIN010_RELEASE if (b5_planb or b5_ortho_pga or b5_clean_pod4) else
                         V5_RELEASE if b5_v5_phys else
                         V4_B5_RELEASE if (b5_v4_dual or b5_v4_raw) else B5_RELEASE),
                checkpoint=(f"v5_{pipeline}_step400_ema" if b5_planb else
                            "v5_ortho_dual_pga_step400_ema" if b5_ortho_pga else
                            "v5_clean_pod4_step400_ema" if b5_clean_pod4 else
                            "v5_phys_step100_ema" if b5_v5_phys else
                            "v4_dual_pga_step400_ema" if b5_v4_dual else
                            "v4_raw_only_step400_ema" if b5_v4_raw else "step600_ema"),
                decoder="decode_phys_v5" if b5_v5_family else "decode_v3",
                precision=str(b5_detector.dtype),
                candidate_depth_mm=([float(job.get("v5_z_min_mm", 0.0)), float(job.get("v5_z_max_mm", 100.0))]
                                    if (b5_v5_family and str(job.get("v5_band_mode", "full100")) == "band_5cm")
                                    else [0, 100]),
                v5_band_mode=str(job.get("v5_band_mode", "full100")) if b5_v5_family else None,
                candidate_budget=cap if b5_threshold is None else None,
                score_threshold=b5_threshold,
                decoder_limit=B5_DECODE_LIMIT,
                background=(f"planb_phys_subspace_mixer_{pipeline}" if b5_planb else
                            "ortho_3slot_naive_static_clean_logpod4_simplex_pga" if b5_ortho_pga else
                            "clean_logpod4_single_slot" if b5_clean_pod4 else
                            "b4_logband_rank6_pod_and_learnable_phys_slot_attn" if b5_v5_phys else
                            "protected_rank4_pod_and_learnable_phys_slot_attn" if b5_v4_dual else
                            "single_frame_raw_only" if b5_v4_raw else "protected_rank4_pod_and_dn_gated_static"),
                context=("none" if b5_v4_raw else "same_stage_contiguous_12_exclude_t_and_neighbors"),
                reference_count=0 if b5_v4_raw else B5_REFERENCE_COUNT,
                target_window=1 if b5_v4_raw else B5_WINDOW,
                fallback=("none" if b5_v4_raw else "same_checkpoint_raw_branch"),
                physical_prior_half_width_mm=POINT_PRIOR_RADIUS_MM if physical_focus else None,
            )
            manifest.update(candidate_model=pipeline, candidate_feature_grid=dict(model_group=group,
                            pixel_size_um=model_pitch, xy_stride_px=2, axial_slabs=20,
                            optical_planes=160 if model_pitch <= 4.5 else 80,
                            role="xy_candidates_and_object_depth_prior"),
                            **{b5_key: b5_info})
            if not physical_focus:
                manifest["coarse_model"] = pipeline
        elif phys_deform:
            manifest.update(candidate_model=pipeline, candidate_feature_grid=dict(model_group=group,
                            pixel_size_um=model_pitch, xy_stride_px=2, axial_slabs=20,
                            optical_planes=160 if model_pitch <= 4.5 else 80,
                            role="xy_candidates_and_object_depth_prior"),
                            phys_deform_v2=dict(release=PHYS_DEFORM_RELEASE, precision=str(phys_deform_detector.dtype),
                                                candidate_depth_mm=[0, 100],
                                                background="seq12_dual_static_pod_with_tenengrad",
                                                context="same_recording_within_selected_stage",
                                                physical_prior_half_width_mm=POINT_PRIOR_RADIUS_MM if physical_focus else None))
            if not physical_focus:
                manifest["coarse_model"] = pipeline
        if hybrid:
            manifest["local_focus"]["coordinate"] = "actual_object_grid" if physical_focus or b5 else "inference_reference_grid"
            manifest.update(release=(PHYS_DEFORM_RELEASE if phys_deform else
                                     OVERLAP3D_RELEASE if overlap3d else
                                     TRAIN010_RELEASE if (b5_planb or b5_ortho_pga or b5_clean_pod4) else
                                     V5_RELEASE if b5_v5_phys else
                                     V4_B5_RELEASE if (b5_v4_dual or b5_v4_raw) else
                                     B5_RELEASE if b5 else
                                     radial_spec["release"] if single_radial else RELEASE),
                            selected_images=[str(path) for path in images],
                            background_selection="combustion_flow_for_three_or_more_frames",
                            scientific_planes=planes, sensor_pixel_size_um=20,
                            optical_magnification=magnification,
                            magnification_source=optical_settings.magnification_source,
                            inference_geometry=(dict(model_group=None, reference_pixel_size_um=None,
                                                     depth_scale_to_run_grid=1., diameter_scale_to_run_grid=1.)
                                                if physical_focus else
                                                dict(model_group=group, reference_pixel_size_um=model_pitch,
                                                     depth_scale_to_run_grid=depth_scale,
                                                     diameter_scale_to_run_grid=diameter_scale)),
                            substrate_threshold=substrate_threshold,
                            substrate_masked_px=int(excluded.sum()) if excluded is not None else 0,
                            substrate_mask_fraction=float(excluded.mean()) if excluded is not None else 0.,
                            substrate_mask_touches_top=bool(excluded is not None and excluded[0].any()),
                            all_focus=dict(direction=fusion["direction"], quantity="intensity", frame_file=ALL_FOCUS_NAME,
                                           clean_frame_file=ALL_FOCUS_CLEAN_NAME,
                                           input_scaling="raw_median_normalized", display_mapping=INTENSITY_DISPLAY_MAPPING,
                                           box_margin_px=FOCUS_BOX_MARGIN_PX,
                                           copy_directory=str(focus_copies) if focus_copies else None),
                            particle_merge=dict(**merge, depth_tolerance_mm=.3 / magnification,
                                                area_source="measured_equivalent_area_or_both_box_areas",
                                                representative="highest_confidence"))
            if profile is not None:
                profile_path = optical_settings.profile_path
                with profile_path.open("rb") as stream:
                    profile_sha256 = file_digest(stream, "sha256").hexdigest()
                manifest["lens_calibration"] = dict(file="lens_calibration.json", source=str(profile_path),
                                                    sha256=profile_sha256,
                                                    depth_coordinate=profile["axial_coordinate"],
                                                    reference_magnification=profile["geometry"]["nominal_magnification"],
                                                    depth_scale_from_run_grid=(magnification / profile["geometry"]["nominal_magnification"]) ** 2,
                                                    depth_mapping="paraxial_pixel_grid_scaling")
            if not use_yolo and not physical_focus and not direct_model_depth:
                manifest["local_focus"]["flow_damping_strength"] = focus_policy["flow"]
            if radial_model is not None:
                manifest["large_particle_refinement"] = dict(PARAMETERS, magnification=20. / model_pitch,
                                                               coordinate="inference_reference_grid")
            if tiny_requested:
                manifest["budgeted_small_depth"] = dict(
                    version=TINY_RELEASES[-1].name, pipeline="current", sensor_shape_px=list(TINY_SENSOR_SHAPE[::-1]),
                    min_contiguous_frames=3, max_context_frames=6, priority="after_optional_large_particle_fit",
                )
            if not plate_focus:
                manifest["large_particle_soot_review"] = soot_review_manifest(soot_review_cfg)
        if combustion_flow:
            manifest["combustion_flow_pod"] = dict(
                frames=[str(path) for path in flow_frames],
                requested_rank=flow_rank,
                smoothing_sigma_px=FLOW_POD_SMOOTHING_PX, reliability_floor=FLOW_RELIABILITY_FLOOR,
                signal_floor=FLOW_SIGNAL_FLOOR, scoring=("raw_roi_score_minus_half_pod_roi_score" if physical_focus
                                                       else "depth_local_contrast_and_gradient_reliability"),
            )
            if flow_windows:
                manifest["combustion_flow_pod"]["windows"] = [
                    dict(first_frame=index, frames=list(map(str, paths)), rank=min(flow_rank, len(paths) - 1))
                    for index, paths in flow_windows.items()
                ]
            else:
                manifest["combustion_flow_pod"]["rank"] = len(flow_model.modes) if flow_model is not None else 0
            if neural_flow is not None:
                flame_weight_dir.mkdir()
                manifest["combustion_flow_pod"].update(
                    neural_flow.manifest(), smoothing_sigma_px=None, spatial_weights=flame_weight_dir.name,
                    completed_window_fits=[],
                )
        write_json(output / "run_manifest.json", manifest)

        def unmasked(points, mask):
            if mask is None:
                return points
            xy = np.rint(points[:, :2]).astype(int)
            return points[~mask[xy[:, 1].clip(0, mask.shape[0] - 1), xy[:, 0].clip(0, mask.shape[1] - 1)]]

        def mask_for_frame(image, gray):
            if substrate_reference is None:
                return initial_mask
            return tracked_substrate_mask(substrate_reference, image, gray)

        def frame_inputs():
            nonlocal tiny_refiner
            if not tiny_requested or pipeline != "current":
                for image in images:
                    yield image, None, None, "incompatible_positioning" if tiny_requested else "off"
                return
            for start, end in tiny_windows(images):
                check_stop()
                batch = images[start:end]
                if len(batch) < 3:
                    for image in batch:
                        yield image, None, None, "insufficient_contiguous_frames"
                    continue
                gray_batch = [read_gray(image) for image in batch]
                if any(gray.shape != TINY_SENSOR_SHAPE for gray in gray_batch):
                    for image, gray in zip(batch, gray_batch, strict=True):
                        yield image, (gray, None, 0, 0, 0., None), None, "incompatible_sensor_shape"
                    continue
                if initial_mask is not None and initial_mask.shape != TINY_SENSOR_SHAPE:
                    raise ValueError("基底掩膜与所选全息图的尺寸不一致。")
                if tiny_refiner is None:
                    from hybrid_tiny_depth import TinyDepthRefiner

                    model_paths.update(verify_assets(*TINY_ASSET_KEYS))
                    tiny_refiner = TinyDepthRefiner(optics, device)
                    manifest["budgeted_small_depth"].update(
                        budget=tiny_refiner.policy["budget"], max_queries=tiny_refiner.policy["max_queries"],
                        action_costs=dict(zip(tiny_refiner.views.ACTION_NAMES, tiny_refiner.views.ACTION_COSTS, strict=True)),
                    )
                    write_json(output / "run_manifest.json", manifest)
                rows = []
                pct = 100 * start / len(images)
                for offset, gray in enumerate(gray_batch, start):
                    check_stop()
                    tick = time.perf_counter()
                    progress(pct, f"帧 {offset + 1}/{len(images)} · 小颗粒轨迹粗定位")
                    points = predict(spatial_model, spatial_features(gray, group, device, check_stop, pitch_um=model_pitch), device, tta=True)
                    mask = mask_for_frame(images[offset], gray)
                    spatial = unmasked(points, mask)
                    rows.append((gray, spatial[:cap], len(points), len(points) - len(spatial),
                                 1000 * (time.perf_counter() - tick), mask))
                progress(pct, f"帧 {start + 1}–{end}/{len(images)} · 准备小颗粒条纹轨迹")
                shared = tiny_refiner.prepare(gray_batch, [row[1] for row in rows], check_stop)
                for i, (image, row) in enumerate(zip(batch, rows, strict=True)):
                    yield image, row, (shared, i), "ready"

        for index, (image, cached, tiny_context, tiny_state) in enumerate(frame_inputs(), 1):
            check_stop()
            pct = 100 * (index - 1) / len(images)
            prefix = f"帧 {index}/{len(images)}"
            storage_profile = str(job.get("storage_profile", "full") or "full")
            skip_legacy_overlays = bool(hybrid and storage_profile in ("balanced", "compact") and not focus_copies)
            if index in flow_windows and need_flow_model:
                paths = flow_windows[index]
                if neural_flow is not None:
                    progress(pct, f"{prefix} · 当前燃烧帧拟合 {flow_rank} 阶火焰 POD")
                    carrier, weights, flow_details = neural_flow.fit(paths, initial_mask, check_stop)
                    window_flame = {path: frame for path, frame in zip(paths, carrier, strict=True)}
                    for offset, weight in enumerate(weights, index):
                        Image.fromarray(weight).save(flame_weight_dir / f"f{offset:05d}.png")
                    manifest["combustion_flow_pod"]["completed_window_fits"].append(flow_details)
                    write_json(output / "run_manifest.json", manifest)
                else:
                    progress(pct, f"{prefix} · 从 {len(paths)} 张燃烧帧拟合流场 POD")
                    flow_model = PodBackground.from_images(
                        paths, device, check_stop, smoothing_px=FLOW_POD_SMOOTHING_PX, max_rank=flow_rank,
                    )
            progress(pct, f"{prefix} · 粗定位")
            gray = read_gray(image) if cached is None else cached[0]
            excluded = mask_for_frame(image, gray) if cached is None or cached[1] is None else cached[5]
            if excluded is None:
                excluded = np.zeros(gray.shape, dtype=bool)
            if excluded.shape != gray.shape:
                raise ValueError(f"输入序列的图像尺寸不一致：{image}")
            background = read_gray(references[image]) if paired else None
            if background_set is not None:
                background = background_set.mean.clip(1, 254)
            if background is not None and background.shape != gray.shape:
                raise ValueError(f"背景和处理图像的尺寸不一致：{image}")
            fitted_pixels = None
            aligned, temporal_state = None, "legacy"
            previous_path = previous_images[index-1]
            coarse_start = time.perf_counter()
            candidates_before_mask = candidates_masked = 0

            def detect(reference):
                signal = relative_signal(gray, reference)
                features = refocus_features(signal, group, device, check_stop)
                result = detect_particles(detector, features, device, confidence, check_stop)
                indices = np.rint(box_centers(result[:, :4])).astype(int)
                inside = excluded[indices[:, 1].clip(0, gray.shape[0] - 1),
                                  indices[:, 0].clip(0, gray.shape[1] - 1)]
                return signal, result[~inside]

            if not legacy and not (b5 and skip_legacy_overlays):
                previous = prior_gray if previous_path == prior_path else None
                if previous_path is not None and previous is None:
                    try:
                        previous = read_gray(previous_path)
                    except OSError:
                        previous = None
                aligned, temporal_state = registered_previous(gray, previous)

            if legacy:
                if background_set is not None:
                    _, preliminary = detect(background)
                    background, fitted_pixels = background_set.fit(gray, preliminary[:, :4], excluded)
                signal, detected = detect(background)
                boxes = detected[:, :4]
                coarse = estimate_depth(depth_model, gray, boxes, group, device, check_stop)
                sources = np.full(len(boxes), "legacy")
            elif use_yolo:
                detected, coarse, candidates_before_mask, candidates_masked = radial_chain.candidates(
                    gray, excluded, cap, check_stop, confidence=scan["detector_confidence"] if physical_focus else .001)
                boxes = detected[:, :4]
                sources = np.full(len(boxes), radial_spec["source"])
                signal = raw_signal(gray)
            else:
                def outside_substrate(points):
                    nonlocal candidates_before_mask, candidates_masked
                    if physical_focus and not b5:
                        points = points[points[:, 3] >= scan["detector_confidence"]]
                    kept = unmasked(points, excluded)
                    if hybrid:
                        candidates_before_mask += len(points)
                        candidates_masked += len(points) - len(kept)
                    return kept

                if b5:
                    _use_subrange_margin = (
                        b5_v5_family
                        and not b5_v5_phys
                        and physical_focus
                        and str(job.get("v5_band_mode", "native")).strip().lower() == "band_5cm"
                    )
                    if _use_subrange_margin:
                        candidates, b5_metadata = b5_detector.predict(
                            image, gray, check_stop,
                            candidate_limit=B5_CANDIDATE_BUDGET if b5_threshold is None else B5_DECODE_LIMIT,
                            subrange_margin_mm=2.0,
                        )
                    else:
                        candidates, b5_metadata = b5_detector.predict(
                            image, gray, check_stop,
                            candidate_limit=B5_CANDIDATE_BUDGET if b5_threshold is None else B5_DECODE_LIMIT,
                        )
                    temporal_state = b5_metadata["mode"]
                    b5_metadata.update(decoded_candidates=len(candidates), score_threshold=b5_threshold)
                    if b5_threshold is None:
                        points = outside_substrate(candidates)[:cap]
                    else:
                        points = outside_substrate(candidates[candidates[:, 3].astype(np.float64) >= b5_threshold])
                    b5_metadata["selected_candidates"] = len(points)
                    sources = np.full(len(points), pipeline)
                elif overlap3d:
                    candidates, overlap_metadata = overlap_detector.predict(image, gray, check_stop)
                    temporal_state = overlap_metadata["mode"]
                    points = outside_substrate(candidates)[:cap]
                    sources = np.full(len(points), pipeline)
                elif phys_deform:
                    candidates, phys_deform_metadata = phys_deform_detector.predict(image, gray, check_stop)
                    temporal_state = phys_deform_metadata["mode"]
                    points = outside_substrate(candidates)[:cap]
                    sources = np.full(len(points), pipeline)
                elif cached is not None and cached[1] is not None:
                    _, points, candidates_before_mask, candidates_masked, _, _ = cached
                    sources = np.full(len(points), "current_frame")
                elif pipeline == "difference_only" and aligned is not None:
                    inputs = difference_features(gray, aligned, group, only=True)
                    points = outside_substrate(predict(temporal_model, inputs, device, tta=True))[:cap]
                    sources = np.full(len(points), "difference_only")
                    temporal_state = "difference_only"
                else:
                    features = spatial_features(gray, group, device, check_stop, pitch_um=model_pitch)
                    spatial = outside_substrate(predict(spatial_model, features, device, tta=True))
                    points = spatial[:cap]
                    sources = np.full(len(points), "current_frame")
                    if pipeline == "automatic" and aligned is not None:
                        temporal = outside_substrate(predict(temporal_model, difference_features(gray, aligned, group), device))
                        points, sources = add_candidates(spatial, temporal, cap, prior_points if prior_path == previous_path else None)
                        temporal_state = "supplemented" if np.any(sources == "temporal_supplement") else "no_additional_candidate"
                    elif pipeline == "microburst" and aligned is not None:
                        temporal_state = "event_change_only"
                prior_points = points
                coarse = points[:, 2]
                nominal = np.full(len(points), (max(POINT_SPANS_UM) if physical_focus else 82.) / pitch,
                                  dtype=np.float32)
                detected = candidate_boxes(points, nominal)
                boxes = detected[:, :4]
                if background_set is not None:
                    background, fitted_pixels = background_set.fit(gray, boxes, excluded)
                signal = relative_signal(gray, background) if background is not None else raw_signal(gray)

            coarse_ms = 1000 * (time.perf_counter() - coarse_start)
            if cached is not None:
                coarse_ms += cached[4]
            if not physical_focus:
                progress(pct, f"{prefix} · 注意力精聚焦（{len(boxes)} 粒）")
            sizing_signal = signal if not legacy and background is None else raw_signal(gray)
            review_ctx = (getattr(b5_detector, "last_review_context", None)
                          if (b5 and (b5_v4_dual or b5_v4_raw or b5_v5_family)) else None)
            if not legacy and not use_yolo and not physical_focus and len(boxes):
                if soot_review_cfg.enabled and soot_review_cfg.use_stage0_overflow_guard:
                    seeds, _ = measure_contours_guarded(
                        sizing_signal, gray, boxes, coarse * depth_scale, group, device, check_stop,
                        adaptive=True, pitch_um=pitch, ctx=review_ctx, cfg=soot_review_cfg,
                        collect_review_bodies=False,
                    )
                else:
                    seeds = measure_contours(sizing_signal, boxes, coarse * depth_scale, group, device, check_stop,
                                             adaptive=True, pitch_um=pitch)
                spans = np.array([np.clip(s["longest_diameter_um"] / pitch, 4, 240) if s else nominal[i]
                                  for i, s in enumerate(seeds)], dtype=np.float32)
                detected = candidate_boxes(points, spans)
                boxes = detected[:, :4]
            predicted_flow = window_flame.get(image.resolve()) if neural_flow is not None else None
            if flow_model is not None and len(boxes):
                predicted_flow, fitted_pixels = flow_model.fit(gray, boxes, excluded)
            physical_reconstructor = None
            complex_review_bodies = {}
            if physical_focus and use_complex_focus:
                import complex_physical_focus_v2p1 as cpf_v2

                progress(pct, f"{prefix} · 无截断复数波前共识精对焦 ALGO-007 v2.3（{len(boxes)} 个候选）")
                focus_attn = (getattr(b5_detector, "last_focus_attn_map", None)
                              if (b5 and (b5_v4_dual or b5_v4_raw or b5_v5_family)) else None)
                centers_xy = box_centers(boxes)
                pred_d_nb = cpf_v2.decode_scale_priors_v2(
                    centers_xy, coarse, review_ctx,
                    pitch_um=float(pitch), use_floor=True, apply_phys_cap=True,
                )
                all_nb_nx5 = (
                    np.column_stack((centers_xy[:, 0], centers_xy[:, 1], coarse, detected[:, 4], pred_d_nb)).astype(np.float64)
                    if len(centers_xy) else None
                )
                boxes, physical_results, physical_summary, contours, complex_review_bodies = (
                    cpf_v2.search_and_measure_complex_focus_v2(
                        gray, centers_xy, detected[:, 4], coarse, pitch, scan, fusion["direction"],
                        device, check_stop,
                        cfg=cpf_v2.FocusV2Config.algo007_full(),
                        review_ctx=review_ctx, attention_map=focus_attn,
                        all_neighbors=all_nb_nx5,
                        use_morph_segmenter=bool(job.get("morph_contour_sizing", True)),
                        review_trigger_um=float(soot_review_cfg.trigger_diam_um),
                        return_review_bodies=True,
                    )
                )
                detected[:, :4] = boxes
            elif physical_focus:
                progress(pct, f"{prefix} · 实际物方粗扫与精聚焦（{len(boxes)} 个候选）")
                physical_reconstructor = make_reconstructor(image, magnification, gpu)
                flow_background = predicted_flow if fitted_pixels is not None and fitted_pixels >= 100 else None
                if use_yolo:
                    physical_results, physical_summary = search_focus(
                        physical_reconstructor, boxes, detected[:, 4], scan, fusion["direction"], check_stop,
                        flow_background=flow_background)
                    if plate_focus:
                        raw_board = dict(physical_summary, candidates=len(boxes))
                        raw_depth = raw_board["board_z_mm"]
                        recovery_scan = scan
                        if raw_depth is not None:
                            radius = 2 * scan["coarse_step_mm"]
                            recovery_scan = dict(scan, start_mm=max(scan["start_mm"], raw_depth - radius),
                                                 stop_mm=min(scan["stop_mm"], raw_depth + radius))
                        progress(pct, f"{prefix} · 在重建层复核标定圆点")
                        recovered, recovery = find_reconstructed_board(
                            physical_reconstructor, recovery_scan, fusion["direction"], check_stop, excluded=excluded,
                            cap=cap)
                        adopted_board = (recovered is not None and
                                         recovered[2]["board_support"] > raw_board.get("board_support", 0))
                        if adopted_board:
                            detected, physical_results, physical_summary = recovered
                            boxes = detected[:, :4]
                            sources = np.full(len(boxes), "board_reconstructed_circles")
                            if raw_depth is not None and physical_summary["board_z_mm"] != raw_depth:
                                recovery["physical_candidate_z_mm"] = physical_summary["board_z_mm"]
                                physical_summary["board_z_mm"] = raw_depth
                                physical_results = [replace(result, depth=raw_depth, score=None)
                                                    if result.depth is not None else result for result in physical_results]
                        physical_summary["raw_board"] = raw_board
                        physical_summary["board_recovery"] = dict(recovery, adopted=adopted_board)
                else:
                    focus_attn = (getattr(b5_detector, "last_focus_attn_map", None)
                                  if (b5 and (b5_v4_dual or b5_v4_raw or b5_v5_family)) else None)
                    boxes, physical_results, physical_summary = search_point_focus(
                        physical_reconstructor, box_centers(boxes), detected[:, 4], pitch, scan, fusion["direction"],
                        check_stop, flow_background=flow_background, depth_priors=coarse if has_depth_prior else None,
                        attention_map=focus_attn)
                    detected[:, :4] = boxes
                contours = measure_at_focus(physical_reconstructor, boxes, physical_results, pitch,
                                            fusion["direction"], check_stop)
            elif single_radial:
                radial_flow = raw_signal(predicted_flow) if neural_flow is not None and predicted_flow is not None else predicted_flow
                peaks, model_diameters = radial_chain.focus(gray, signal, radial_flow, boxes, detected[:, 4],
                                                           coarse, check_stop)
                adopted = np.isfinite(peaks)
                depths = np.where(adopted, peaks, coarse)
            elif direct_model_depth:
                peaks = coarse.copy()
                adopted = np.isfinite(coarse)
                depths = coarse.copy()
            else:
                flow_signal = raw_signal(predicted_flow) if predicted_flow is not None else None
                peaks = focus_peaks(attention, signal, boxes, coarse, group, device, check_stop,
                                    extent=None if legacy else DEPTH_MM, flow_signal=flow_signal,
                                    flow_strength=focus_policy["flow"], pitch_um=model_pitch)
                adopted = np.abs(peaks - coarse) <= focus_policy["radius"]
                depths = np.where(adopted, coarse + focus_policy["gain"] * (peaks - coarse), coarse)
            if radial_model is not None:
                progress(pct, f"{prefix} · 大颗粒条纹拟合")
                fit = np.full(len(boxes), np.nan, np.float32)
                fit_diameter = np.full(len(boxes), np.nan, np.float32)
                fit_correlation = np.zeros(len(boxes), np.float32)
                radial_accepted = np.zeros(len(boxes), dtype=bool)
                if single_radial:
                    # Radial pipelines already own every candidate's depth; only boxes large
                    # enough to carry a measurable radial signature are worth the template fit.
                    spans = (boxes[:, 2:4] - boxes[:, :2]).clip(.01)
                    large = np.flatnonzero(np.sqrt(np.prod(spans, axis=1)) * model_pitch >= PARAMETERS["min_diam"])
                else:
                    large = np.arange(len(boxes))
                if len(large):
                    fitted, fitted_diameter, fitted_correlation, accepted = radial_model.fit(
                        gray, box_centers(boxes)[large], coarse[large], check_stop)
                    if single_radial:
                        # The refiner templates span 0-100 mm; the radial chain only has 0-50 mm.
                        # Never publish a depth outside the chain's physical range, and drop fits
                        # pinned to the template's largest diameter (the library cannot represent them).
                        ceiling = float(PARAMETERS["diameter_range_um"][1] - PARAMETERS["diameter_step_um"])
                        accepted &= (fitted >= 0.) & (fitted <= RADIAL_EXTENT) & (fitted_diameter < ceiling)
                    fit[large], fit_diameter[large], fit_correlation[large] = fitted, fitted_diameter, fitted_correlation
                    radial_accepted[large] = accepted
                depths[radial_accepted] = fit[radial_accepted]
                adopted |= radial_accepted
            tiny_ran = tiny_context is not None and tiny_context[0] is not None and len(boxes) > 0
            if tiny_ran:
                progress(pct, f"{prefix} · 小颗粒预算精对焦")
                blocked = radial_accepted if radial_model is not None else np.zeros(len(boxes), dtype=bool)
                new_depths, probability, eligible, decisions, query_order, spent = tiny_refiner.refine(
                    gray, *tiny_context, depths, blocked, check_stop)
                changed = np.abs(new_depths - depths) > 1e-6
                adopted |= changed
                depths = new_depths
            progress(pct, f"{prefix} · 轮廓定径与统计")
            review_body_map = {}
            if not physical_focus:
                reconstruction_depths = depths * depth_scale
                if soot_review_cfg.enabled and soot_review_cfg.use_stage0_overflow_guard and not legacy:
                    contours, review_body_map = measure_contours_guarded(
                        sizing_signal, gray, boxes, reconstruction_depths, group, device, check_stop,
                        adaptive=True, include_bbox=hybrid, pitch_um=pitch,
                        ctx=review_ctx, cfg=soot_review_cfg, collect_review_bodies=True,
                    )
                else:
                    contours = measure_contours(sizing_signal, boxes, reconstruction_depths, group, device, check_stop,
                                                adaptive=not legacy, include_bbox=hybrid, pitch_um=pitch)
            overlay = None if skip_legacy_overlays else Image.fromarray(gray).convert("RGB")
            draw = None if overlay is None else ImageDraw.Draw(overlay)
            records = []
            for i, (box, center, contour) in enumerate(zip(detected, box_centers(boxes), contours, strict=True)):
                coordinates = list(map(float, box[:4]))
                record = dict(
                    source_image=str(image), frame_index=index, particle_id=i + 1, confidence=float(box[4]),
                    **dict(zip(FIELDS[4:8], coordinates, strict=True)),
                    detection_x_px=float(center[0]), detection_row_px_from_top=float(center[1]),
                    coarse_z_mm=physical_results[i].coarse if physical_focus else float(coarse[i] * depth_scale),
                    focus_peak_z_mm=(physical_results[i].depth if physical_focus else
                                     float(peaks[i] * depth_scale) if np.isfinite(peaks[i]) else None),
                    reconstruction_z_mm=physical_results[i].depth if physical_focus else float(reconstruction_depths[i]),
                    refinement_applied=physical_results[i].depth is not None if physical_focus else bool(adopted[i]),
                    measurement_valid=contour is not None, size_reason="" if contour else "no_valid_contour",
                    candidate_source=str(sources[i]),
                )
                if has_depth_prior:
                    record["candidate_z_mm"] = float(coarse[i])
                if radial_model is not None:
                    record.update(depth_method="radial_diffraction" if radial_accepted[i] else "local_focus",
                                  radial_fit_z_mm=float(fit[i] * depth_scale),
                                  radial_fit_diameter_um=float(fit_diameter[i] * diameter_scale),
                                  radial_fit_correlation=float(fit_correlation[i]))
                if tiny_ran:
                    action = tiny_refiner.q.OUTCOMES[decisions[i]]
                    if changed[i] and radial_model is not None:
                        record["depth_method"] = "budgeted_small_depth"
                    record.update(small_depth_eligible=bool(eligible[i]), small_probability=float(probability[i]),
                                  small_depth_action=action if eligible[i] else "",
                                  small_depth_budget=int(spent[i]),
                                  small_depth_observations=" ".join(tiny_refiner.views.ACTION_NAMES[a]
                                                                    for a in query_order[i] if a >= 0),
                                  small_depth_changed=bool(changed[i]))
                if physical_focus and use_complex_focus:
                    record["prior_diameter_px"] = float(max(coordinates[2] - coordinates[0], coordinates[3] - coordinates[1]))
                if contour:
                    contour["image_area_px"] = contour.pop("apparent_area_px")
                    contour["image_area_um2"] = contour.pop("apparent_area_um2")
                    record.update(contour)
                    record["centroid_y_px"] = gray.shape[0] - contour["centroid_row_px_from_top"]
                    record["centroid_x_um"] = contour["centroid_x_px"] * pitch
                    record["centroid_y_um"] = record["centroid_y_px"] * pitch
                    # SW-Fix-2: tighten box_*_px to measured ALGO-005 contour while preserving
                    # prior_diameter_px + detection_x/y for 100% batch-vs-2D focus-curve parity
                    if (
                        physical_focus
                        and use_complex_focus
                        and "contour_left_px" in contour
                        and "contour_top_px" in contour
                        and "contour_right_px" in contour
                        and "contour_bottom_px" in contour
                    ):
                        cl = float(contour["contour_left_px"])
                        ct = float(contour["contour_top_px"])
                        cr = float(contour["contour_right_px"])
                        cb = float(contour["contour_bottom_px"])
                        if cr > cl and cb > ct:
                            pad_px = 1.5
                            record["box_left_px"] = max(0.0, cl - pad_px)
                            record["box_top_px"] = max(0.0, ct - pad_px)
                            record["box_right_px"] = min(float(gray.shape[1]), cr + pad_px)
                            record["box_bottom_px"] = min(float(gray.shape[0]), cb + pad_px)
                if physical_focus:
                    focus = physical_results[i]
                    status = "focus_without_contour" if focus.status == "accepted" and contour is None else focus.status
                    record.update(focus_status=status, focus_score=focus.score, focus_prominence=focus.prominence,
                                  focus_alternative_z_mm=focus.alternative)
                    if focus.depth is None:
                        record["size_reason"] = "unresolved_focus"
                    elif status in ("suppressed_coplanar_duplicate", "suppressed_large_particle_shadow"):
                        record["size_reason"] = status
                elif single_radial:
                    measured = float(model_diameters[i] * diameter_scale)
                    valid_size = bool(adopted[i] and np.isfinite(measured) and measured > 0)
                    contour_size = record.get("apparent_equivalent_diameter_um")
                    record.update(measurement_valid=valid_size, size_reason="" if valid_size else "invalid_model_size",
                                  apparent_equivalent_diameter_um=measured if valid_size else None,
                                  model_equivalent_diameter_um=measured if valid_size else None,
                                  contour_equivalent_diameter_um=contour_size, contour_valid=contour is not None)
                if not hybrid and draw is not None:
                    draw.rectangle(coordinates, outline="#71aaff" if sources[i].startswith(("temporal", "difference"))
                                   else "#32ebbc" if record["measurement_valid"] else "#ffb66c", width=1)
                records.append(record)
            if b5 and b5_metadata.get("effective_band_mode") == "native_subrange_filter":
                z_rng = b5_metadata.get("z_range_mm")
                if z_rng and len(z_rng) == 2:
                    zlo_f, zhi_f = float(z_rng[0]), float(z_rng[1])
                    records = [
                        r for r in records
                        if r.get("reconstruction_z_mm") is not None
                        and zlo_f <= float(r["reconstruction_z_mm"]) <= zhi_f
                    ]
            soot_review_summary = None
            if soot_review_cfg.enabled and records:
                if physical_focus:
                    if complex_review_bodies:
                        # Prefer direct S3v2 masks (zero blind spot on irregular/soot contours);
                        # only fall back to S0 re-extraction for any missing triggered record.
                        missing_recs = [
                            r for r in records
                            if r.get("measurement_valid")
                            and float(r.get("apparent_equivalent_diameter_um") or 0.0) >= soot_review_cfg.trigger_diam_um
                            and r["particle_id"] not in complex_review_bodies
                        ]
                        review_body_map = dict(complex_review_bodies)
                        if missing_recs:
                            review_body_map.update(build_review_bodies_at_depths(
                                sizing_signal, missing_recs, group, pitch, device, soot_review_cfg
                            ))
                    else:
                        review_body_map = build_review_bodies_at_depths(
                            sizing_signal, records, group, pitch, device, soot_review_cfg
                        )
                records, soot_review_summary = review_large_particles_frame(
                    sizing_signal, gray, records, review_body_map, review_ctx, group, pitch, device, soot_review_cfg
                )
            if hybrid:
                before_merge = len(records)
                records, merged = merge_particles(records, magnification, merge, preserve_model_depth=has_depth_prior)
                if profile is not None:
                    for record in records:
                        record["calibration_requested"] = 1
                        if record["reconstruction_z_mm"] is None:
                            record["calibration_status"] = "missing_measurement"
                            continue
                        record.update(calibrated_particle(profile, record["reconstruction_z_mm"],
                                                        2*np.sqrt(record.get("image_area_px", 0)/np.pi),
                                                        record.get("centroid_x_px", np.nan), record.get("centroid_y_px", np.nan),
                                                        reconstruction_magnification=magnification))
                if overlay is not None:
                    draw_particle_boxes(overlay, records)
            events = tracker.update(records, aligned, gray, previous_path is not None and previous_path == prior_path) if tracker else []
            event_results.extend(dict(frame_index=index, source_image=str(image), **r) for r in events)
            if hybrid_events is not None:
                events = hybrid_events.get(index, [])
                if events and overlay is not None:
                    from hybrid_events import draw_events
                    draw_events(overlay, events)
            prior_path, prior_gray = image, gray
            summary = dict(source_image=str(image), frame_index=index, fitted_pixels=fitted_pixels,
                           coarse_ms=coarse_ms, temporal_state=temporal_state, microburst_event_count=len(events),
                           temporal_candidate_count=sum(row["candidate_source"] in ("temporal_supplement", "difference_only")
                                                        for row in records),
                           **diameter_summary(records, np))
            if substrate_reference is not None:
                summary.update(substrate_mask_pixels=int(excluded.sum()),
                               substrate_mask_pixels_added=int((excluded & ~initial_mask).sum()),
                               substrate_mask_pixels_removed=int((initial_mask & ~excluded).sum()))
            if hybrid:
                summary.update(candidates_before_mask=candidates_before_mask, candidates_masked=candidates_masked,
                               candidates_before_merge=before_merge, duplicate_boxes_merged=merged)
                if b5:
                    b5_key = (pipeline if b5_planb else
                              "ortho_dual_pga" if b5_ortho_pga else
                              "clean_pod4" if b5_clean_pod4 else
                              "holoresnet_v5_phys" if b5_v5_phys else
                              "holoresnet_v4_dual_pga" if b5_v4_dual else
                              "holoresnet_v4_raw_only" if b5_v4_raw else
                              "holoresnet_b5")
                    summary[b5_key] = b5_metadata
                elif overlap3d:
                    summary["overlap3d_v2"] = overlap_metadata
                elif phys_deform:
                    summary["phys_deform_v2"] = phys_deform_metadata
                if physical_focus:
                    summary["physical_focus"] = dict(physical_summary, status_counts=dict(
                        Counter(row["focus_status"] for row in records)))
                if soot_review_summary is not None:
                    summary["large_particle_soot_review"] = soot_review_summary
                if radial_model is not None:
                    summary["radial_refined_particle_count"] = sum(bool(radial_accepted[row["particle_id"] - 1])
                                                                   for row in records)
                if profile is not None:
                    summary["calibrated_particle_count"] = sum("calibrated_z_mm" in row for row in records)
                if tiny_requested:
                    summary.update(small_depth_state=tiny_state, small_depth_eligible_count=int(eligible.sum()) if tiny_ran else 0,
                                   small_depth_changed_count=int(changed.sum()) if tiny_ran else 0,
                                   small_depth_query_count=int((query_order >= 0).sum()) if tiny_ran else 0,
                                   small_depth_budget_units=int(spent.sum()) if tiny_ran else 0)
            check_stop()
            target = frames / f"{index:05d}_{image.stem}"
            extra = focus_copies / f"{target.name}_ALL_FOCUS.png" if focus_copies else None
            with TemporaryDirectory(dir=frames, prefix=".pending_") as temp:
                pending = Path(temp)
                board_z = physical_summary["board_z_mm"] if plate_focus else None
                if substrate_reference is not None:
                    Image.fromarray(excluded.astype(np.uint8) * 255).save(pending / "substrate_mask.png")
                write_csv(pending / "focused_particle_measurements.csv", records, include_bbox=hybrid,
                          include_radial=radial_model is not None, include_tiny=tiny_requested,
                          include_model_size=single_radial and not physical_focus, include_calibration=profile is not None,
                          include_physical_focus=physical_focus, include_model_depth=has_depth_prior,
                          include_soot_review=soot_review_cfg.enabled)
                if hybrid and planes is not None:
                    progress(pct, f"{prefix} · 导出同深度振幅与相位")
                    summary["scientific_planes"] = export_planes(
                        pending, image, records, planes, check_stop, magnification=magnification,
                        reconstructor=physical_reconstructor, board_z_mm=board_z)
                if hybrid:
                    write_json(pending / "focused_particle_measurements_metadata.json", {
                        "source_image": str(image), "effective_pixel_size_um": pitch,
                        "optical_magnification": magnification,
                        "z_coordinate_system": manifest["z_representation"],
                        "lens_calibration": manifest.get("lens_calibration"),
                    })
                    progress(pct, f"{prefix} · 合成 ALL FOCUS")
                    summary["all_focus"] = export_all_focus(pending, image, records, magnification, gpu,
                                                           fusion["direction"], check_stop,
                                                           reconstructor=physical_reconstructor,
                                                           unified_depth=board_z,
                                                           storage_profile=("full" if focus_copies else storage_profile))
                    if extra:
                        summary["all_focus"]["extra_file"] = str(extra)
                write_json(pending / "summary.json", summary)
                if overlay is not None:
                    overlay.save(pending / "particles.png")
                if aligned is not None and not skip_legacy_overlays:
                    delta = np.clip(128. + 2 * (aligned.astype(np.float32) - gray), 0, 255).astype(np.uint8)
                    Image.fromarray(delta).save(pending / "signed_difference.png")
                if tracker:
                    write_json(pending / "microburst_events.json", events)
                pending.rename(target)
            if extra:
                copy_all_focus(target / ALL_FOCUS_NAME, extra)
            frame_results.append(dict(output=str(target), **summary))
            particles.extend(records)
            progress(100 * index / len(images), f"{prefix} · 已保存 {len(records)} 粒")

    write_csv(output / "particle_measurements.csv", particles, include_bbox=hybrid, include_radial=radial_model is not None,
              include_tiny=tiny_requested, include_model_size=single_radial and not physical_focus,
              include_calibration=profile is not None, include_physical_focus=physical_focus,
              include_model_depth=has_depth_prior, include_soot_review=soot_review_cfg.enabled)
    batch = dict(frames=len(frame_results), per_frame=frame_results, **diameter_summary(particles, np))
    if hybrid:
        batch["substrate_mask_touches_top"] = manifest["substrate_mask_touches_top"]
        if radial_model is not None:
            batch["radial_refined_particle_count"] = sum(row["radial_refined_particle_count"] for row in frame_results)
    if tracker:
        write_json(output / "microburst_events.json", event_results)
        batch["microburst_event_count"] = len(event_results)
    write_json(output / "batch_summary.json", batch)
    return batch


def run_hybrid(job, output, progress, check_stop):
    from calibration_profile import OPTICAL_GROUPS, resolve_hybrid_optics
    from hybrid_event_modes import NEAR_EVENTS, event_mode
    from hybrid_release import (B5_PIPELINE, B5_RELEASE, V4_PGA_PIPELINE, V4_RAW_PIPELINE, V4_B5_RELEASE,
                                V5_PHYS_PIPELINE, V5_RELEASE,
                                ORTHO_PGA_PIPELINE, CLEAN_POD4_PIPELINE, TRAIN009_RELEASE,
                                PLANB_PIPELINES, TRAIN010_RELEASE,
                                OVERLAP3D_PIPELINES, OVERLAP3D_RELEASE,
                                PHYS_DEFORM_PIPELINE, PHYS_DEFORM_RELEASE,
                                RADIAL_PIPELINE, RADIAL_PIPELINES, RADIAL_SPECS, RELEASE, event_windows,
                                upgrade_hybrid_pipeline, validate_focus_inputs)
    from hybrid_all_focus import all_focus_options
    from hybrid_masks import fixed_substrate, validate_mask_options
    from hybrid_physical_focus import focus_options
    from holography_core.substrate_reference import first_sequence_frame

    paths = [Path(name).resolve() for name in job["images"]]
    task = job.get("task", "both")
    pipeline = upgrade_hybrid_pipeline(job.get("pipeline", PHYS_DEFORM_PIPELINE))
    job = dict(job, pipeline=pipeline)
    single_radial = task != "events" and pipeline in RADIAL_PIPELINES
    if not paths or task not in ("focus", "both", "events") or job["optics"] not in OPTICAL_GROUPS:
        raise ValueError("请选择有效的 Hybrid 任务、光学组和原始图像。")
    burst_mode = event_mode(job)
    if len(paths) != len(set(paths)):
        raise ValueError("待处理范围包含重复帧。")
    if job["substrate_mode"] not in ("auto", "frame", "band", "off"):
        raise ValueError("无效的基底掩膜方式。")
    validate_mask_options(job)
    plane_direction = (job.get("scientific_planes") or {}).get("direction", 1)
    direction = all_focus_options(job.get("all_focus", {"direction": plane_direction}))["direction"]
    optical_settings = resolve_hybrid_optics(job["optics"], job.get("optical_magnification"),
                                            job.get("lens_calibration"), direction=direction)
    windows = list(event_windows(paths)) if task != "focus" else []
    if task == "events" and not windows:
        raise ValueError("微爆识别须输入同一录像中至少 6 张编号连续的原始图像。")
    check_stop()
    if job["substrate_mode"] != "off" and not job.get("substrate_mask_file") and not job.get("substrate_reference_file"):
        job = dict(job, mask_reference=str(first_sequence_frame(job.get("mask_reference") or paths[0])))
    if task != "events":
        from hybrid_planes import plane_options
        validate_focus_inputs(paths)
        plane_options(job.get("scientific_planes"))
        focus_mode = focus_options(job.get("physical_focus"))["mode"]
        plate_focus = focus_mode == "board"
        mode = "combustion_flow" if len(paths) >= 3 and not plate_focus else "raw"
        job = dict(job, images=list(map(str, paths)), backgrounds=[], background_mode=mode)

    start = time.perf_counter()
    progress(0, "正在确定序列首帧基底参考面")
    substrate = fixed_substrate(job, optical_settings.pitch_um, direction=direction)
    check_stop()
    timings = {}
    events = None
    stage = 35 if windows and task == "both" else 100 if windows else 0
    if windows:
        import cv2
        import torch
        from hybrid_events import run_events

        gpu = int(job["gpu_device"])
        if not torch.cuda.is_available() or not 0 <= gpu < torch.cuda.device_count():
            raise RuntimeError(f"Hybrid 微爆识别需要可用的 PyTorch CUDA 设备，当前选择 CUDA {gpu}。")
        cv2.setNumThreads(2)
        torch.set_num_threads(4)
        events = run_events(job, output, paths, windows, torch.device(f"cuda:{gpu}"),
                            lambda pct, message: progress(stage * pct / 100, message), check_stop,
                            pitch_um=optical_settings.pitch_um, substrate=substrate)
        timings["microburst_seconds"] = time.perf_counter() - start
    result = dict(frames=len(paths), particle_count=0, sized_particle_count=0)
    if task != "events":
        focus_start = time.perf_counter()
        result = run_batch(job, output, lambda pct, message: progress(stage + (100 - stage) * pct / 100, message),
                           check_stop, hybrid_events=events, optical_settings=optical_settings, substrate=substrate)
        timings["focus_seconds"] = time.perf_counter() - focus_start
    summary = dict(
        method="depth_reconstruction_hybrid",
        release=(PHYS_DEFORM_RELEASE if task != "events" and pipeline == PHYS_DEFORM_PIPELINE and not plate_focus else
                 RADIAL_SPECS[pipeline]["release"] if single_radial else
                 OVERLAP3D_RELEASE if task != "events" and pipeline in OVERLAP3D_PIPELINES and not plate_focus else
                 TRAIN010_RELEASE if task != "events" and pipeline in (*PLANB_PIPELINES, ORTHO_PGA_PIPELINE, CLEAN_POD4_PIPELINE) and not plate_focus else
                 V4_B5_RELEASE if task != "events" and pipeline in (V4_PGA_PIPELINE, V4_RAW_PIPELINE) and not plate_focus else
                 V5_RELEASE if task != "events" and pipeline == V5_PHYS_PIPELINE and not plate_focus else
                 B5_RELEASE if task != "events" and pipeline == B5_PIPELINE and not plate_focus else RELEASE),
        optics=job["optics"], task=task, pipeline=pipeline if task != "events" else None,
        optical_magnification=optical_settings.magnification,
        magnification_source=optical_settings.magnification_source,
        effective_pixel_size_um=optical_settings.pitch_um,
        lens_calibration=str(optical_settings.profile_path) if optical_settings.profile_path else None,
        frames=result["frames"], particle_count=result["particle_count"],
        sized_particle_count=result["sized_particle_count"], events=sum(map(len, events.values())) if events else 0,
        event_state=("completed" if events is not None else
                     "skipped_no_six_consecutive_frames" if task == "both" else "not_requested"),
        evaluated_pairs=sum(right - left for _, left, right in windows),
        background_mode=job.get("background_mode") if task != "events" else None,
        candidates_before_mask=sum(row["candidates_before_mask"] for row in result.get("per_frame", [])),
        candidates_masked=sum(row["candidates_masked"] for row in result.get("per_frame", [])),
        frames_all_candidates_masked=sum(row["candidates_before_mask"] == row["candidates_masked"] > 0
                                         for row in result.get("per_frame", [])),
        substrate_mask_touches_top=result.get("substrate_mask_touches_top", False),
        substrate_reference=substrate[1],
        duplicate_boxes_merged=sum(row["duplicate_boxes_merged"] for row in result.get("per_frame", [])),
        all_focus_frames=sum("all_focus" in row for row in result.get("per_frame", [])),
        timing_seconds=dict(timings, total=time.perf_counter() - start),
        timing_scope="wall clock: model load, input I/O, feature extraction, inference, frame exports; excludes final summary write",
    )
    if task != "focus" and burst_mode == NEAR_EVENTS:
        summary["event_mode"] = burst_mode
    if (task != "events" and focus_mode == "learned" and pipeline == "current"
            and job.get("budgeted_small_depth", False)):
        rows = result["per_frame"]
        fields = ("small_depth_eligible_count", "small_depth_changed_count", "small_depth_query_count", "small_depth_budget_units")
        states = sorted({row["small_depth_state"] for row in rows})
        summary["budgeted_small_depth"] = {key: sum(row[key] for row in rows) for key in fields}
        summary["budgeted_small_depth"]["frame_states"] = {
            state: sum(row["small_depth_state"] == state for row in rows) for state in states}
    write_json(output / "hybrid_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job", type=Path)
    args = parser.parse_args()
    output = args.job.resolve().parent
    status = output / "run_status.json"

    def progress(pct, message):
        write_json(status, dict(state="running", percent=pct, message=message))

    def check_stop():
        if (output / "stop.requested").exists():
            raise StopRequested

    try:
        job = json.loads(args.job.read_text(encoding="utf-8"))
        hybrid = job.get("method") == "depth_reconstruction_hybrid"
        result = (run_hybrid if hybrid else run_batch)(job, output, progress, check_stop)
        completed = dict(state="completed", percent=100, frames=result["frames"],
                         particles=result["particle_count"], sized=result["sized_particle_count"])
        if hybrid:
            completed.update(result)
        write_json(status, completed)
        return 0
    except StopRequested:
        write_json(status, dict(state="cancelled", message="已终止处理，完成帧已保留。"))
        return 0
    except Exception as exc:
        traceback.print_exc()
        write_json(status, dict(state="failed", message=str(exc)))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
