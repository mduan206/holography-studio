"""Pydantic v2 API contracts for HoloResNet Studio backend."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from backend.config import (
    LEGACY_PIPELINE_ALIASES,
    SUPPORTED_FOCUS_MODES,
    SUPPORTED_OPTICS,
    SUPPORTED_PIPELINES,
    SUPPORTED_SUBSTRATE_MODES,
)

JobStatus = Literal["queued", "running", "paused", "completed", "cancelled", "failed"]


class PhysicalFocusConfig(BaseModel):
    mode: Literal["learned", "particles"] = "learned"
    start_mm: float = 0.0
    stop_mm: float = 80.0
    coarse_step_mm: float = 1.0
    fine_step_mm: float = 0.1
    detector_confidence: float = 0.05


class ParticleMergeConfig(BaseModel):
    box_iou: float = Field(default=0.50, ge=0.0, le=1.0)
    area_similarity: float = Field(default=0.80, ge=0.0, le=1.0)


class AllFocusConfig(BaseModel):
    direction: Literal[1, -1] = 1
    copy_folder: str | None = None


class JobCreateRequest(BaseModel):
    name: str | None = Field(default=None, description="任务显示名称")
    pipeline: str = Field(default="planb_selective_sup", description="模型管道")
    optics: str = Field(default="CF4", description="光学组 (CF2/CF3/CF4/CF5)")
    optical_magnification: float | None = Field(default=None, description="手动覆盖放大倍率；为空则用标定中位数")
    lens_calibration: str | None = Field(default=None, description="lens_calibration.json 绝对路径")
    images: list[str] = Field(min_length=1, description="待处理全息图有序绝对路径列表")
    temporal_context: list[str] = Field(default_factory=list, description="可选扩展时序参考帧路径列表")
    substrate_mode: str = Field(default="auto", description="基底掩膜模式: auto/frame/band/off")
    mask_reference: str | None = Field(default=None, description="基底参考帧路径")
    substrate_threshold: int | None = Field(default=None, ge=0, le=255)
    substrate_mask_file: str | None = None
    substrate_reference_file: str | None = None
    max_particles_per_frame: int = Field(default=350, ge=1, le=600, description="单帧候选上限（默认 350；配合 b5_score_threshold 可解锁 600）")
    b5_score_threshold: float | None = Field(
        default=None, ge=0.0, le=1.0,
        description="密集场置信度门限（留空用 K=350 预算；设置如 0.20 可突破 350 截断并解锁 K=600 候选池）",
    )
    physical_focus: PhysicalFocusConfig = Field(default_factory=PhysicalFocusConfig)
    particle_merge: ParticleMergeConfig = Field(default_factory=ParticleMergeConfig)
    all_focus: AllFocusConfig = Field(default_factory=AllFocusConfig)
    gpu_device: int = Field(default=0, ge=0)
    save_diagnostics: bool = Field(default=True, description="是否落盘 alpha_pod/alpha_static/focus_attn 诊断热力图")
    high_fidelity_sizing: bool = Field(default=True, description="是否启用最高保真全幅角谱无截断定径（修复大景深黄框失效）")
    complex_physical_focus: bool = Field(
        default=True,
        description="是否启用 ALGO-004 v2 (ALGO-006) 无截断全幅复数波前物理共识精对焦 (ToG/GoG ↔ Dubois-Tenengrad，适用于 particles 模式)",
    )
    morph_contour_sizing: bool = Field(
        default=True,
        description="是否启用 ALGO-005 全形态亚像素复场 FWHM 分割定径 (S3 v2，配合 ALGO-004 显著提升液丝/团聚体定径率)",
    )
    large_particle_soot_review: bool | dict[str, Any] = Field(
        default=True, description="是否启用 ALGO-003 大颗粒防烟炱物理复查器 (LP-SRV v2)"
    )
    v5_band_mode: Literal["auto", "native", "full100", "band_5cm", "stitch_2band"] = Field(
        default="auto",
        description="深度工作带模式：auto（自动安全全量带 0–100 mm，避免 TRAIN-009/010 OOD 叠框且不裁切 80–100 mm 羽流）/ native（按倍率原生训练带）/ full100 (0–100 mm) / band_5cm（仅 v5Phys 原生支持）/ stitch_2band（仅 v5Phys 原生支持）",
    )
    v5_z_min_mm: float = Field(default=0.0, ge=0.0, le=95.0, description="v5 band_5cm 模式工作带下界 (mm)")
    v5_z_max_mm: float = Field(default=100.0, ge=5.0, le=100.0, description="v5 band_5cm 模式工作带上界 (mm)")
    storage_profile: Literal["full", "balanced", "compact"] = Field(
        default="full",
        description="存储策略：full (~6.6 MB/帧) / balanced (~1.1 MB/帧，推荐大批量) / compact (~0.22 MB/帧，极致省空间)",
    )
    notes: str | None = None
    tags: list[str] = Field(default_factory=list)

    @field_validator("pipeline")
    @classmethod
    def _check_pipeline(cls, v: str) -> str:
        resolved = LEGACY_PIPELINE_ALIASES.get(v, v)
        if resolved not in SUPPORTED_PIPELINES:
            raise ValueError(
                f"Unsupported pipeline '{v}'. Must be one of {SUPPORTED_PIPELINES} "
                f"(or legacy aliases {tuple(LEGACY_PIPELINE_ALIASES.keys())})"
            )
        return resolved

    @field_validator("optics")
    @classmethod
    def _check_optics(cls, v: str) -> str:
        if v not in SUPPORTED_OPTICS:
            raise ValueError(f"Unsupported optics '{v}'. Must be one of {SUPPORTED_OPTICS}")
        return v

    @field_validator("substrate_mode")
    @classmethod
    def _check_substrate(cls, v: str) -> str:
        if v not in SUPPORTED_SUBSTRATE_MODES:
            raise ValueError(f"Unsupported substrate_mode '{v}'. Must be one of {SUPPORTED_SUBSTRATE_MODES}")
        return v


class JobSummary(BaseModel):
    job_id: str
    name: str
    status: JobStatus
    pipeline: str
    optics: str
    focus_mode: str
    total_frames: int
    completed_frames: int
    progress_percent: float
    current_message: str = ""
    particle_count: int = 0
    sized_particle_count: int = 0
    d10_um: float | None = None
    d50_um: float | None = None
    d90_um: float | None = None
    smd_d32_um: float | None = None
    mean_diameter_um: float | None = None
    optical_magnification: float | None = None
    effective_pixel_size_um: float | None = None
    elapsed_seconds: float | None = None
    fps: float | None = None
    eta_seconds: float | None = None
    output_dir: str
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    error_message: str | None = None
    tags: list[str] = Field(default_factory=list)


class JobDetail(JobSummary):
    config: dict[str, Any] = Field(default_factory=dict)
    summary: dict[str, Any] = Field(default_factory=dict)
    artifacts: dict[str, Any] = Field(default_factory=dict)


class FrameSummary(BaseModel):
    job_id: str
    frame_index: int
    source_image: str
    frame_name: str
    frame_dir: str
    particle_count: int
    sized_particle_count: int
    d10_um: float | None = None
    d50_um: float | None = None
    d90_um: float | None = None
    mean_diameter_um: float | None = None
    min_z_mm: float | None = None
    max_z_mm: float | None = None
    coarse_ms: float | None = None
    temporal_state: str | None = None
    has_all_focus: bool = False
    has_all_focus_clean: bool = False
    has_diagnostics: bool = False
    available_diagnostics: list[str] = Field(default_factory=list)


class ParticleRecord(BaseModel):
    job_id: str
    frame_index: int
    particle_id: int
    source_image: str
    confidence: float
    box_left_px: float
    box_top_px: float
    box_right_px: float
    box_bottom_px: float
    detection_x_px: float
    detection_row_px_from_top: float
    coarse_z_mm: float | None = None
    focus_peak_z_mm: float | None = None
    reconstruction_z_mm: float | None = None
    refinement_applied: bool = False
    measurement_valid: bool = False
    size_reason: str = ""
    centroid_x_px: float | None = None
    centroid_y_px: float | None = None
    centroid_row_px_from_top: float | None = None
    centroid_x_um: float | None = None
    centroid_y_um: float | None = None
    image_area_px: float | None = None
    image_area_um2: float | None = None
    apparent_equivalent_diameter_um: float | None = None
    longest_diameter_um: float | None = None
    shortest_diameter_um: float | None = None
    circularity: float | None = None
    contour_left_px: float | None = None
    contour_top_px: float | None = None
    contour_right_px: float | None = None
    contour_bottom_px: float | None = None
    merged_box_count: int | None = None
    candidate_source: str | None = None
    candidate_z_mm: float | None = None
    calibrated_z_mm: float | None = None
    calibrated_x_um: float | None = None
    calibrated_y_um: float | None = None
    calibrated_equivalent_diameter_um: float | None = None
    focus_status: str | None = None
    focus_score: float | None = None
    focus_prominence: float | None = None
    track_id: int | None = None
    review_status: str = "unreviewed"
    large_review_triggered: bool = False
    large_review_status: str | None = None
    soot_score: float | None = None
    local_contrast_norm: float | None = None
    outer_dark_frac_global: float | None = None
    scale_inflation_ratio: float | None = None
    axial_tenengrad_prominence: float | None = None
    has_undo: bool = False
    undo_depth: int = 0
    original_z_mm: float | None = None
    original_diameter_um: float | None = None
    original_valid: bool | None = None


class ParticlePageResponse(BaseModel):
    total: int
    offset: int
    limit: int
    items: list[dict[str, Any]]


class PointCloudResponse(BaseModel):
    job_id: str
    total: int
    returned: int
    x_um: list[float]
    y_um: list[float]
    z_mm: list[float]
    diameter_um: list[float | None]
    confidence: list[float]
    frame_index: list[int]
    particle_id: list[int]
    measurement_valid: list[bool]
    track_id: list[int | None] = Field(default_factory=list)
    review_status: list[str] = Field(default_factory=list)


class SequenceScanRequest(BaseModel):
    directory: str
    pattern: str = "*"
    regex: str | None = None
    sort_by: Literal["natural", "name", "mtime"] = "natural"
    start_index: int = Field(default=0, ge=0)
    limit: int | None = Field(default=None, ge=1, le=5000)


class SequenceScanResponse(BaseModel):
    directory: str
    total_matched: int
    returned: int
    images: list[str]
    first_image_shape: list[int] | None = None
    detected_calibrations: list[str] = Field(default_factory=list)


class FilePickRequest(BaseModel):
    mode: Literal["folder", "files", "file"] = "folder"
    initial_dir: str | None = None
    title: str | None = None


class FilePickResponse(BaseModel):
    cancelled: bool = False
    mode: Literal["folder", "files", "file"]
    directory: str | None = None
    files: list[str] = Field(default_factory=list)
    first_image_shape: list[int] | None = None
    inferred_optics: str | None = None
    inferred_pattern: str = "*"


class DirectoryBrowseEntry(BaseModel):
    name: str
    path: str
    image_count: int = 0
    subdir_count: int = 0


class DirectoryBrowseResponse(BaseModel):
    current_dir: str
    parent_dir: str | None = None
    root_dir: str
    subdirs: list[DirectoryBrowseEntry] = Field(default_factory=list)
    image_count: int = 0


class JobSaveDialogRequest(BaseModel):
    artifact: Literal["all_bundle", "csv", "parquet", "batch_summary", "hybrid_summary", "run_manifest"] = "all_bundle"
    initial_dir: str | None = None


class SaveContentDialogRequest(BaseModel):
    default_filename: str
    file_ext: Literal["png", "svg", "csv", "json"] = "png"
    content_base64: str
    initial_dir: str | None = None
    title: str | None = None
    png_dpi: int | None = Field(default=None, ge=1, le=1200)


class SaveDialogResponse(BaseModel):
    cancelled: bool = False
    saved_path: str | None = None
    files_saved: int = 0


class TrackComputeRequest(BaseModel):
    fps_hz: float = Field(default=2000.0, gt=0.0, le=1000000.0)
    max_disp_xy_um: float = Field(default=450.0, gt=1.0, le=20000.0)
    max_disp_z_mm: float = Field(default=4.5, gt=0.05, le=80.0)
    max_diam_ratio: float = Field(default=2.4, gt=1.0, le=20.0)
    max_frame_gap: int = Field(default=1, ge=0, le=5)
    min_track_len: int = Field(default=2, ge=2, le=200)
    valid_only: bool = True
    min_confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class TrackPointItem(BaseModel):
    frame_index: int
    particle_id: int
    x_um: float
    y_um: float
    z_mm: float
    diameter_um: float | None = None
    confidence: float
    t_ms: float
    vx_mm_s: float | None = None
    vy_mm_s: float | None = None
    vz_mm_s: float | None = None
    speed_mm_s: float | None = None


class TrackSummaryItem(BaseModel):
    track_id: int
    frame_start: int
    frame_end: int
    frame_count: int
    mean_speed_mm_s: float
    max_speed_mm_s: float
    mean_vx_mm_s: float
    mean_vy_mm_s: float
    mean_vz_mm_s: float
    start_diam_um: float | None = None
    end_diam_um: float | None = None
    mean_diam_um: float | None = None
    delta_diam_um: float | None = None
    diam_rate_um_per_ms: float | None = None
    total_disp_mm: float
    points: list[TrackPointItem] = Field(default_factory=list)


class TrackListResponse(BaseModel):
    job_id: str
    fps_hz: float | None = None
    track_count: int
    tracked_particles: int
    tracks: list[TrackSummaryItem] = Field(default_factory=list)


class ParticleReviewRequest(BaseModel):
    review_status: Literal["unreviewed", "confirmed", "flagged", "deleted"]
    apply_refined_z_mm: float | None = Field(default=None, ge=0.0, le=200.0, allow_inf_nan=False)
    apply_refined_diameter_um: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    apply_refined_longest_diameter_um: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    apply_refined_shortest_diameter_um: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    apply_refined_circularity: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    apply_focus_status: str | None = None


class ParticleUndoRequest(BaseModel):
    to_original: bool = Field(default=False, description="True 直接恢复为最初模型输出，False 仅撤销上一步修改")


class JobCompactRequest(BaseModel):
    storage_profile: Literal["balanced", "compact"] = "balanced"


class BatchSuiteDiscoverRequest(BaseModel):
    root_dir: str
    max_frame_gap: int = Field(default=2, ge=1, le=500, description="帧序号间隔大于此值时自动拆分为独立燃烧片段")
    min_segment_frames: int = Field(default=3, ge=1, le=200, description="过滤小于此帧数的零散片段")
    max_frames_per_segment: int | None = Field(default=None, ge=1, le=2000, description="每段最多截取帧数（留空为全部）")
    sample_mode: Literal["center", "head", "stride"] = "center"
    filename_regex: str | None = None


class BatchSuiteSegmentInput(BaseModel):
    segment_id: str
    condition: str
    segment_name: str
    display_name: str | None = None
    directory: str
    optics: str = "CF4"
    lens_calibration: str | None = None
    images: list[str] = Field(min_length=1)

    @field_validator("optics")
    @classmethod
    def _check_optics(cls, value: str) -> str:
        return JobCreateRequest._check_optics(value)


class BatchSuiteSubmitRequest(BaseModel):
    name: str | None = Field(default=None, description="批量套件名称")
    root_dir: str
    segments: list[BatchSuiteSegmentInput] = Field(min_length=1)
    pipelines: list[str] = Field(min_length=1, description="要批量运行的模型管道列表")
    focus_mode: Literal["learned", "particles"] = "learned"
    substrate_mode: str = "auto"
    max_particles_per_frame: int = Field(default=350, ge=1, le=600)
    b5_score_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    save_diagnostics: bool = True
    high_fidelity_sizing: bool = True
    complex_physical_focus: bool = True
    morph_contour_sizing: bool = True
    large_particle_soot_review: bool = True
    v5_band_mode: Literal["auto", "native", "full100", "band_5cm", "stitch_2band"] = "auto"
    v5_z_min_mm: float = Field(default=0.0, ge=0.0, le=95.0)
    v5_z_max_mm: float = Field(default=100.0, ge=5.0, le=100.0)
    storage_profile: Literal["full", "balanced", "compact"] = "balanced"
    schedule_order: Literal["by_model", "by_segment"] = "by_segment"
    skip_existing: bool = Field(default=True, description="若已有同名且同模型的已完成任务则跳过复用")
    gpu_device: int = Field(default=0, ge=0)
    tags: list[str] = Field(default_factory=list)

    @field_validator("pipelines")
    @classmethod
    def _check_pipelines(cls, values: list[str]) -> list[str]:
        return list(dict.fromkeys(JobCreateRequest._check_pipeline(v) for v in values))

    @field_validator("segments")
    @classmethod
    def _check_segments(cls, values: list[BatchSuiteSegmentInput]) -> list[BatchSuiteSegmentInput]:
        if len({segment.segment_id for segment in values}) != len(values):
            raise ValueError("片段 ID 不能重复")
        return values


class ParticleRecheckRequest(BaseModel):
    span_mm: float = Field(default=4.0, ge=0.5, le=20.0)
    step_mm: float = Field(default=0.05, ge=0.02, le=0.5)
    auto_flag: bool = True
    method: Literal["complex_algo004", "legacy"] = "complex_algo004"


class ManualRoiRecomputeRequest(BaseModel):
    x0_px: float
    y0_px: float
    x1_px: float
    y1_px: float
    z_hint_mm: float = Field(ge=0.0, le=120.0)
    span_mm: float = Field(default=8.0, ge=1.0, le=40.0)
    step_mm: float = Field(default=0.1, ge=0.05, le=1.0)


class FocusCurveResponse(BaseModel):
    job_id: str
    frame_index: int
    particle_id: int
    z_focus_mm: float
    coarse_z_mm: float | None = None
    z_mm: list[float]
    focus_score: list[float]
    tenengrad_score: list[float]
    min_intensity: list[float]
    im_energy: list[float] = Field(default_factory=list)
    contrast: list[float] = Field(default_factory=list)
    peak_z_mm: float
    dubois_peak_z_mm: float | None = None
    tog_peak_z_mm: float | None = None
    focus_status: str | None = None
    focus_status_label: str | None = None
    phys_consistent: bool | None = None
    has_bg_eff_s2: bool | None = None
    method: str = "complex_algo004"
    primary_label: str = "Dubois-Tenengrad (复场主峰)"
    secondary_label: str = "ToG/GoG (复场稀疏度)"
    compute_ms: float
    roi_raw_base64_png: str
    roi_focused_base64_png: str
    roi_bbox_px: list[int]
    particle: dict[str, Any]


class BatchCompareRequest(BaseModel):
    job_ids: list[str] = Field(min_length=1, max_length=16)
    bin_count: int = Field(default=24, ge=5, le=200)
    d_min_um: float | None = Field(default=None, ge=0.0)
    d_max_um: float | None = Field(default=None, gt=0.0)
    z_min_mm: float | None = None
    z_max_mm: float | None = None
    min_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    valid_only: bool = True


class BatchCompareItem(BaseModel):
    job_id: str
    name: str
    pipeline: str
    optics: str
    focus_mode: str
    total_particles: int
    sized_particles: int
    d10_um: float | None = None
    d50_um: float | None = None
    d90_um: float | None = None
    mean_um: float | None = None
    std_um: float | None = None
    smd_d32_um: float | None = None
    min_z_mm: float | None = None
    max_z_mm: float | None = None
    mean_z_mm: float | None = None
    counts: list[int]
    n_pdf: list[float]
    v_pdf: list[float]


class BatchCompareResponse(BaseModel):
    bin_edges_um: list[float]
    bin_centers_um: list[float]
    batches: list[BatchCompareItem]


class TelemetrySnapshot(BaseModel):
    timestamp: float
    active_job_id: str | None = None
    queued_job_ids: list[str] = Field(default_factory=list)
    gpu_available: bool
    gpu_name: str | None = None
    vram_allocated_mb: float = 0.0
    vram_reserved_mb: float = 0.0
    vram_total_mb: float = 0.0
    gpu_utilization_pct: float | None = None
    cpu_percent: float = 0.0
    ram_used_gb: float = 0.0
    ram_total_gb: float = 0.0
    warm_models: list[str] = Field(default_factory=list)
    zslice_cache_size: int = 0
