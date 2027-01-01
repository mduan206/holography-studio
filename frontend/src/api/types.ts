export type JobStatus = 'queued' | 'running' | 'paused' | 'completed' | 'cancelled' | 'failed';

export interface PhysicalFocusConfig {
  mode: 'learned' | 'particles';
  start_mm: number;
  stop_mm: number;
  coarse_step_mm: number;
  fine_step_mm: number;
  detector_confidence: number;
}

export interface JobCreateRequest {
  name?: string;
  pipeline: string;
  optics: string;
  optical_magnification?: number | null;
  lens_calibration?: string | null;
  images: string[];
  temporal_context?: string[];
  substrate_mode: string;
  mask_reference?: string | null;
  max_particles_per_frame?: number;
  b5_score_threshold?: number | null;
  physical_focus: PhysicalFocusConfig;
  save_diagnostics: boolean;
  high_fidelity_sizing?: boolean;
  complex_physical_focus?: boolean;
  morph_contour_sizing?: boolean;
  large_particle_soot_review?: boolean;
  v5_band_mode?: 'auto' | 'native' | 'full100' | 'band_5cm' | 'stitch_2band';
  v5_z_min_mm?: number;
  v5_z_max_mm?: number;
  storage_profile?: 'full' | 'balanced' | 'compact';
  tags?: string[];
}

export interface JobSummary {
  job_id: string;
  name: string;
  status: JobStatus;
  pipeline: string;
  optics: string;
  focus_mode: string;
  total_frames: number;
  completed_frames: number;
  progress_percent: number;
  current_message: string;
  particle_count: number;
  sized_particle_count: number;
  d10_um: number | null;
  d50_um: number | null;
  d90_um: number | null;
  smd_d32_um: number | null;
  mean_diameter_um: number | null;
  optical_magnification: number | null;
  effective_pixel_size_um: number | null;
  elapsed_seconds: number | null;
  fps: number | null;
  eta_seconds: number | null;
  output_dir: string;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  error_message: string | null;
  tags: string[];
}

export interface JobDetail extends JobSummary {
  config: Record<string, unknown>;
  summary: Record<string, unknown>;
  artifacts: Record<string, string | null>;
}

export interface FrameSummary {
  job_id: string;
  frame_index: number;
  source_image: string;
  frame_name: string;
  frame_dir: string;
  particle_count: number;
  sized_particle_count: number;
  d10_um: number | null;
  d50_um: number | null;
  d90_um: number | null;
  mean_diameter_um: number | null;
  min_z_mm: number | null;
  max_z_mm: number | null;
  coarse_ms: number | null;
  temporal_state: string | null;
  has_all_focus: boolean;
  has_all_focus_clean: boolean;
  has_diagnostics: boolean;
  available_diagnostics: string[];
}

export interface ParticleRecord {
  job_id: string;
  frame_index: number;
  particle_id: number;
  source_image: string;
  confidence: number;
  box_left_px: number;
  box_top_px: number;
  box_right_px: number;
  box_bottom_px: number;
  detection_x_px: number;
  detection_row_px_from_top: number;
  coarse_z_mm: number | null;
  focus_peak_z_mm: number | null;
  reconstruction_z_mm: number | null;
  refinement_applied: boolean;
  measurement_valid: boolean;
  size_reason: string;
  centroid_x_px: number | null;
  centroid_y_px: number | null;
  centroid_row_px_from_top: number | null;
  centroid_x_um: number | null;
  centroid_y_um: number | null;
  image_area_px: number | null;
  image_area_um2: number | null;
  apparent_equivalent_diameter_um: number | null;
  longest_diameter_um: number | null;
  shortest_diameter_um: number | null;
  circularity: number | null;
  contour_left_px: number | null;
  contour_top_px: number | null;
  contour_right_px: number | null;
  contour_bottom_px: number | null;
  merged_box_count: number | null;
  candidate_source: string | null;
  candidate_z_mm: number | null;
  calibrated_z_mm: number | null;
  calibrated_equivalent_diameter_um: number | null;
  focus_status: string | null;
  focus_score: number | null;
  focus_prominence: number | null;
  track_id?: number | null;
  review_status?: 'unreviewed' | 'confirmed' | 'flagged' | 'deleted';
  large_review_triggered?: boolean;
  large_review_status?: string | null;
  soot_score?: number | null;
  local_contrast_norm?: number | null;
  outer_dark_frac_global?: number | null;
  scale_inflation_ratio?: number | null;
  axial_tenengrad_prominence?: number | null;
  has_undo?: boolean;
  undo_depth?: number;
  original_z_mm?: number | null;
  original_diameter_um?: number | null;
  original_valid?: boolean | null;
}

export interface ParticlePageResponse {
  total: number;
  offset: number;
  limit: number;
  items: ParticleRecord[];
}

export interface PointCloudResponse {
  job_id: string;
  total: number;
  returned: number;
  x_um: number[];
  y_um: number[];
  z_mm: number[];
  diameter_um: (number | null)[];
  confidence: number[];
  frame_index: number[];
  particle_id: number[];
  measurement_valid: boolean[];
  track_id?: (number | null)[];
  review_status?: string[];
}

export interface FocusCurveResponse {
  job_id: string;
  frame_index: number;
  particle_id: number;
  z_focus_mm: number;
  coarse_z_mm: number | null;
  z_mm: number[];
  focus_score: number[];
  tenengrad_score: number[];
  min_intensity: number[];
  im_energy?: number[];
  contrast?: number[];
  peak_z_mm: number;
  dubois_peak_z_mm?: number | null;
  tog_peak_z_mm?: number | null;
  focus_status?: string | null;
  focus_status_label?: string | null;
  phys_consistent?: boolean | null;
  has_bg_eff_s2?: boolean | null;
  method?: 'complex_algo004' | 'legacy';
  primary_label?: string;
  secondary_label?: string;
  compute_ms: number;
  roi_raw_base64_png: string;
  roi_focused_base64_png: string;
  roi_bbox_px: number[];
  particle: ParticleRecord;
}

export interface BatchCompareItem {
  job_id: string;
  name: string;
  pipeline: string;
  optics: string;
  focus_mode: string;
  total_particles: number;
  sized_particles: number;
  d10_um: number | null;
  d50_um: number | null;
  d90_um: number | null;
  mean_um: number | null;
  std_um: number | null;
  smd_d32_um: number | null;
  min_z_mm: number | null;
  max_z_mm: number | null;
  mean_z_mm: number | null;
  counts: number[];
  n_pdf: number[];
  v_pdf: number[];
}

export interface BatchCompareResponse {
  bin_edges_um: number[];
  bin_centers_um: number[];
  batches: BatchCompareItem[];
}

export interface TelemetrySnapshot {
  timestamp: number;
  active_job_id: string | null;
  queued_job_ids: string[];
  gpu_available: boolean;
  gpu_name: string | null;
  vram_allocated_mb: number;
  vram_reserved_mb: number;
  vram_total_mb: number;
  gpu_utilization_pct: number | null;
  cpu_percent: number;
  ram_used_gb: number;
  ram_total_gb: number;
  warm_models: string[];
  zslice_cache_size: number;
}

export interface SystemCapabilities {
  version: string;
  pipelines: string[];
  optics: string[];
  focus_modes: string[];
  substrate_modes: string[];
  calibrations: Record<string, string[]>;
  telemetry: TelemetrySnapshot;
}

export interface SequenceScanResponse {
  directory: string;
  total_matched: number;
  returned: number;
  images: string[];
  first_image_shape: [number, number] | null;
  detected_calibrations: string[];
}

export interface FilePickResponse {
  cancelled: boolean;
  mode: 'folder' | 'files' | 'file';
  directory: string | null;
  files: string[];
  first_image_shape: [number, number] | null;
  inferred_optics: string | null;
  inferred_pattern: string;
}

export interface DirectoryBrowseEntry {
  name: string;
  path: string;
  image_count: number;
  subdir_count: number;
}

export interface DirectoryBrowseResponse {
  current_dir: string;
  parent_dir: string | null;
  root_dir: string;
  subdirs: DirectoryBrowseEntry[];
  image_count: number;
}

export interface SaveDialogResponse {
  cancelled: boolean;
  saved_path: string | null;
  files_saved: number;
}

export interface TrackPointItem {
  frame_index: number;
  particle_id: number;
  x_um: number;
  y_um: number;
  z_mm: number;
  diameter_um: number | null;
  confidence: number;
  t_ms: number;
  vx_mm_s: number | null;
  vy_mm_s: number | null;
  vz_mm_s: number | null;
  speed_mm_s: number | null;
}

export interface TrackSummaryItem {
  track_id: number;
  frame_start: number;
  frame_end: number;
  frame_count: number;
  mean_speed_mm_s: number;
  max_speed_mm_s: number;
  mean_vx_mm_s: number;
  mean_vy_mm_s: number;
  mean_vz_mm_s: number;
  start_diam_um: number | null;
  end_diam_um: number | null;
  mean_diam_um: number | null;
  delta_diam_um: number | null;
  diam_rate_um_per_ms: number | null;
  total_disp_mm: number;
  points: TrackPointItem[];
}

export interface TrackListResponse {
  job_id: string;
  fps_hz: number | null;
  track_count: number;
  tracked_particles: number;
  tracks: TrackSummaryItem[];
}

export interface ParticleRecheckResponse {
  job_id: string;
  frame_index: number;
  particle_id: number;
  scanned_planes: number;
  step_mm: number;
  original_z_mm: number;
  refined_z_mm: number;
  dubois_peak_z_mm?: number | null;
  tog_peak_z_mm?: number | null;
  focus_status?: string | null;
  focus_status_label?: string | null;
  phys_consistent?: boolean | null;
  has_bg_eff_s2?: boolean | null;
  method?: 'complex_algo004' | 'legacy';
  peak_score: number;
  peak_prominence: number;
  bg_median_dn: number;
  dark_pixel_fraction: number;
  soot_risk_score: number;
  verdict: 'likely_valid' | 'uncertain' | 'likely_soot_false_positive';
  verdict_label: string;
  reasons: string[];
  refined_measurement_valid: boolean;
  refined_diameter_um: number | null;
  refined_longest_diameter_um?: number | null;
  refined_shortest_diameter_um?: number | null;
  refined_circularity: number | null;
  compute_ms: number;
}

export interface ManualRoiRecomputeResponse {
  particle: ParticleRecord;
  job_aggregate: Record<string, unknown>;
  scanned_planes: number;
  compute_ms: number;
}

export interface RawPlaneResult {
  bytes: Uint8Array;
  width: number;
  height: number;
  reconMs: number;
  totalMs: number;
  zMm: number;
}

export interface RawDiagResult {
  bytes: Uint8Array;
  width: number;
  height: number;
  mean: number;
  p50: number;
  p90: number;
  activeFrac: number;
}

export interface JobCompactResponse {
  job_id: string;
  before_mb: number;
  after_mb: number;
  freed_mb: number;
  profile: string;
}

export interface BatchSuiteSegment {
  segment_id: string;
  condition: string;
  segment_name: string;
  display_name: string;
  relative_dir: string;
  directory: string;
  optics: string;
  optics_inferred: boolean;
  lens_calibration: string | null;
  frame_count: number;
  original_frame_count: number;
  frame_start_num: number | null;
  frame_end_num: number | null;
  first_file: string;
  last_file: string;
  image_shape: [number, number] | null;
  image_mode: string | null;
  images: string[];
}

export interface StorageProfileMeta {
  label: string;
  mb_per_frame: number;
  description: string;
}

export interface BatchSuiteDiscoverResponse {
  root_dir: string;
  condition_count: number;
  segment_count: number;
  total_frames: number;
  optics_breakdown: Record<string, number>;
  disk_free_gb: number;
  estimated_mb_per_model: Record<'full' | 'balanced' | 'compact', number>;
  storage_profiles: Record<'full' | 'balanced' | 'compact', StorageProfileMeta>;
  segments: BatchSuiteSegment[];
}

export interface BatchSuiteSubmitRequest {
  name?: string;
  root_dir: string;
  segments: Array<{
    segment_id: string;
    condition: string;
    segment_name: string;
    display_name?: string;
    directory: string;
    optics: string;
    lens_calibration?: string | null;
    images: string[];
  }>;
  pipelines: string[];
  focus_mode: 'learned' | 'particles';
  substrate_mode: string;
  max_particles_per_frame: number;
  b5_score_threshold: number | null;
  save_diagnostics: boolean;
  high_fidelity_sizing: boolean;
  complex_physical_focus: boolean;
  morph_contour_sizing: boolean;
  large_particle_soot_review: boolean;
  v5_band_mode: 'auto' | 'native' | 'full100' | 'band_5cm' | 'stitch_2band';
  v5_z_min_mm: number;
  v5_z_max_mm: number;
  storage_profile: 'full' | 'balanced' | 'compact';
  schedule_order: 'by_model' | 'by_segment';
  skip_existing: boolean;
  gpu_device?: number;
  tags?: string[];
}

export interface BatchSuiteJobItem extends JobSummary {
  disk_mb?: number;
}

export interface BatchSuiteDetail {
  suite_id: string;
  name: string;
  root_dir: string;
  created_at: string;
  storage_profile: 'full' | 'balanced' | 'compact';
  config: Record<string, unknown>;
  job_ids: string[];
  segments: Array<{
    segment_id: string;
    condition: string;
    segment_name: string;
    display_name: string;
    optics: string;
    frame_count: number;
  }>;
  total_jobs: number;
  status_counts: Record<JobStatus, number>;
  total_frames: number;
  completed_frames: number;
  progress_percent: number;
  disk_used_mb: number;
  disk_free_gb: number;
  reused_jobs?: number;
  jobs: BatchSuiteJobItem[];
}
