"""数字全息重建核心包。

各子模块按职责组织；这里集中导出原 ``holography.py`` 的兼容 API。
"""

from .backend import (
    GPU_ARRAY_MEMORY_LIMIT_BYTES,
    GPU_BATCH_HEADROOM_BYTES,
    GPU_FFT_PLAN_CACHE_LIMIT_BYTES,
    GPU_MEMORY_LIMIT_BYTES,
    GPU_RUNTIME_RESERVE_BYTES,
    IMAGE_SUFFIXES,
    list_cuda_devices,
    _GPU_PROBE_CACHE,
    _array_module,
    _as_float,
    _as_host,
    cp,
    np,
    scipy_fft,
    scipy_ndimage,
)
from .config import ALGORITHM_VERSION, ReconstructionConfig
from .candidate_detection import (
    SMALL_PARTICLE_MAX_SIZE_PX,
    SMALL_PARTICLE_MIN_SIZE_PX,
    ParticleCandidate,
    detect_all_focus_candidates,
)
from .focus import (
    _batched_roi_focus_curves,
    _focus_metric_batch_device,
    _haar_focus_batch_device,
    _particle_clarity_batch_device,
    _roi_focus_metrics_batch,
    _scaled_focus_window,
    _sobel_tenengrad_batch_device,
    _tile_focus_scores,
    _tile_focus_scores_batch,
    focus_metric,
    haar_detail_gradient_variance,
    particle_clarity_metric,
    sobel_tenengrad_variance,
)
from .images import (
    _natural_key,
    build_background,
    correct_background,
    find_images,
    gaussian_lowpass,
    load_grayscale,
    tukey_window,
)
from .morphology import (
    MorphologySegmentation,
    _binary_close,
    _binary_dilate,
    _binary_erode,
    _tenengrad_binary_metrics,
    calibrate_tenengrad_threshold,
    measure_tenengrad_calibration_image,
    save_morphology_segmentation,
    segment_prefocus_regions,
)
from .output import (
    AsyncImageWriter,
    _draw_scale_bar,
    _nice_scale_length_um,
    normalize_for_save,
    group_accepted_particles_by_focus_depth,
    safe_depth_name,
    save_annotated_plane,
    save_image,
    save_reconstructed_image,
    scale_bar_geometry,
)
from .particles import (
    _feret_diameters_px,
    _fine_depths_around,
    detect_particle_windows,
    evaluate_particle_peak,
    fit_focus_peak_substep,
    measure_focused_particle,
    select_clear_particle_planes,
    select_clear_particle_planes_absolute,
    write_focused_particle_measurements,
)
from .pipeline import reconstruct_file, write_batch_clear_catalog, write_particle_continuity_audit
from .propagation import (
    AngularSpectrumReconstructor,
    DustCalibration,
    _propagate_complex,
    _propagate_complex_device,
    build_dust_calibration,
    correct_dust_field,
    dark_correct_intensity,
    recover_multiplane_field,
)

