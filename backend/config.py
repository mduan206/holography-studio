"""Configuration, paths, and presets for HoloResNet Studio backend."""

from __future__ import annotations

import os
from pathlib import Path

STUDIO_ROOT = Path(__file__).resolve().parents[1]
BUNDLED_DEPTH_RECON_ROOT = STUDIO_ROOT / "runtime_bundle" / "depth_reconstruction"
BUNDLED_CALIBRATION_ROOT = STUDIO_ROOT / "runtime_bundle" / "calibrations"


def _resolve_path(env_key: str, *candidates: Path) -> Path:
    env_val = os.environ.get(env_key)
    if env_val:
        return Path(env_val).expanduser().resolve()
    for cand in candidates:
        if cand.exists():
            return cand.resolve()
    return candidates[-1]


# Priority: env override -> self-contained runtime_bundle/ -> legacy workstation path
DEPTH_RECON_ROOT = _resolve_path(
    "HOLORESNET_DEPTH_RECON_ROOT",
    BUNDLED_DEPTH_RECON_ROOT,
    Path(r"E:\processing program\depth reconstruction"),
)
RUNTIME_BUNDLE_ACTIVE = DEPTH_RECON_ROOT == BUNDLED_DEPTH_RECON_ROOT.resolve()

PROC_DATA_ROOT = _resolve_path(
    "HOLORESNET_PROC_DATA_ROOT",
    Path(r"E:\Proc_data"),
    STUDIO_ROOT / "studio_data",
)
LAB_DATA_ROOT = _resolve_path(
    "HOLORESNET_LAB_DATA_ROOT",
    Path(r"E:\Lab_data"),
    STUDIO_ROOT,
)
CALIBRATION_ROOT = _resolve_path(
    "HOLORESNET_CALIBRATION_ROOT",
    Path(r"E:\Proc_data\标定结果文件夹"),
    BUNDLED_CALIBRATION_ROOT,
)

DATA_DIR = Path(os.environ.get("HOLORESNET_STUDIO_DATA_DIR", str(STUDIO_ROOT / "studio_data"))).resolve()
RUNS_DIR = DATA_DIR / "runs"
DUCKDB_PATH = DATA_DIR / "studio.duckdb"

DEFAULT_HOST = os.environ.get("HOLORESNET_STUDIO_HOST", "127.0.0.1")
DEFAULT_PORT = int(os.environ.get("HOLORESNET_STUDIO_PORT", "8765"))

SUPPORTED_PIPELINES = (
    "planb_selective_sup",
    "planb_nested_sup",
    "planb_nested_selfsup",
    "clean_pod4",
    "ortho_dual_pga",
    "holoresnet_v5_phys",
)

LEGACY_PIPELINE_ALIASES = {
    "holoresnet_v4_dual_pga": "ortho_dual_pga",
    "holoresnet_b5": "clean_pod4",
    "holoresnet_v4_raw_only": "clean_pod4",
}

TRAIN009_010_NATIVE_ONLY_PIPELINES = frozenset(
    {
        "planb_selective_sup",
        "planb_nested_sup",
        "planb_nested_selfsup",
        "clean_pod4",
        "ortho_dual_pga",
    }
)


def resolve_effective_band_mode(pipeline: str, requested_mode: str | None) -> str:
    """Resolve depth band per WP-SW-08 §2.6 (`SW-Fix-1`).

    - TRAIN-009/010 (`planb_*`, `clean_pod4`, `ortho_dual_pga`): `auto` / `stitch_2band` /
      `full100` map to `native` (`CF2/CF3=0-100, CF4=0-80, CF5/M8X=0-30 mm`, 2x faster &
      zero OOD `slab_mm` explosion); `band_5cm` is preserved for `native_subrange_filter`.
    - `holoresnet_v5_phys` (TRAIN-007): `auto` maps to `full100`; `band_5cm` / `stitch_2band`
      remain natively supported.
    """
    mode = str(requested_mode or "auto").strip().lower()
    resolved_pipe = LEGACY_PIPELINE_ALIASES.get(str(pipeline), str(pipeline))
    if resolved_pipe in TRAIN009_010_NATIVE_ONLY_PIPELINES:
        if mode in ("auto", "native", "stitch_2band", "full100"):
            return "native"
        return mode
    return "full100" if mode == "auto" else mode

SUPPORTED_OPTICS = ("CF2", "CF3", "CF4", "CF5")
SUPPORTED_FOCUS_MODES = ("learned", "particles")
SUPPORTED_SUBSTRATE_MODES = ("auto", "frame", "band", "off")
IMAGE_EXTENSIONS = (".tif", ".tiff", ".bmp", ".png", ".jpg", ".jpeg")

# Canonical Chinese labels for ALGO-004 v2 (ALGO-006) & legacy physical focus statuses
FOCUS_STATUS_LABELS: dict[str, str] = {
    "accepted_consensus_tog": "共识精聚焦 (ToG+Dubois 一致)",
    "accepted_dubois_override": "复场纠偏 (Dubois 否决跳峰)",
    "accepted_complex_tog": "复场精聚焦 (ToG/GoG)",
    "accepted_complex_dubois": "复场精聚焦 (Dubois)",
    "flat_keep_coarse": "平峰保留粗深度",
    "suppressed_coplanar_duplicate": "同平面重复轮廓合并",
    "suppressed_large_particle_shadow": "大颗粒离焦阴影剔除",
    "manual_refined": "手动框选复算",
    "accepted": "传统光强精聚焦",
    "focus_without_contour": "已聚焦 (无有效轮廓)",
    "board_consensus": "标定板统一焦面",
}


def focus_status_label(status: str | None) -> str:
    if not status:
        return ""
    return FOCUS_STATUS_LABELS.get(str(status), str(status))

# Max GPU-resident AngularSpectrumReconstructor instances in the z-slice cache.
# Each 1280x1024 complex64 spectrum + buffers takes ~45 MB VRAM -> 8 entries ~= 360 MB.
ZSLICE_CACHE_MAX_ITEMS = int(os.environ.get("HOLORESNET_ZSLICE_CACHE", "8"))


def ensure_data_dirs(data_dir: Path | None = None) -> tuple[Path, Path, Path]:
    base = Path(data_dir).resolve() if data_dir is not None else DATA_DIR
    runs = base / "runs"
    db_path = base / "studio.duckdb"
    base.mkdir(parents=True, exist_ok=True)
    runs.mkdir(parents=True, exist_ok=True)
    return base, runs, db_path
