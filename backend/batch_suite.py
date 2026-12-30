"""Automatic multi-folder / frame-gap combustion segment discovery & storage compaction engine."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from typing import Any

import cv2
from PIL import Image

from backend.config import DATA_DIR, IMAGE_EXTENSIONS, SUPPORTED_OPTICS
from backend.schemas import JobCreateRequest

# Average measured disk footprints per frame (1280x1024 / 1024x1024)
STORAGE_ESTIMATE_MB_PER_FRAME: dict[str, float] = {
    "full": 6.60,
    "balanced": 1.10,
    "compact": 0.22,
}


def job_input_fingerprint(req: JobCreateRequest, file_digests: dict[Path, str]) -> str:
    from hybrid_release import ASSETS

    def identify(name: str) -> tuple[str, str]:
        path = Path(name).resolve(strict=True)
        if path not in file_digests:
            with path.open("rb") as source:
                file_digests[path] = hashlib.file_digest(source, "sha256").hexdigest()
        return str(path), file_digests[path]

    config = req.model_dump(exclude={"name", "notes", "tags"})
    for key in ("images", "temporal_context"):
        config[key] = [identify(path) for path in config[key]]
    for key in ("lens_calibration", "mask_reference", "substrate_mask_file", "substrate_reference_file"):
        if config[key]:
            config[key] = identify(config[key])
    asset = ASSETS.get(req.pipeline)
    if asset is None:
        raise ValueError(f"当前推理运行时未打包模型 {req.pipeline}，无法核对复用指纹")
    config["weights"] = identify(str(asset[0]))
    config["fingerprint_version"] = 1
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

STORAGE_PROFILE_INFO: dict[str, dict[str, Any]] = {
    "full": {
        "label": "完整归档 (Full · ~6.6 MB/帧)",
        "mb_per_frame": 6.60,
        "description": "保留全部旧版 PNG (ALL_FOCUS / particles / signed_difference) + 诊断热图 + 逐帧 CSV",
    },
    "balanced": {
        "label": "大批量平衡 (Balanced 推荐 · ~1.1 MB/帧 · 省 83%)",
        "mb_per_frame": 1.10,
        "description": "ALL_FOCUS_clean 转高质量 JPEG + 保留全部诊断热图 (K_eff/α_pod/focus) + DuckDB/Parquet，Studio 全功能 100% 可用",
    },
    "compact": {
        "label": "极致省空间 (Compact · ~0.22 MB/帧 · 省 96%)",
        "mb_per_frame": 0.22,
        "description": "ALL_FOCUS_clean 转 JPEG + 仅首/中/末关键帧保留诊断热图 + DuckDB/Parquet；实时 Z 切片/聚焦曲线/3D/统计 100% 可用",
    },
}

_SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules", "studio_data", ".runtime_cache"}
_TRAILING_INT_RE = re.compile(r"^(.*?)(\d+)([^0-9]*)$")
_NATURAL_RE = re.compile(r"(\d+)")


def _natural_key(name: str) -> list[Any]:
    return [int(tok) if tok.isdigit() else tok.casefold() for tok in _NATURAL_RE.split(name)]


def infer_optics_from_text(text: str) -> tuple[str, bool]:
    """Infer optics group (`CF2`/`CF3`/`CF4`/`CF5`) from path/filename. Returns `(optics, was_inferred)`."""
    up = text.upper()
    # Explicit token match first (avoid accidental matches)
    for opt in ("CF5", "CF4", "CF3", "CF2"):
        if re.search(rf"(?:^|[^A-Z0-9]){opt}(?:$|[^A-Z0-9])", up) or opt in up:
            return opt, True
    if "M8X" in up or "_8X" in up or "-8X" in up:
        return "CF5", True
    return "CF4", False


def parse_frame_number(path: Path) -> tuple[str, int | None]:
    """Extract `(prefix_key, frame_number)` from a filename stem using its trailing integer."""
    m = _TRAILING_INT_RE.match(path.stem)
    if not m:
        return f"{path.stem.casefold()}|{path.suffix.lower()}", None
    prefix, num_str, suffix = m.group(1), m.group(2), m.group(3)
    key = f"{prefix.casefold()}|*{suffix.casefold()}|{path.suffix.lower()}"
    return key, int(num_str)


def _select_frames_with_cap(
    items: list[tuple[int | None, Path]],
    max_frames: int | None,
    sample_mode: str,
) -> list[tuple[int | None, Path]]:
    if max_frames is None or max_frames <= 0 or len(items) <= max_frames:
        return items
    n = len(items)
    if sample_mode == "head":
        return items[:max_frames]
    if sample_mode == "stride":
        if max_frames == 1:
            return [items[n // 2]]
        idxs = [round(i * (n - 1) / (max_frames - 1)) for i in range(max_frames)]
        seen: set[int] = set()
        out = []
        for idx in idxs:
            if idx not in seen:
                seen.add(idx)
                out.append(items[idx])
        return out
    # Default: "center" window (matches middle-segment extraction)
    start = max(0, (n - max_frames) // 2)
    return items[start : start + max_frames]


def _probe_image_meta(path: Path) -> tuple[list[int] | None, str | None]:
    try:
        with Image.open(path) as im:
            shape = [int(im.height), int(im.width)]
            mode = str(im.mode)
            return shape, mode
    except Exception:
        return None, None


def get_disk_free_gb(path: Path | None = None) -> float:
    target = path if path is not None and path.exists() else DATA_DIR
    try:
        usage = shutil.disk_usage(str(target))
        return round(usage.free / (1024 ** 3), 2)
    except Exception:
        return 0.0


def discover_combustion_segments(
    root_dir: str | Path,
    *,
    calibrations_by_optics: dict[str, list[str]] | None = None,
    max_frame_gap: int = 2,
    min_segment_frames: int = 3,
    max_frames_per_segment: int | None = None,
    sample_mode: str = "center",
    filename_regex: str | None = None,
    include_extensions: tuple[str, ...] = IMAGE_EXTENSIONS,
) -> dict[str, Any]:
    """Recursively discover nested folders & split non-contiguous frame numbers into combustion segments."""
    root = Path(root_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"目录不存在：{root}")

    rx = re.compile(filename_regex) if filename_regex else None
    ext_set = {e.lower() for e in include_extensions}
    calibs = calibrations_by_optics or {}
    gap_lim = max(1, int(max_frame_gap))
    min_len = max(1, int(min_segment_frames))

    # Walk directory tree deterministically in natural order
    image_dirs: list[tuple[Path, list[Path]]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            [d for d in dirnames if not d.startswith(".") and d not in _SKIP_DIRS],
            key=_natural_key,
        )
        cur = Path(dirpath)
        imgs = [
            cur / fn
            for fn in filenames
            if Path(fn).suffix.lower() in ext_set and (rx is None or rx.search(fn))
        ]
        if imgs:
            image_dirs.append((cur, imgs))

    segments: list[dict[str, Any]] = []
    condition_set: set[str] = set()
    optics_counts: dict[str, int] = defaultdict(int)
    seg_counter = 0

    for folder, imgs in image_dirs:
        rel_parts = folder.relative_to(root).parts if folder != root else ()
        condition = rel_parts[0] if len(rel_parts) >= 1 else folder.name
        sub_label = "/".join(rel_parts[1:]) if len(rel_parts) >= 2 else ""
        condition_set.add(condition)

        # Group by filename prefix + extension so different cameras/series in the same dir don't mix
        grouped: dict[str, list[tuple[int | None, Path]]] = defaultdict(list)
        for p in imgs:
            pkey, fnum = parse_frame_number(p)
            grouped[pkey].append((fnum, p))

        # Build raw contiguous chunks within each prefix group
        folder_chunks: list[list[tuple[int | None, Path]]] = []
        for pkey in sorted(grouped.keys(), key=_natural_key):
            items = grouped[pkey]
            numbered = [it for it in items if it[0] is not None]
            unnumbered = [it for it in items if it[0] is None]
            if numbered:
                numbered.sort(key=lambda x: (int(x[0]), _natural_key(x[1].name)))  # type: ignore[arg-type]
                cur_chunk: list[tuple[int | None, Path]] = [numbered[0]]
                for prev_it, cur_it in zip(numbered, numbered[1:]):
                    prev_n = int(prev_it[0])  # type: ignore[arg-type]
                    cur_n = int(cur_it[0])  # type: ignore[arg-type]
                    if cur_n - prev_n > gap_lim:
                        if len(cur_chunk) >= min_len:
                            folder_chunks.append(cur_chunk)
                        cur_chunk = [cur_it]
                    else:
                        cur_chunk.append(cur_it)
                if len(cur_chunk) >= min_len:
                    folder_chunks.append(cur_chunk)
            if unnumbered:
                unnumbered.sort(key=lambda x: _natural_key(x[1].name))
                if len(unnumbered) >= min_len:
                    folder_chunks.append(unnumbered)

        multi_in_folder = len(folder_chunks) > 1
        for chunk_idx, raw_chunk in enumerate(folder_chunks, 1):
            selected = _select_frames_with_cap(raw_chunk, max_frames_per_segment, sample_mode)
            if not selected:
                continue
            seg_counter += 1
            f_start = selected[0][0]
            f_end = selected[-1][0]
            first_path = selected[0][1]
            last_path = selected[-1][1]

            # Build readable segment name
            if sub_label and not multi_in_folder:
                seg_name = sub_label
            elif sub_label and multi_in_folder:
                rng = f"{f_start}-{f_end}" if f_start is not None and f_end is not None else f"part{chunk_idx}"
                seg_name = f"{sub_label}/seg{chunk_idx:02d}_{rng}"
            elif multi_in_folder:
                rng = f"{f_start}-{f_end}" if f_start is not None and f_end is not None else f"part{chunk_idx}"
                seg_name = f"seg{chunk_idx:02d}_{rng}"
            else:
                rng = f"{f_start}-{f_end}" if f_start is not None and f_end is not None else f"{len(selected)}f"
                seg_name = f"seg01_{rng}"

            hint_str = f"{folder.relative_to(root) if folder != root else folder.name}/{first_path.name}"
            optics, inferred = infer_optics_from_text(hint_str)
            if optics not in SUPPORTED_OPTICS:
                optics, inferred = "CF4", False
            optics_counts[optics] += 1

            default_cal = (calibs.get(optics) or [None])[0]
            shape, img_mode = _probe_image_meta(first_path)

            segments.append(
                {
                    "segment_id": f"seg_{seg_counter:03d}",
                    "condition": condition,
                    "segment_name": seg_name,
                    "display_name": f"{condition}/{seg_name}" if condition != seg_name else condition,
                    "relative_dir": str(folder.relative_to(root)) if folder != root else ".",
                    "directory": str(folder),
                    "optics": optics,
                    "optics_inferred": inferred,
                    "lens_calibration": default_cal,
                    "frame_count": len(selected),
                    "original_frame_count": len(raw_chunk),
                    "frame_start_num": f_start,
                    "frame_end_num": f_end,
                    "first_file": first_path.name,
                    "last_file": last_path.name,
                    "image_shape": shape,
                    "image_mode": img_mode,
                    "images": [str(p.resolve()) for _, p in selected],
                }
            )

    total_frames = sum(s["frame_count"] for s in segments)
    disk_free_gb = get_disk_free_gb(DATA_DIR)
    est_per_model_mb = {
        prof: round(total_frames * mb_f, 1)
        for prof, mb_f in STORAGE_ESTIMATE_MB_PER_FRAME.items()
    }

    return {
        "root_dir": str(root),
        "condition_count": len(condition_set),
        "segment_count": len(segments),
        "total_frames": total_frames,
        "optics_breakdown": dict(optics_counts),
        "disk_free_gb": disk_free_gb,
        "estimated_mb_per_model": est_per_model_mb,
        "storage_profiles": STORAGE_PROFILE_INFO,
        "segments": segments,
    }


def measure_dir_bytes(path: Path) -> int:
    if not path.is_dir():
        return 0
    total = 0
    for root, _dirs, files in os.walk(path):
        for fn in files:
            try:
                total += (Path(root) / fn).stat().st_size
            except OSError:
                pass
    return total


def _convert_png_to_jpeg(src_png: Path, dst_jpg: Path, quality: int = 90) -> bool:
    if not src_png.is_file():
        return False
    arr = cv2.imread(str(src_png), cv2.IMREAD_UNCHANGED)
    if arr is None:
        return False
    tmp = dst_jpg.with_suffix(".jpg.tmp")
    ok, enc = cv2.imencode(".jpg", arr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return False
    tmp.write_bytes(enc.tobytes())
    tmp.replace(dst_jpg)
    return True


def apply_storage_profile_to_frame(
    frame_dir: Path,
    profile: str,
    *,
    is_keyframe: bool = False,
    remove_frame_csv: bool = False,
) -> int:
    """Apply `full` / `balanced` / `compact` pruning to a single frame directory. Returns bytes freed."""
    if profile == "full" or not frame_dir.is_dir():
        return 0
    marker = frame_dir / ".compacted"
    if profile == "balanced" and marker.is_file() and marker.read_text(encoding="utf-8").strip() == "compact":
        return 0

    before = measure_dir_bytes(frame_dir)
    jpeg_q = 90 if profile == "balanced" else 84

    # 1. Convert ALL_FOCUS_clean.png (or fallback ALL_FOCUS.png) -> ALL_FOCUS_clean.jpg
    clean_png = frame_dir / "ALL_FOCUS_clean.png"
    af_png = frame_dir / "ALL_FOCUS.png"
    clean_jpg = frame_dir / "ALL_FOCUS_clean.jpg"
    src_for_jpg = clean_png if clean_png.is_file() else (af_png if af_png.is_file() else None)
    if src_for_jpg is not None and not clean_jpg.is_file():
        if not _convert_png_to_jpeg(src_for_jpg, clean_jpg, quality=jpeg_q):
            return 0

    # 2. Remove large redundant PNG artifacts never displayed by Studio WebGL2 viewer
    redundant = [
        "ALL_FOCUS.png",
        "ALL_FOCUS_clean.png",
        "particles.png",
        "signed_difference.png",
    ]
    for name in redundant:
        p = frame_dir / name
        if p.is_file():
            try:
                p.unlink()
            except OSError:
                pass

    # 3. In compact mode, keep diagnostics.npz only on representative keyframes (first/mid/last)
    if profile == "compact" and not is_keyframe:
        diag = frame_dir / "diagnostics.npz"
        if diag.is_file():
            try:
                diag.unlink()
            except OSError:
                pass

    # 4. Optional per-frame CSV cleanup (after DuckDB + particles.parquet are safely committed)
    if remove_frame_csv:
        fcsv = frame_dir / "focused_particle_measurements.csv"
        if fcsv.is_file():
            try:
                fcsv.unlink()
            except OSError:
                pass

    # Marker file so checkpoint resume recognizes compacted completed frames
    try:
        marker.write_text(profile, encoding="utf-8")
    except OSError:
        pass

    after = measure_dir_bytes(frame_dir)
    return max(0, before - after)


def compact_job_dir(output_dir: Path, profile: str = "balanced", *, keep_frame_csv: bool = False) -> dict[str, Any]:
    """Post-hoc compact an existing completed job directory. Returns exact before/after/freed MB."""
    if profile not in ("full", "balanced", "compact"):
        raise ValueError(f"Unsupported storage_profile: {profile}")
    if not output_dir.is_dir():
        return {"before_mb": 0.0, "after_mb": 0.0, "freed_mb": 0.0, "profile": profile}

    before = measure_dir_bytes(output_dir)
    if profile != "full":
        frames_root = output_dir / "frames"
        if frames_root.is_dir():
            fdirs = sorted([d for d in frames_root.iterdir() if d.is_dir()], key=lambda p: p.name)
            n = len(fdirs)
            key_indices = {0, n // 2, max(0, n - 1)} if n > 0 else set()
            for idx, fdir in enumerate(fdirs):
                apply_storage_profile_to_frame(
                    fdir,
                    profile,
                    is_keyframe=(idx in key_indices),
                    remove_frame_csv=not keep_frame_csv,
                )
        # In compact mode, Parquet + DuckDB is authoritative; drop redundant flat root CSV (export regenerates on demand)
        if profile == "compact" and not keep_frame_csv:
            root_csv = output_dir / "particle_measurements.csv"
            if root_csv.is_file() and (output_dir / "particles.parquet").is_file():
                try:
                    root_csv.unlink()
                except OSError:
                    pass

    after = measure_dir_bytes(output_dir)
    freed = max(0, before - after)
    return {
        "before_mb": round(before / (1024 ** 2), 2),
        "after_mb": round(after / (1024 ** 2), 2),
        "freed_mb": round(freed / (1024 ** 2), 2),
        "profile": profile,
    }
