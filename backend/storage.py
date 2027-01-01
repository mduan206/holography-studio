"""Dual storage engine: DuckDB analytical store + Parquet + legacy CSV/JSON compatibility."""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import threading
from typing import Any

from backend.config import focus_status_label
import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


PARTICLE_COLUMNS: tuple[tuple[str, str, pa.DataType], ...] = (
    ("job_id", "VARCHAR", pa.string()),
    ("frame_index", "INTEGER", pa.int32()),
    ("particle_id", "INTEGER", pa.int32()),
    ("source_image", "VARCHAR", pa.string()),
    ("confidence", "DOUBLE", pa.float64()),
    ("box_left_px", "DOUBLE", pa.float64()),
    ("box_top_px", "DOUBLE", pa.float64()),
    ("box_right_px", "DOUBLE", pa.float64()),
    ("box_bottom_px", "DOUBLE", pa.float64()),
    ("detection_x_px", "DOUBLE", pa.float64()),
    ("detection_row_px_from_top", "DOUBLE", pa.float64()),
    ("coarse_z_mm", "DOUBLE", pa.float64()),
    ("focus_peak_z_mm", "DOUBLE", pa.float64()),
    ("reconstruction_z_mm", "DOUBLE", pa.float64()),
    ("refinement_applied", "BOOLEAN", pa.bool_()),
    ("measurement_valid", "BOOLEAN", pa.bool_()),
    ("size_reason", "VARCHAR", pa.string()),
    ("centroid_x_px", "DOUBLE", pa.float64()),
    ("centroid_y_px", "DOUBLE", pa.float64()),
    ("centroid_row_px_from_top", "DOUBLE", pa.float64()),
    ("centroid_x_um", "DOUBLE", pa.float64()),
    ("centroid_y_um", "DOUBLE", pa.float64()),
    ("image_area_px", "DOUBLE", pa.float64()),
    ("image_area_um2", "DOUBLE", pa.float64()),
    ("apparent_equivalent_diameter_um", "DOUBLE", pa.float64()),
    ("longest_diameter_um", "DOUBLE", pa.float64()),
    ("shortest_diameter_um", "DOUBLE", pa.float64()),
    ("circularity", "DOUBLE", pa.float64()),
    ("contour_left_px", "DOUBLE", pa.float64()),
    ("contour_top_px", "DOUBLE", pa.float64()),
    ("contour_right_px", "DOUBLE", pa.float64()),
    ("contour_bottom_px", "DOUBLE", pa.float64()),
    ("merged_box_count", "INTEGER", pa.int32()),
    ("merged_source_particle_ids", "VARCHAR", pa.string()),
    ("candidate_source", "VARCHAR", pa.string()),
    ("candidate_z_mm", "DOUBLE", pa.float64()),
    ("calibrated_z_mm", "DOUBLE", pa.float64()),
    ("calibrated_x_um", "DOUBLE", pa.float64()),
    ("calibrated_y_um", "DOUBLE", pa.float64()),
    ("calibrated_equivalent_diameter_um", "DOUBLE", pa.float64()),
    ("focus_status", "VARCHAR", pa.string()),
    ("focus_score", "DOUBLE", pa.float64()),
    ("focus_prominence", "DOUBLE", pa.float64()),
    ("track_id", "INTEGER", pa.int32()),
    ("review_status", "VARCHAR", pa.string()),
    ("large_review_triggered", "BOOLEAN", pa.bool_()),
    ("large_review_status", "VARCHAR", pa.string()),
    ("soot_score", "DOUBLE", pa.float64()),
    ("local_contrast_norm", "DOUBLE", pa.float64()),
    ("outer_dark_frac_global", "DOUBLE", pa.float64()),
    ("scale_inflation_ratio", "DOUBLE", pa.float64()),
    ("axial_tenengrad_prominence", "DOUBLE", pa.float64()),
    ("prior_diameter_px", "DOUBLE", pa.float64()),
    ("edit_history_json", "VARCHAR", pa.string()),
)

UNDO_TRACKED_FIELDS: tuple[str, ...] = (
    "review_status",
    "reconstruction_z_mm",
    "focus_peak_z_mm",
    "measurement_valid",
    "size_reason",
    "centroid_x_px",
    "centroid_y_px",
    "centroid_row_px_from_top",
    "centroid_x_um",
    "centroid_y_um",
    "image_area_px",
    "image_area_um2",
    "apparent_equivalent_diameter_um",
    "longest_diameter_um",
    "shortest_diameter_um",
    "circularity",
    "focus_score",
    "focus_prominence",
    "focus_status",
)

PARQUET_SCHEMA = pa.schema([(name, arrow_t) for name, _, arrow_t in PARTICLE_COLUMNS])
ALLOWED_SORT_COLUMNS = {
    "frame_index",
    "particle_id",
    "confidence",
    "reconstruction_z_mm",
    "apparent_equivalent_diameter_um",
    "longest_diameter_um",
    "circularity",
    "focus_score",
}


def _to_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _to_int(val: Any) -> int | None:
    if val is None or val == "":
        return None
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return None


def _to_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        return val.strip().lower() in ("true", "1", "yes")
    return False


def _to_str(val: Any) -> str | None:
    if val is None:
        return None
    return str(val)


def normalize_particle_row(job_id: str, row: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, sql_t, _ in PARTICLE_COLUMNS:
        if name == "job_id":
            out[name] = job_id
            continue
        raw = row.get(name)
        if sql_t == "DOUBLE":
            out[name] = _to_float(raw)
        elif sql_t == "INTEGER":
            out[name] = _to_int(raw)
        elif sql_t == "BOOLEAN":
            out[name] = _to_bool(raw)
        else:
            if name == "review_status":
                out[name] = _to_str(raw) if raw not in (None, "") else "unreviewed"
            else:
                out[name] = _to_str(raw) if raw is not None else ("" if name == "size_reason" else None)
    return out


def records_to_arrow_table(job_id: str, rows: list[dict[str, Any]]) -> pa.Table:
    norm = [normalize_particle_row(job_id, r) for r in rows]
    cols = {}
    for name, _, arrow_t in PARTICLE_COLUMNS:
        cols[name] = pa.array([r[name] for r in norm], type=arrow_t)
    return pa.table(cols, schema=PARQUET_SCHEMA)


def write_particles_parquet(parquet_path: Path, job_id: str, rows: list[dict[str, Any]]) -> Path:
    table = records_to_arrow_table(job_id, rows)
    tmp = parquet_path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp, compression="snappy")
    tmp.replace(parquet_path)
    return parquet_path


class StudioStorage:
    """Thread-safe DuckDB + Parquet analytical storage backend."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._particle_revisions: dict[str, int] = {}
        self._conn = duckdb.connect(str(self.db_path))
        self._init_schema()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def transaction(self):
        with self._lock:
            self._conn.execute("BEGIN TRANSACTION")
            try:
                yield
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id VARCHAR PRIMARY KEY,
                    name VARCHAR NOT NULL,
                    status VARCHAR NOT NULL,
                    pipeline VARCHAR NOT NULL,
                    optics VARCHAR NOT NULL,
                    focus_mode VARCHAR NOT NULL,
                    total_frames INTEGER NOT NULL,
                    completed_frames INTEGER NOT NULL DEFAULT 0,
                    progress_percent DOUBLE NOT NULL DEFAULT 0.0,
                    current_message VARCHAR NOT NULL DEFAULT '',
                    particle_count INTEGER NOT NULL DEFAULT 0,
                    sized_particle_count INTEGER NOT NULL DEFAULT 0,
                    d10_um DOUBLE,
                    d50_um DOUBLE,
                    d90_um DOUBLE,
                    smd_d32_um DOUBLE,
                    mean_diameter_um DOUBLE,
                    optical_magnification DOUBLE,
                    effective_pixel_size_um DOUBLE,
                    elapsed_seconds DOUBLE,
                    fps DOUBLE,
                    eta_seconds DOUBLE,
                    output_dir VARCHAR NOT NULL,
                    created_at VARCHAR NOT NULL,
                    started_at VARCHAR,
                    finished_at VARCHAR,
                    error_message VARCHAR,
                    tags_json VARCHAR NOT NULL DEFAULT '[]',
                    config_json VARCHAR NOT NULL DEFAULT '{}',
                    summary_json VARCHAR NOT NULL DEFAULT '{}'
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS frames (
                    job_id VARCHAR NOT NULL,
                    frame_index INTEGER NOT NULL,
                    source_image VARCHAR NOT NULL,
                    frame_name VARCHAR NOT NULL,
                    frame_dir VARCHAR NOT NULL,
                    particle_count INTEGER NOT NULL DEFAULT 0,
                    sized_particle_count INTEGER NOT NULL DEFAULT 0,
                    d10_um DOUBLE,
                    d50_um DOUBLE,
                    d90_um DOUBLE,
                    mean_diameter_um DOUBLE,
                    min_z_mm DOUBLE,
                    max_z_mm DOUBLE,
                    coarse_ms DOUBLE,
                    temporal_state VARCHAR,
                    has_all_focus BOOLEAN NOT NULL DEFAULT FALSE,
                    has_all_focus_clean BOOLEAN NOT NULL DEFAULT FALSE,
                    has_diagnostics BOOLEAN NOT NULL DEFAULT FALSE,
                    available_diagnostics_json VARCHAR NOT NULL DEFAULT '[]',
                    PRIMARY KEY (job_id, frame_index)
                )
                """
            )
            p_cols_sql = ",\n                    ".join(f"{n} {t}" for n, t, _ in PARTICLE_COLUMNS)
            self._conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS particles (
                    {p_cols_sql},
                    PRIMARY KEY (job_id, frame_index, particle_id)
                )
                """
            )
            # Smooth schema migration for existing studio.duckdb databases
            self._conn.execute("ALTER TABLE particles ADD COLUMN IF NOT EXISTS track_id INTEGER")
            self._conn.execute("ALTER TABLE particles ADD COLUMN IF NOT EXISTS review_status VARCHAR DEFAULT 'unreviewed'")
            self._conn.execute("ALTER TABLE particles ADD COLUMN IF NOT EXISTS large_review_triggered BOOLEAN DEFAULT FALSE")
            self._conn.execute("ALTER TABLE particles ADD COLUMN IF NOT EXISTS large_review_status VARCHAR")
            self._conn.execute("ALTER TABLE particles ADD COLUMN IF NOT EXISTS soot_score DOUBLE")
            self._conn.execute("ALTER TABLE particles ADD COLUMN IF NOT EXISTS local_contrast_norm DOUBLE")
            self._conn.execute("ALTER TABLE particles ADD COLUMN IF NOT EXISTS outer_dark_frac_global DOUBLE")
            self._conn.execute("ALTER TABLE particles ADD COLUMN IF NOT EXISTS scale_inflation_ratio DOUBLE")
            self._conn.execute("ALTER TABLE particles ADD COLUMN IF NOT EXISTS axial_tenengrad_prominence DOUBLE")
            self._conn.execute("ALTER TABLE particles ADD COLUMN IF NOT EXISTS prior_diameter_px DOUBLE")
            self._conn.execute("ALTER TABLE particles ADD COLUMN IF NOT EXISTS edit_history_json VARCHAR")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS suites (
                    suite_id VARCHAR PRIMARY KEY,
                    name VARCHAR NOT NULL,
                    root_dir VARCHAR NOT NULL,
                    created_at VARCHAR NOT NULL,
                    storage_profile VARCHAR NOT NULL DEFAULT 'balanced',
                    config_json VARCHAR NOT NULL DEFAULT '{}',
                    job_ids_json VARCHAR NOT NULL DEFAULT '[]',
                    segments_json VARCHAR NOT NULL DEFAULT '[]'
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tracks (
                    job_id VARCHAR NOT NULL,
                    track_id INTEGER NOT NULL,
                    frame_start INTEGER NOT NULL,
                    frame_end INTEGER NOT NULL,
                    frame_count INTEGER NOT NULL,
                    fps_hz DOUBLE NOT NULL,
                    mean_speed_mm_s DOUBLE NOT NULL,
                    max_speed_mm_s DOUBLE NOT NULL,
                    mean_vx_mm_s DOUBLE NOT NULL,
                    mean_vy_mm_s DOUBLE NOT NULL,
                    mean_vz_mm_s DOUBLE NOT NULL,
                    start_diam_um DOUBLE,
                    end_diam_um DOUBLE,
                    mean_diam_um DOUBLE,
                    delta_diam_um DOUBLE,
                    diam_rate_um_per_ms DOUBLE,
                    total_disp_mm DOUBLE NOT NULL,
                    points_json VARCHAR NOT NULL,
                    PRIMARY KEY (job_id, track_id)
                )
                """
            )

    # ------------------------------------------------------------------ Jobs --
    def create_job(
        self,
        *,
        job_id: str,
        name: str,
        pipeline: str,
        optics: str,
        focus_mode: str,
        total_frames: int,
        output_dir: Path,
        config: dict[str, Any],
        tags: list[str] | None = None,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO jobs (
                    job_id, name, status, pipeline, optics, focus_mode,
                    total_frames, completed_frames, progress_percent, current_message,
                    output_dir, created_at, tags_json, config_json, summary_json
                ) VALUES (?, ?, 'queued', ?, ?, ?, ?, 0, 0.0, '已加入队列', ?, ?, ?, ?, '{}')
                """,
                [
                    job_id,
                    name,
                    pipeline,
                    optics,
                    focus_mode,
                    int(total_frames),
                    str(output_dir),
                    now,
                    json.dumps(tags or [], ensure_ascii=False),
                    json.dumps(config, ensure_ascii=False),
                ],
            )
        return self.get_job(job_id)  # type: ignore[return-value]

    def update_job(self, job_id: str, **fields: Any) -> None:
        if not fields:
            return
        allowed = {
            "name", "status", "completed_frames", "progress_percent", "current_message",
            "particle_count", "sized_particle_count", "d10_um", "d50_um", "d90_um",
            "smd_d32_um", "mean_diameter_um", "optical_magnification", "effective_pixel_size_um",
            "elapsed_seconds", "fps", "eta_seconds", "started_at", "finished_at",
            "error_message", "tags_json", "summary_json",
        }
        assignments = []
        values = []
        for k, v in fields.items():
            if k == "tags":
                k, v = "tags_json", json.dumps(v, ensure_ascii=False)
            elif k == "summary":
                k, v = "summary_json", json.dumps(v, ensure_ascii=False)
            if k not in allowed:
                raise ValueError(f"Unknown job field: {k}")
            assignments.append(f"{k} = ?")
            values.append(v)
        values.append(job_id)
        with self._lock:
            self._conn.execute(f"UPDATE jobs SET {', '.join(assignments)} WHERE job_id = ?", values)

    def _row_to_job(self, cols: list[str], row: tuple[Any, ...], include_detail: bool = False) -> dict[str, Any]:
        d = dict(zip(cols, row))
        d["tags"] = json.loads(d.pop("tags_json", "[]") or "[]")
        cfg = json.loads(d.pop("config_json", "{}") or "{}")
        summ = json.loads(d.pop("summary_json", "{}") or "{}")
        if include_detail:
            d["config"] = cfg
            d["summary"] = summ
            out_dir = Path(d["output_dir"])
            d["artifacts"] = {
                "particles_csv": str(out_dir / "particle_measurements.csv") if (out_dir / "particle_measurements.csv").is_file() else None,
                "particles_parquet": str(out_dir / "particles.parquet") if (out_dir / "particles.parquet").is_file() else None,
                "batch_summary_json": str(out_dir / "batch_summary.json") if (out_dir / "batch_summary.json").is_file() else None,
                "hybrid_summary_json": str(out_dir / "hybrid_summary.json") if (out_dir / "hybrid_summary.json").is_file() else None,
                "run_manifest_json": str(out_dir / "run_manifest.json") if (out_dir / "run_manifest.json").is_file() else None,
            }
        return d

    def get_job(self, job_id: str, include_detail: bool = True) -> dict[str, Any] | None:
        with self._lock:
            cur = self._conn.execute("SELECT * FROM jobs WHERE job_id = ?", [job_id])
            row = cur.fetchone()
            if row is None:
                return None
            cols = [desc[0] for desc in cur.description]
        return self._row_to_job(cols, row, include_detail=include_detail)

    def list_jobs(self, status: str | None = None, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        with self._lock:
            if status:
                cur = self._conn.execute(
                    "SELECT * FROM jobs WHERE status = ? ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    [status, int(limit), int(offset)],
                )
            else:
                cur = self._conn.execute(
                    "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    [int(limit), int(offset)],
                )
            rows = cur.fetchall()
            cols = [desc[0] for desc in cur.description]
        return [self._row_to_job(cols, r, include_detail=False) for r in rows]

    def reusable_jobs(self, fingerprints: set[str]) -> dict[str, str]:
        with self._lock:
            candidates = self._conn.execute(
                "SELECT job_id, json_extract_string(config_json, '$.input_fingerprint'), "
                "output_dir, total_frames, particle_count, config_json FROM jobs WHERE status = 'completed' "
                "AND json_extract_string(config_json, '$.input_fingerprint') IN (SELECT unnest(?)) "
                "ORDER BY created_at DESC, job_id DESC", [sorted(fingerprints)],
            ).fetchall()
            matches = {}
            for job_id, fingerprint, output_dir, frame_count, particle_count, config_json in candidates:
                if fingerprint in matches:
                    continue
                output = Path(output_dir)
                if not all((output / filename).is_file() for filename in ("batch_summary.json", "particles.parquet")):
                    continue
                frames = self.list_frames(job_id)
                if len(frames) != frame_count or sum(f["particle_count"] for f in frames) != particle_count:
                    continue
                if not all(Path(f["frame_dir"]).is_dir() for f in frames):
                    continue
                profile = json.loads(config_json).get("storage_profile", "full")
                try:
                    markers = [Path(f["frame_dir"]) / ".compacted" for f in frames]
                    if profile == "full" and any(marker.exists() for marker in markers):
                        continue
                    if profile == "balanced" and any(
                        marker.is_file() and marker.read_text(encoding="utf-8").strip() == "compact" for marker in markers
                    ):
                        continue
                    if pq.read_metadata(output / "particles.parquet").num_rows != particle_count:
                        continue
                except (OSError, ValueError):
                    continue
                matches[fingerprint] = job_id
            return matches

    def delete_job(self, job_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("SELECT 1 FROM jobs WHERE job_id = ?", [job_id])
            if cur.fetchone() is None:
                return False
            self._conn.execute("DELETE FROM tracks WHERE job_id = ?", [job_id])
            self._conn.execute("DELETE FROM particles WHERE job_id = ?", [job_id])
            self._conn.execute("DELETE FROM frames WHERE job_id = ?", [job_id])
            self._conn.execute("DELETE FROM jobs WHERE job_id = ?", [job_id])
            return True

    # --------------------------------------------------------- Frames & Rows --
    def upsert_frame(self, frame: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO frames (
                    job_id, frame_index, source_image, frame_name, frame_dir,
                    particle_count, sized_particle_count, d10_um, d50_um, d90_um,
                    mean_diameter_um, min_z_mm, max_z_mm, coarse_ms, temporal_state,
                    has_all_focus, has_all_focus_clean, has_diagnostics, available_diagnostics_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    frame["job_id"],
                    int(frame["frame_index"]),
                    str(frame["source_image"]),
                    str(frame["frame_name"]),
                    str(frame["frame_dir"]),
                    int(frame.get("particle_count", 0)),
                    int(frame.get("sized_particle_count", 0)),
                    _to_float(frame.get("d10_um")),
                    _to_float(frame.get("d50_um")),
                    _to_float(frame.get("d90_um")),
                    _to_float(frame.get("mean_diameter_um")),
                    _to_float(frame.get("min_z_mm")),
                    _to_float(frame.get("max_z_mm")),
                    _to_float(frame.get("coarse_ms")),
                    frame.get("temporal_state"),
                    bool(frame.get("has_all_focus", False)),
                    bool(frame.get("has_all_focus_clean", False)),
                    bool(frame.get("has_diagnostics", False)),
                    json.dumps(frame.get("available_diagnostics", []), ensure_ascii=False),
                ],
            )

    def list_frames(self, job_id: str) -> list[dict[str, Any]]:
        with self._lock:
            cur = self._conn.execute(
                "SELECT * FROM frames WHERE job_id = ? ORDER BY frame_index ASC",
                [job_id],
            )
            rows = cur.fetchall()
            cols = [desc[0] for desc in cur.description]
        out = []
        for r in rows:
            d = dict(zip(cols, r))
            d["available_diagnostics"] = json.loads(d.pop("available_diagnostics_json", "[]") or "[]")
            out.append(d)
        return out

    def get_frame(self, job_id: str, frame_index: int) -> dict[str, Any] | None:
        with self._lock:
            cur = self._conn.execute(
                "SELECT * FROM frames WHERE job_id = ? AND frame_index = ?",
                [job_id, int(frame_index)],
            )
            row = cur.fetchone()
            if row is None:
                return None
            cols = [desc[0] for desc in cur.description]
        d = dict(zip(cols, row))
        d["available_diagnostics"] = json.loads(d.pop("available_diagnostics_json", "[]") or "[]")
        return d

    def has_frame_checkpoint(self, job_id: str, frame_index: int) -> bool:
        with self._lock:
            frame = self.get_frame(job_id, frame_index)
            if frame is None:
                return False
            count = self._conn.execute(
                "SELECT COUNT(*) FROM particles WHERE job_id = ? AND frame_index = ? "
                "AND COALESCE(review_status, 'unreviewed') != 'deleted'",
                [job_id, frame_index],
            ).fetchone()[0]
            return count == frame["particle_count"]

    def record_inference_frame(self, frame: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
        job_id, frame_index = frame["job_id"], int(frame["frame_index"])
        with self.transaction():
            if self.has_frame_checkpoint(job_id, frame_index):
                return self.get_frame(job_id, frame_index)
            if len(rows) != frame["particle_count"] or len({r.get("particle_id") for r in rows}) != len(rows):
                raise ValueError(f"帧 #{frame_index} 颗粒表不完整，无法登记断点")
            self.upsert_frame_particles(job_id, frame_index, rows)
            self.upsert_frame(frame)
            self._invalidate_tracks_locked(job_id)
        return frame

    def replace_job_particles(self, job_id: str, rows: list[dict[str, Any]], parquet_path: Path | None = None) -> dict[str, Any]:
        """Bulk-insert all particles for a job via Arrow zero-copy + write Parquet."""
        table = records_to_arrow_table(job_id, rows)
        if parquet_path is not None:
            tmp = parquet_path.with_suffix(".parquet.tmp")
            pq.write_table(table, tmp, compression="snappy")
            tmp.replace(parquet_path)

        with self._lock:
            self._conn.execute("DELETE FROM particles WHERE job_id = ?", [job_id])
            if table.num_rows > 0:
                self._conn.register("_tmp_particles_arrow", table)
                try:
                    col_list = ", ".join(name for name, _, _ in PARTICLE_COLUMNS)
                    self._conn.execute(
                        f"INSERT INTO particles ({col_list}) SELECT {col_list} FROM _tmp_particles_arrow"
                    )
                finally:
                    self._conn.unregister("_tmp_particles_arrow")
            return self.compute_job_aggregate(job_id)

    def upsert_frame_particles(self, job_id: str, frame_index: int, rows: list[dict[str, Any]]) -> None:
        """Incremental per-frame particle commit for live inspection during long batches."""
        table = records_to_arrow_table(job_id, rows)
        with self._lock:
            self._conn.execute(
                "DELETE FROM particles WHERE job_id = ? AND frame_index = ?",
                [job_id, int(frame_index)],
            )
            if table.num_rows > 0:
                self._conn.register("_tmp_frame_particles", table)
                try:
                    col_list = ", ".join(name for name, _, _ in PARTICLE_COLUMNS)
                    self._conn.execute(
                        f"INSERT INTO particles ({col_list}) SELECT {col_list} FROM _tmp_frame_particles"
                    )
                finally:
                    self._conn.unregister("_tmp_frame_particles")

    def compute_job_aggregate(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT
                    COUNT(*)::INTEGER AS total_count,
                    SUM(CASE WHEN measurement_valid AND apparent_equivalent_diameter_um IS NOT NULL THEN 1 ELSE 0 END)::INTEGER AS sized_count,
                    QUANTILE_CONT(apparent_equivalent_diameter_um, 0.1) FILTER (WHERE measurement_valid AND apparent_equivalent_diameter_um IS NOT NULL) AS d10,
                    QUANTILE_CONT(apparent_equivalent_diameter_um, 0.5) FILTER (WHERE measurement_valid AND apparent_equivalent_diameter_um IS NOT NULL) AS d50,
                    QUANTILE_CONT(apparent_equivalent_diameter_um, 0.9) FILTER (WHERE measurement_valid AND apparent_equivalent_diameter_um IS NOT NULL) AS d90,
                    AVG(apparent_equivalent_diameter_um) FILTER (WHERE measurement_valid AND apparent_equivalent_diameter_um IS NOT NULL) AS mean_d,
                    SUM(POWER(apparent_equivalent_diameter_um, 3)) FILTER (WHERE measurement_valid AND apparent_equivalent_diameter_um IS NOT NULL)
                        / NULLIF(SUM(POWER(apparent_equivalent_diameter_um, 2)) FILTER (WHERE measurement_valid AND apparent_equivalent_diameter_um IS NOT NULL), 0.0) AS smd_d32
                FROM particles
                WHERE job_id = ? AND COALESCE(review_status, 'unreviewed') != 'deleted'
                """,
                [job_id],
            ).fetchone()
        return {
            "particle_count": int(row[0] or 0),
            "sized_particle_count": int(row[1] or 0),
            "d10_um": _to_float(row[2]),
            "d50_um": _to_float(row[3]),
            "d90_um": _to_float(row[4]),
            "mean_diameter_um": _to_float(row[5]),
            "smd_d32_um": _to_float(row[6]),
        }

    # ---------------------------------------------------- Analytical Queries --
    def query_particles(
        self,
        job_id: str,
        *,
        frame_index: int | None = None,
        valid_only: bool = False,
        include_deleted: bool = False,
        z_min_mm: float | None = None,
        z_max_mm: float | None = None,
        d_min_um: float | None = None,
        d_max_um: float | None = None,
        min_confidence: float | None = None,
        sort_by: str = "frame_index",
        sort_desc: bool = False,
        offset: int = 0,
        limit: int = 500,
    ) -> dict[str, Any]:
        where = ["job_id = ?"]
        params: list[Any] = [job_id]
        if not include_deleted:
            where.append("COALESCE(review_status, 'unreviewed') != 'deleted'")
        if frame_index is not None:
            where.append("frame_index = ?")
            params.append(int(frame_index))
        if valid_only:
            where.append("measurement_valid = TRUE")
        if z_min_mm is not None:
            where.append("reconstruction_z_mm >= ?")
            params.append(float(z_min_mm))
        if z_max_mm is not None:
            where.append("reconstruction_z_mm <= ?")
            params.append(float(z_max_mm))
        if d_min_um is not None:
            where.append("apparent_equivalent_diameter_um >= ?")
            params.append(float(d_min_um))
        if d_max_um is not None:
            where.append("apparent_equivalent_diameter_um <= ?")
            params.append(float(d_max_um))
        if min_confidence is not None:
            where.append("confidence >= ?")
            params.append(float(min_confidence))

        sort_col = sort_by if sort_by in ALLOWED_SORT_COLUMNS else "frame_index"
        direction = "DESC" if sort_desc else "ASC"
        where_sql = " AND ".join(where)

        with self._lock:
            total = int(
                self._conn.execute(f"SELECT COUNT(*) FROM particles WHERE {where_sql}", params).fetchone()[0]
            )
            cur = self._conn.execute(
                f"""
                SELECT * FROM particles
                WHERE {where_sql}
                ORDER BY {sort_col} {direction}, frame_index ASC, particle_id ASC
                LIMIT ? OFFSET ?
                """,
                [*params, int(limit), int(offset)],
            )
            rows = cur.fetchall()
            cols = [desc[0] for desc in cur.description]

        items = [self._decorate_particle_row(dict(zip(cols, r))) for r in rows]
        return {"total": total, "offset": int(offset), "limit": int(limit), "items": items}

    @staticmethod
    def _parse_edit_history(raw: Any) -> list[dict[str, Any]]:
        if not raw:
            return []
        try:
            parsed = json.loads(str(raw))
            return parsed if isinstance(parsed, list) else []
        except Exception:
            return []

    @classmethod
    def _decorate_particle_row(cls, row: dict[str, Any]) -> dict[str, Any]:
        hist = cls._parse_edit_history(row.get("edit_history_json"))
        row["has_undo"] = len(hist) > 0
        row["undo_depth"] = len(hist)
        if hist:
            first = hist[0]
            row["original_z_mm"] = _to_float(first.get("reconstruction_z_mm"))
            row["original_diameter_um"] = _to_float(first.get("apparent_equivalent_diameter_um"))
            row["original_valid"] = bool(first.get("measurement_valid", False))
        else:
            row["original_z_mm"] = None
            row["original_diameter_um"] = None
            row["original_valid"] = None
        return row

    def get_particle(self, job_id: str, frame_index: int, particle_id: int) -> dict[str, Any] | None:
        with self._lock:
            cur = self._conn.execute(
                "SELECT * FROM particles WHERE job_id = ? AND frame_index = ? AND particle_id = ?",
                [job_id, int(frame_index), int(particle_id)],
            )
            row = cur.fetchone()
            if row is None:
                return None
            cols = [desc[0] for desc in cur.description]
        return self._decorate_particle_row(dict(zip(cols, row)))

    def query_point_cloud(
        self,
        job_id: str,
        *,
        frame_start: int | None = None,
        frame_end: int | None = None,
        valid_only: bool = False,
        min_confidence: float | None = None,
        max_points: int = 100000,
    ) -> dict[str, Any]:
        where = [
            "job_id = ?",
            "reconstruction_z_mm IS NOT NULL",
            "COALESCE(review_status, 'unreviewed') != 'deleted'",
        ]
        params: list[Any] = [job_id]
        if frame_start is not None:
            where.append("frame_index >= ?")
            params.append(int(frame_start))
        if frame_end is not None:
            where.append("frame_index <= ?")
            params.append(int(frame_end))
        if valid_only:
            where.append("measurement_valid = TRUE")
        if min_confidence is not None:
            where.append("confidence >= ?")
            params.append(float(min_confidence))

        where_sql = " AND ".join(where)
        with self._lock:
            total = int(
                self._conn.execute(f"SELECT COUNT(*) FROM particles WHERE {where_sql}", params).fetchone()[0]
            )
            rows = self._conn.execute(
                f"""
                SELECT
                    COALESCE(centroid_x_um, detection_x_px * 5.0) AS x_um,
                    COALESCE(centroid_y_um, detection_row_px_from_top * 5.0) AS y_um,
                    reconstruction_z_mm,
                    apparent_equivalent_diameter_um,
                    confidence,
                    frame_index,
                    particle_id,
                    measurement_valid,
                    track_id,
                    COALESCE(review_status, 'unreviewed') AS review_status
                FROM particles
                WHERE {where_sql}
                ORDER BY frame_index ASC, particle_id ASC
                LIMIT ?
                """,
                [*params, int(max_points)],
            ).fetchall()

        return {
            "job_id": job_id,
            "total": total,
            "returned": len(rows),
            "x_um": [float(r[0]) for r in rows],
            "y_um": [float(r[1]) for r in rows],
            "z_mm": [float(r[2]) for r in rows],
            "diameter_um": [float(r[3]) if r[3] is not None else None for r in rows],
            "confidence": [float(r[4]) for r in rows],
            "frame_index": [int(r[5]) for r in rows],
            "particle_id": [int(r[6]) for r in rows],
            "measurement_valid": [bool(r[7]) for r in rows],
            "track_id": [int(r[8]) if r[8] is not None else None for r in rows],
            "review_status": [str(r[9]) for r in rows],
        }

    # ---------------------------------------- Review, Manual ROI & Tracking --
    def _refresh_frame_and_job_aggregates_locked(self, job_id: str, frame_index: int) -> dict[str, Any]:
        """Recompute both `frames` row metrics and `jobs` summary metrics inside `self._lock`."""
        frow = self._conn.execute(
            """
            SELECT
                COUNT(*)::INTEGER AS total_count,
                SUM(CASE WHEN measurement_valid AND apparent_equivalent_diameter_um IS NOT NULL THEN 1 ELSE 0 END)::INTEGER AS sized_count,
                QUANTILE_CONT(apparent_equivalent_diameter_um, 0.1) FILTER (WHERE measurement_valid AND apparent_equivalent_diameter_um IS NOT NULL) AS d10,
                QUANTILE_CONT(apparent_equivalent_diameter_um, 0.5) FILTER (WHERE measurement_valid AND apparent_equivalent_diameter_um IS NOT NULL) AS d50,
                QUANTILE_CONT(apparent_equivalent_diameter_um, 0.9) FILTER (WHERE measurement_valid AND apparent_equivalent_diameter_um IS NOT NULL) AS d90,
                AVG(apparent_equivalent_diameter_um) FILTER (WHERE measurement_valid AND apparent_equivalent_diameter_um IS NOT NULL) AS mean_d,
                MIN(reconstruction_z_mm) FILTER (WHERE reconstruction_z_mm IS NOT NULL) AS min_z,
                MAX(reconstruction_z_mm) FILTER (WHERE reconstruction_z_mm IS NOT NULL) AS max_z
            FROM particles
            WHERE job_id = ? AND frame_index = ? AND COALESCE(review_status, 'unreviewed') != 'deleted'
            """,
            [job_id, int(frame_index)],
        ).fetchone()
        self._conn.execute(
            """
            UPDATE frames SET
                particle_count = ?, sized_particle_count = ?,
                d10_um = ?, d50_um = ?, d90_um = ?,
                mean_diameter_um = ?, min_z_mm = ?, max_z_mm = ?
            WHERE job_id = ? AND frame_index = ?
            """,
            [
                int(frow[0] or 0),
                int(frow[1] or 0),
                _to_float(frow[2]),
                _to_float(frow[3]),
                _to_float(frow[4]),
                _to_float(frow[5]),
                _to_float(frow[6]),
                _to_float(frow[7]),
                job_id,
                int(frame_index),
            ],
        )
        agg = self.compute_job_aggregate(job_id)
        self._conn.execute(
            """
            UPDATE jobs SET
                particle_count = ?, sized_particle_count = ?,
                d10_um = ?, d50_um = ?, d90_um = ?,
                mean_diameter_um = ?, smd_d32_um = ?
            WHERE job_id = ?
            """,
            [
                agg["particle_count"], agg["sized_particle_count"],
                agg["d10_um"], agg["d50_um"], agg["d90_um"],
                agg["mean_diameter_um"], agg["smd_d32_um"], job_id,
            ],
        )
        return agg

    def sync_job_disk_artifacts(self, job_id: str, *, finalize: bool = False) -> dict[str, Any]:
        """Keep `particles.parquet` and `particle_measurements.csv` on disk aligned with live DuckDB state."""
        with self._lock:
            agg = self.compute_job_aggregate(job_id)
            job = self.get_job(job_id, include_detail=False)
            if job is None:
                return agg
            out_dir = Path(job["output_dir"])
            if not out_dir.is_dir() or (not finalize and job["status"] not in ("completed", "cancelled")):
                return agg
            frames = self.list_frames(job_id)
            rows = self.export_active_particles_rows(job_id)
            if finalize:
                actual_counts = Counter(row["frame_index"] for row in rows)
                if [f["frame_index"] for f in frames] != list(range(1, job["total_frames"] + 1)) or any(
                    actual_counts[frame["frame_index"]] != frame["particle_count"] for frame in frames
                ) or sum(f["particle_count"] for f in frames) != len(rows):
                    raise ValueError("帧清单与颗粒表不一致，无法完成任务")
            write_particles_parquet(out_dir / "particles.parquet", job_id, rows)
            csv_path = out_dir / "particle_measurements.csv"
            if finalize or csv_path.is_file():
                fieldnames = [c for c, _, _ in PARTICLE_COLUMNS if c != "edit_history_json"]
                if "focus_status_label" not in fieldnames:
                    idx_fs = fieldnames.index("focus_status") + 1 if "focus_status" in fieldnames else len(fieldnames)
                    fieldnames.insert(idx_fs, "focus_status_label")
                if csv_path.is_file():
                    with csv_path.open(encoding="utf-8-sig", newline="") as f:
                        reader = csv.DictReader(f)
                        fieldnames = list(dict.fromkeys([*(reader.fieldnames or ()), *fieldnames]))
                        old = {(r.get("frame_index"), r.get("particle_id")): r for r in reader}
                    csv_rows = [
                        {
                            **old.get((str(r["frame_index"]), str(r["particle_id"])), {}),
                            **r,
                            "focus_status_label": focus_status_label(r.get("focus_status")),
                        }
                        for r in rows
                    ]
                else:
                    csv_rows = [
                        {**r, "focus_status_label": focus_status_label(r.get("focus_status"))}
                        for r in rows
                    ]
                tmp = csv_path.with_suffix(".csv.tmp")
                with tmp.open("w", encoding="utf-8-sig", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
                    writer.writeheader()
                    writer.writerows(csv_rows)
                tmp.replace(csv_path)
            zs = [r["reconstruction_z_mm"] for r in rows if r["reconstruction_z_mm"] is not None]
            metrics = {**agg, "frames": len(frames), "min_z_mm": min(zs, default=None),
                       "max_z_mm": max(zs, default=None),
                       "refined_particle_count": sum(r["refinement_applied"] for r in rows)}
            for name in ("batch_summary", "hybrid_summary"):
                path = out_dir / f"{name}.json"
                if not finalize and not path.is_file():
                    continue
                data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
                if name == "batch_summary":
                    previous = {f.get("frame_index", i): f for i, f in enumerate(data.get("per_frame", []), 1)}
                    data["per_frame"] = [
                        {**previous.get(f["frame_index"], {}), **f, "output": f["frame_dir"]} for f in frames
                    ]
                data.update(metrics)
                tmp = path.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
                tmp.replace(path)
            return agg

    def _invalidate_tracks_locked(self, job_id: str) -> None:
        self._particle_revisions[job_id] = self._particle_revisions.get(job_id, 0) + 1
        if self._conn.execute("DELETE FROM tracks WHERE job_id = ? RETURNING track_id", [job_id]).fetchone():
            self._conn.execute("UPDATE particles SET track_id = NULL WHERE job_id = ?", [job_id])

    def particle_revision(self, job_id: str) -> int:
        with self._lock:
            return self._particle_revisions.get(job_id, 0)

    def set_particle_review(
        self,
        job_id: str,
        frame_index: int,
        particle_id: int,
        review_status: str,
        *,
        updates: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        allowed_upd = {
            "reconstruction_z_mm", "focus_peak_z_mm", "measurement_valid", "size_reason",
            "centroid_x_px", "centroid_y_px", "centroid_row_px_from_top", "centroid_x_um", "centroid_y_um",
            "image_area_px", "image_area_um2", "apparent_equivalent_diameter_um",
            "longest_diameter_um", "shortest_diameter_um", "circularity",
            "focus_score", "focus_prominence", "focus_status",
        }
        with self._lock:
            cur_row = self.get_particle(job_id, frame_index, particle_id)
            if cur_row is None:
                return None, self.compute_job_aggregate(job_id)

            hist = self._parse_edit_history(cur_row.get("edit_history_json"))
            filtered_updates = {k: v for k, v in (updates or {}).items() if k in allowed_upd}
            # Push a full snapshot before any measurement refinement OR deletion so the user can always Undo!
            if filtered_updates or (review_status == "deleted" and cur_row.get("review_status") != "deleted"):
                snap = {k: cur_row.get(k) for k in UNDO_TRACKED_FIELDS}
                snap["saved_at"] = utc_now_iso()
                snap["action"] = "refine" if filtered_updates else "delete"
                hist.append(snap)
                if len(hist) > 16:
                    hist = [hist[0], *hist[-15:]]

            sets = ["review_status = ?", "edit_history_json = ?"]
            vals: list[Any] = [review_status, json.dumps(hist, ensure_ascii=False) if hist else None]
            for k, v in filtered_updates.items():
                sets.append(f"{k} = ?")
                vals.append(v)
            vals.extend([job_id, int(frame_index), int(particle_id)])

            self._conn.execute(
                f"UPDATE particles SET {', '.join(sets)} WHERE job_id = ? AND frame_index = ? AND particle_id = ?",
                vals,
            )
            if filtered_updates or (review_status == "deleted") != (cur_row.get("review_status") == "deleted"):
                self._invalidate_tracks_locked(job_id)
            agg = self._refresh_frame_and_job_aggregates_locked(job_id, frame_index)
        self.sync_job_disk_artifacts(job_id)
        return self.get_particle(job_id, frame_index, particle_id), agg

    def undo_particle_edit(
        self,
        job_id: str,
        frame_index: int,
        particle_id: int,
        *,
        to_original: bool = False,
    ) -> tuple[dict[str, Any] | None, dict[str, Any], bool]:
        """Revert a particle to its previous snapshot (or original model output when `to_original=True`)."""
        with self._lock:
            cur_row = self.get_particle(job_id, frame_index, particle_id)
            if cur_row is None:
                return None, self.compute_job_aggregate(job_id), False
            hist = self._parse_edit_history(cur_row.get("edit_history_json"))
            if not hist:
                return cur_row, self.compute_job_aggregate(job_id), False

            if to_original:
                target_snap = hist[0]
                remaining: list[dict[str, Any]] = []
            else:
                target_snap = hist.pop()
                remaining = hist

            sets = ["edit_history_json = ?"]
            vals: list[Any] = [json.dumps(remaining, ensure_ascii=False) if remaining else None]
            for col in UNDO_TRACKED_FIELDS:
                if col in target_snap:
                    sets.append(f"{col} = ?")
                    vals.append(target_snap[col])
            vals.extend([job_id, int(frame_index), int(particle_id)])

            self._conn.execute(
                f"UPDATE particles SET {', '.join(sets)} WHERE job_id = ? AND frame_index = ? AND particle_id = ?",
                vals,
            )
            self._invalidate_tracks_locked(job_id)
            agg = self._refresh_frame_and_job_aggregates_locked(job_id, frame_index)
        self.sync_job_disk_artifacts(job_id)
        return self.get_particle(job_id, frame_index, particle_id), agg, True

    def insert_manual_particle(self, job_id: str, frame_index: int, record: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT COALESCE(MAX(particle_id), 0) FROM particles WHERE job_id = ? AND frame_index = ?",
                [job_id, int(frame_index)],
            ).fetchall()
            new_pid = int(rows[0][0] or 0) + 1
            rec = dict(record)
            rec["frame_index"] = int(frame_index)
            rec["particle_id"] = new_pid
            rec.setdefault("review_status", "confirmed")
            norm = normalize_particle_row(job_id, rec)
            col_names = [name for name, _, _ in PARTICLE_COLUMNS]
            placeholders = ", ".join("?" for _ in col_names)
            self._conn.execute(
                f"INSERT INTO particles ({', '.join(col_names)}) VALUES ({placeholders})",
                [norm[c] for c in col_names],
            )
            self._invalidate_tracks_locked(job_id)
            agg = self._refresh_frame_and_job_aggregates_locked(job_id, frame_index)
        self.sync_job_disk_artifacts(job_id)
        inserted = self.get_particle(job_id, frame_index, new_pid)
        return inserted, agg  # type: ignore[return-value]

    def save_job_tracks(
        self,
        job_id: str,
        fps_hz: float,
        tracks: list[dict[str, Any]],
        assignment: dict[tuple[int, int], int],
        *,
        particle_revision: int,
    ) -> bool:
        with self.transaction():
            if self.get_job(job_id, include_detail=False) is None or self.particle_revision(job_id) != particle_revision:
                return False
            self._conn.execute("DELETE FROM tracks WHERE job_id = ?", [job_id])
            self._conn.execute("UPDATE particles SET track_id = NULL WHERE job_id = ?", [job_id])
            for (fidx, pid), tid in assignment.items():
                self._conn.execute(
                    "UPDATE particles SET track_id = ? WHERE job_id = ? AND frame_index = ? AND particle_id = ?",
                    [int(tid), job_id, int(fidx), int(pid)],
                )
            for tr in tracks:
                self._conn.execute(
                    """
                    INSERT INTO tracks (
                        job_id, track_id, frame_start, frame_end, frame_count, fps_hz,
                        mean_speed_mm_s, max_speed_mm_s, mean_vx_mm_s, mean_vy_mm_s, mean_vz_mm_s,
                        start_diam_um, end_diam_um, mean_diam_um, delta_diam_um, diam_rate_um_per_ms,
                        total_disp_mm, points_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        job_id,
                        int(tr["track_id"]),
                        int(tr["frame_start"]),
                        int(tr["frame_end"]),
                        int(tr["frame_count"]),
                        float(fps_hz),
                        float(tr["mean_speed_mm_s"]),
                        float(tr["max_speed_mm_s"]),
                        float(tr["mean_vx_mm_s"]),
                        float(tr["mean_vy_mm_s"]),
                        float(tr["mean_vz_mm_s"]),
                        _to_float(tr.get("start_diam_um")),
                        _to_float(tr.get("end_diam_um")),
                        _to_float(tr.get("mean_diam_um")),
                        _to_float(tr.get("delta_diam_um")),
                        _to_float(tr.get("diam_rate_um_per_ms")),
                        float(tr["total_disp_mm"]),
                        json.dumps(tr["points"], ensure_ascii=False),
                    ],
                )

        self.sync_job_disk_artifacts(job_id)
        return True

    def list_job_tracks(self, job_id: str) -> tuple[float | None, list[dict[str, Any]]]:
        with self._lock:
            cur = self._conn.execute(
                "SELECT * FROM tracks WHERE job_id = ? ORDER BY frame_count DESC, track_id ASC",
                [job_id],
            )
            rows = cur.fetchall()
            cols = [desc[0] for desc in cur.description]
        if not rows:
            return None, []
        out = []
        fps_hz = None
        for r in rows:
            d = dict(zip(cols, r))
            fps_hz = d.pop("fps_hz", fps_hz)
            d["points"] = json.loads(d.pop("points_json", "[]") or "[]")
            d.pop("job_id", None)
            out.append(d)
        return fps_hz, out

    def export_active_particles_rows(self, job_id: str) -> list[dict[str, Any]]:
        with self._lock:
            cur = self._conn.execute(
                """
                SELECT * FROM particles
                WHERE job_id = ? AND COALESCE(review_status, 'unreviewed') != 'deleted'
                ORDER BY frame_index ASC, particle_id ASC
                """,
                [job_id],
            )
            rows = cur.fetchall()
            cols = [desc[0] for desc in cur.description]
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(zip(cols, r))
            d.pop("edit_history_json", None)
            out.append(d)
        return out

    # ------------------------------------------------------------ Batch Suites --
    def create_suite(
        self,
        *,
        suite_id: str,
        name: str,
        root_dir: str,
        storage_profile: str,
        config: dict[str, Any],
        job_ids: list[str],
        segments: list[dict[str, Any]],
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO suites (
                    suite_id, name, root_dir, created_at, storage_profile,
                    config_json, job_ids_json, segments_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    suite_id,
                    name,
                    root_dir,
                    now,
                    storage_profile,
                    json.dumps(config, ensure_ascii=False),
                    json.dumps(job_ids, ensure_ascii=False),
                    json.dumps(segments, ensure_ascii=False),
                ],
            )
        return self.get_suite(suite_id)  # type: ignore[return-value]

    def _row_to_suite(self, cols: list[str], row: tuple[Any, ...]) -> dict[str, Any]:
        d = dict(zip(cols, row))
        d["config"] = json.loads(d.pop("config_json", "{}") or "{}")
        d["job_ids"] = json.loads(d.pop("job_ids_json", "[]") or "[]")
        d["segments"] = json.loads(d.pop("segments_json", "[]") or "[]")
        return d

    def get_suite(self, suite_id: str) -> dict[str, Any] | None:
        with self._lock:
            cur = self._conn.execute("SELECT * FROM suites WHERE suite_id = ?", [suite_id])
            row = cur.fetchone()
            if row is None:
                return None
            cols = [desc[0] for desc in cur.description]
        return self._row_to_suite(cols, row)

    def list_suites(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            cur = self._conn.execute(
                "SELECT * FROM suites ORDER BY created_at DESC LIMIT ?",
                [int(limit)],
            )
            rows = cur.fetchall()
            cols = [desc[0] for desc in cur.description]
        return [self._row_to_suite(cols, r) for r in rows]

    def delete_suite(self, suite_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("SELECT 1 FROM suites WHERE suite_id = ?", [suite_id])
            if cur.fetchone() is None:
                return False
            self._conn.execute("DELETE FROM suites WHERE suite_id = ?", [suite_id])
            return True

    def compare_batches(
        self,
        job_ids: list[str],
        *,
        bin_count: int = 24,
        d_min_um: float | None = None,
        d_max_um: float | None = None,
        z_min_mm: float | None = None,
        z_max_mm: float | None = None,
        min_confidence: float | None = None,
        valid_only: bool = True,
    ) -> dict[str, Any]:
        # Gather raw diameter arrays per batch with unified bin edges for apples-to-apples N-PDF / V-PDF plots.
        per_job_data: list[tuple[dict[str, Any], np.ndarray, np.ndarray, int]] = []
        global_min = float("inf")
        global_max = float("-inf")

        for jid in job_ids:
            job = self.get_job(jid, include_detail=False)
            if job is None:
                continue
            where = ["job_id = ?", "COALESCE(review_status, 'unreviewed') != 'deleted'"]
            params: list[Any] = [jid]
            if z_min_mm is not None:
                where.append("reconstruction_z_mm >= ?")
                params.append(float(z_min_mm))
            if z_max_mm is not None:
                where.append("reconstruction_z_mm <= ?")
                params.append(float(z_max_mm))
            if min_confidence is not None:
                where.append("confidence >= ?")
                params.append(float(min_confidence))
            where_sql = " AND ".join(where)

            with self._lock:
                total_p = int(
                    self._conn.execute(f"SELECT COUNT(*) FROM particles WHERE {where_sql}", params).fetchone()[0]
                )
                d_where = list(where)
                d_params = list(params)
                if valid_only:
                    d_where.append("measurement_valid = TRUE")
                d_where.append("apparent_equivalent_diameter_um IS NOT NULL")
                if d_min_um is not None:
                    d_where.append("apparent_equivalent_diameter_um >= ?")
                    d_params.append(float(d_min_um))
                if d_max_um is not None:
                    d_where.append("apparent_equivalent_diameter_um <= ?")
                    d_params.append(float(d_max_um))
                rows = self._conn.execute(
                    f"""
                    SELECT apparent_equivalent_diameter_um, reconstruction_z_mm
                    FROM particles
                    WHERE {' AND '.join(d_where)}
                    """,
                    d_params,
                ).fetchall()

            diams = np.array([float(r[0]) for r in rows], dtype=np.float64) if rows else np.empty(0, dtype=np.float64)
            zs = np.array([float(r[1]) for r in rows if r[1] is not None], dtype=np.float64) if rows else np.empty(0, dtype=np.float64)
            if diams.size > 0:
                global_min = min(global_min, float(diams.min()))
                global_max = max(global_max, float(diams.max()))
            per_job_data.append((job, diams, zs, total_p))

        lo = float(d_min_um) if d_min_um is not None else (0.0 if not math.isfinite(global_min) else max(0.0, math.floor(global_min)))
        hi = float(d_max_um) if d_max_um is not None else (200.0 if not math.isfinite(global_max) else math.ceil(global_max + 1e-6))
        if hi <= lo:
            hi = lo + 10.0

        edges = np.linspace(lo, hi, int(bin_count) + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        widths = np.diff(edges)

        batches = []
        for job, diams, zs, total_p in per_job_data:
            if diams.size > 0:
                q10, q50, q90 = np.quantile(diams, (0.1, 0.5, 0.9)).tolist()
                mean_d = float(np.mean(diams))
                std_d = float(np.std(diams))
                d2 = float(np.sum(diams ** 2))
                d3 = float(np.sum(diams ** 3))
                smd = float(d3 / d2) if d2 > 0 else None

                counts_arr, _ = np.histogram(diams, bins=edges)
                n_total = float(counts_arr.sum())
                n_pdf = (counts_arr / (n_total * widths)).tolist() if n_total > 0 else [0.0] * len(centers)

                vol_weights = diams ** 3
                vol_hist, _ = np.histogram(diams, bins=edges, weights=vol_weights)
                v_total = float(vol_hist.sum())
                v_pdf = (vol_hist / (v_total * widths)).tolist() if v_total > 0 else [0.0] * len(centers)
                counts = [int(c) for c in counts_arr]
            else:
                q10 = q50 = q90 = mean_d = std_d = smd = None
                counts = [0] * len(centers)
                n_pdf = [0.0] * len(centers)
                v_pdf = [0.0] * len(centers)

            batches.append(
                {
                    "job_id": job["job_id"],
                    "name": job["name"],
                    "pipeline": job["pipeline"],
                    "optics": job["optics"],
                    "focus_mode": job["focus_mode"],
                    "total_particles": total_p,
                    "sized_particles": int(diams.size),
                    "d10_um": q10,
                    "d50_um": q50,
                    "d90_um": q90,
                    "mean_um": mean_d,
                    "std_um": std_d,
                    "smd_d32_um": smd,
                    "min_z_mm": float(zs.min()) if zs.size > 0 else None,
                    "max_z_mm": float(zs.max()) if zs.size > 0 else None,
                    "mean_z_mm": float(zs.mean()) if zs.size > 0 else None,
                    "counts": counts,
                    "n_pdf": n_pdf,
                    "v_pdf": v_pdf,
                }
            )

        return {
            "bin_edges_um": edges.tolist(),
            "bin_centers_um": centers.tolist(),
            "batches": batches,
        }
