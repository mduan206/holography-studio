"""Paired LP-SRV test on Mg_CF3_30 using the same active model and calibration in both runs."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys
import time

from fastapi.testclient import TestClient
import pyarrow.parquet as pq

STUDIO_ROOT = Path(__file__).resolve().parents[2]
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from backend.app import create_app

MG_CF3_DIR = Path(r"E:\Lab_data\1118_sszn_S8_125\Mg_CF3_30")
CF3_CALIB = Path(r"E:\Proc_data\标定结果文件夹\CF3\run_001\lens_calibration.json")
MG_CF3_12_IMAGES = [str(MG_CF3_DIR / f"Mg_CF3_30_{i:04d}.bmp") for i in range(450, 462)]


def _wait_for_job(client: TestClient, job_id: str, timeout_s: float = 180.0) -> dict:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        r = client.get(f"/api/jobs/{job_id}")
        assert r.status_code == 200
        d = r.json()
        if d["status"] in ("completed", "cancelled", "failed"):
            return d
        time.sleep(0.25)
    raise TimeoutError(f"Job {job_id} timed out")


def test_algo003_studio_mg_cf3_30_e2e(tmp_path: Path):
    from hybrid_release import ASSETS

    weight, expected_sha = ASSETS["ortho_dual_pga"]
    assert hashlib.sha256(weight.read_bytes()).hexdigest() == expected_sha
    app = create_app(data_dir=tmp_path / "studio_data", telemetry_interval_s=0.5)

    with TestClient(app) as client:
        results = {}
        for enabled in (False, True):
            response = client.post(
                "/api/jobs",
                json={
                    "name": f"Mg_CF3_30 ortho_dual_pga LP-SRV {enabled}",
                    "pipeline": "ortho_dual_pga",
                    "optics": "CF3",
                    "lens_calibration": str(CF3_CALIB),
                    "images": MG_CF3_12_IMAGES,
                    "physical_focus": {"mode": "learned"},
                    "large_particle_soot_review": enabled,
                },
            )
            assert response.status_code == 201, response.text
            job = _wait_for_job(client, response.json()["job_id"])
            assert job["status"] == "completed", job["error_message"]
            assert job["completed_frames"] == 12
            results[enabled] = job

        base, job = results[False], results[True]
        assert abs(job["d50_um"] / base["d50_um"] - 1) <= .05
        assert job["smd_d32_um"] <= .75 * base["smd_d32_um"]
        expected_cols = {
            "large_review_triggered", "large_review_status", "soot_score",
            "local_contrast_norm", "outer_dark_frac_global", "scale_inflation_ratio",
            "axial_tenengrad_prominence",
        }
        tables = {}
        for key, run in results.items():
            with Path(run["artifacts"]["particles_csv"]).open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            table = pq.read_table(run["artifacts"]["particles_parquet"])
            assert expected_cols <= set(rows[0]) and expected_cols <= set(table.column_names)
            assert table.num_rows == len(rows) == run["particle_count"]
            tables[key] = rows

        largest = {
            key: max(float(row["apparent_equivalent_diameter_um"]) for row in rows
                     if row["measurement_valid"].lower() in ("true", "1"))
            for key, rows in tables.items()
        }
        assert largest[True] < largest[False]
        rejects = [row for row in tables[True] if (row["size_reason"] or "").startswith("soot_rejected_")]
        assert rejects
        frame_index = int(rejects[0]["frame_index"])
        r_frame = client.get(f"/api/jobs/{job['job_id']}/particles", params={"frame_index": frame_index, "limit": 600})
        assert r_frame.status_code == 200
        rejected = next(row for row in r_frame.json()["items"] if row["particle_id"] == int(rejects[0]["particle_id"]))
        assert rejected["soot_score"] is not None and rejected["large_review_triggered"]
        print(
            f"Mg_CF3_30 ortho_dual_pga paired LP-SRV: D50 {base['d50_um']:.2f} → {job['d50_um']:.2f} μm, "
            f"D32 {base['smd_d32_um']:.2f} → {job['smd_d32_um']:.2f} μm, rejects={len(rejects)}"
        )
