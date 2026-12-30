"""Phase 2 (SW-02) full backend acceptance & numerical parity test suite.

Covers:
1. Health, capabilities, sequence scanner, WebSocket telemetry.
2. End-to-end 12-frame MgCF4 (`learned`) batch via FastAPI single-GPU scheduler
   + strict numerical parity against frozen SW-00 reference CSV (`valid_mismatch == 0`).
3. Dual storage verification: DuckDB + Parquet + legacy CSV/JSON/ALL_FOCUS parity.
4. Panel 1: Millisecond on-demand GPU z-slice streaming latency (< 80 ms target).
5. Panel 2: Explainable diagnostics (`alpha_pod`, `alpha_static`, `focus_attn`).
6. Panel 3: 3D point-cloud endpoint.
7. Panel 4: Single-particle axial focus curve + raw-vs-focused ROI comparison.
8. Panel 5: Warm-cache second job + multi-batch N-PDF / V-PDF / SMD comparison + exports.
9. Job lifecycle: cancel mid-batch + crash-safe checkpoint resume.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

from fastapi.testclient import TestClient
import pyarrow.parquet as pq
import pytest

STUDIO_ROOT = Path(__file__).resolve().parents[2]
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from backend.app import create_app
from backend.config import SUPPORTED_PIPELINES
from benchmarks.sw00_baseline.sw00_verify_regression import verify_csv

MGCF4_DIR = Path(r"E:\Lab_data\1104_千眼狼_s15_neo25\1104-5-MgCF4")
MGCF4_CALIB = Path(r"E:\Proc_data\标定结果文件夹\CF4\run_002\lens_calibration.json")
MGCF4_MASK_REF = MGCF4_DIR / "MgCF4-1400.tiff"
MGCF4_12_IMAGES = [str(MGCF4_DIR / f"MgCF4-{i}.tiff") for i in range(1735, 1747)]


def _wait_for_job(client: TestClient, job_id: str, timeout_s: float = 180.0) -> dict:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        resp = client.get(f"/api/jobs/{job_id}")
        assert resp.status_code == 200
        data = resp.json()
        if data["status"] in ("completed", "cancelled", "failed"):
            return data
        time.sleep(0.25)
    raise TimeoutError(f"Job {job_id} did not finish within {timeout_s}s")


@pytest.mark.skipif("holoresnet_v4_dual_pga" not in SUPPORTED_PIPELINES,
                    reason="SW-00 parity needs the historical v4 Dual-PGA backend and weights")
def test_phase2_full_acceptance(tmp_path: Path):
    data_dir = tmp_path / "studio_data"
    app = create_app(data_dir=data_dir, telemetry_interval_s=0.5)

    with TestClient(app) as client:
        # 1. Health, capabilities, telemetry & sequence scan
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["gpu_available"] is True

        r_cap = client.get("/api/system/capabilities")
        assert r_cap.status_code == 200
        assert "holoresnet_v4_dual_pga" in r_cap.json()["pipelines"]

        r_scan = client.post(
            "/api/files/scan-sequence",
            json={
                "directory": str(MGCF4_DIR),
                "pattern": "MgCF4-*.tiff",
                "sort_by": "natural",
                "start_index": 0,
                "limit": 20,
            },
        )
        assert r_scan.status_code == 200
        scan = r_scan.json()
        assert scan["returned"] == 20
        assert scan["first_image_shape"] == [1024, 1280]

        # 2. WebSocket telemetry handshake & ping/pong
        with client.websocket_connect("/ws/telemetry") as ws:
            first_msg = json.loads(ws.receive_text())
            assert first_msg["type"] == "telemetry"
            assert first_msg["data"]["gpu_available"] is True
            ws.send_text("ping")
            # May receive periodic telemetry before pong; read until pong
            got_pong = False
            for _ in range(5):
                m = json.loads(ws.receive_text())
                if m.get("type") == "pong":
                    got_pong = True
                    break
            assert got_pong

        # 3. End-to-end 12-frame MgCF4 (`learned`) job via FastAPI
        t0 = time.perf_counter()
        r_create = client.post(
            "/api/jobs",
            json={
                "name": "MgCF4_12f_learned_phase2_verify",
                "pipeline": "holoresnet_v4_dual_pga",
                "optics": "CF4",
                "lens_calibration": str(MGCF4_CALIB),
                "images": MGCF4_12_IMAGES,
                "substrate_mode": "auto",
                "mask_reference": str(MGCF4_MASK_REF),
                "physical_focus": {"mode": "learned"},
                "save_diagnostics": True,
                "high_fidelity_sizing": False,
                "large_particle_soot_review": False,
                "tags": ["phase2", "mgcf4"],
            },
        )
        assert r_create.status_code == 201, r_create.text
        job1_id = r_create.json()["job_id"]

        job1 = _wait_for_job(client, job1_id, timeout_s=180.0)
        wall_12f = time.perf_counter() - t0
        assert job1["status"] == "completed", f"Job failed: {job1.get('error_message')}"
        assert job1["completed_frames"] == 12
        assert job1["particle_count"] == 4104
        assert job1["sized_particle_count"] == 1436
        assert job1["smd_d32_um"] is not None and job1["smd_d32_um"] > 0

        # Strict SW-00 numerical parity regression gate!
        csv_path = Path(job1["artifacts"]["particles_csv"])
        parquet_path = Path(job1["artifacts"]["particles_parquet"])
        assert csv_path.is_file()
        assert parquet_path.is_file()
        assert verify_csv("mgcf4_12f_learned", csv_path, z_tol_mm=1e-4, d_tol_um=1e-3) == 0

        # Verify Parquet & DuckDB parity against CSV
        pq_table = pq.read_table(parquet_path)
        assert pq_table.num_rows == 4104

        r_parts = client.get(f"/api/jobs/{job1_id}/particles", params={"valid_only": True, "limit": 50})
        assert r_parts.status_code == 200
        assert r_parts.json()["total"] == 1436

        # 4. Panel 1: Millisecond on-demand GPU z-slice streaming
        # First call warms GPU spectrum cache for frame 1
        r_warm = client.get(
            f"/api/jobs/{job1_id}/frames/1/z-slice",
            params={"z_mm": 20.0, "fmt": "raw_u8"},
        )
        assert r_warm.status_code == 200
        assert len(r_warm.content) == 1024 * 1280

        z_latencies_ms = []
        for z_val in (12.0, 15.5, 18.0, 21.25, 24.0, 27.5, 30.0, 33.0, 36.5, 40.0):
            ts = time.perf_counter()
            rz = client.get(
                f"/api/jobs/{job1_id}/frames/1/z-slice",
                params={"z_mm": z_val, "fmt": "jpeg"},
            )
            dt_ms = (time.perf_counter() - ts) * 1000.0
            assert rz.status_code == 200
            assert rz.headers["content-type"] == "image/jpeg"
            z_latencies_ms.append(dt_ms)
        avg_z_ms = sum(z_latencies_ms) / len(z_latencies_ms)
        max_z_ms = max(z_latencies_ms)
        print(f"\n[Panel 1 z-slice] warm avg={avg_z_ms:.2f} ms, max={max_z_ms:.2f} ms (target < 80 ms)")
        assert avg_z_ms < 80.0, f"z-slice avg latency {avg_z_ms:.2f} ms exceeded 80 ms target"

        # 5. Panel 2: Explainable diagnostics maps (alpha_pod, alpha_static, focus_attn)
        r_frames = client.get(f"/api/jobs/{job1_id}/frames")
        assert r_frames.status_code == 200
        frames = r_frames.json()
        assert len(frames) == 12
        assert frames[0]["has_all_focus"] is True
        assert frames[0]["has_diagnostics"] is True
        assert set(frames[0]["available_diagnostics"]) >= {"alpha_pod", "alpha_static", "focus_attn"}

        for mname in ("alpha_pod", "alpha_static", "focus_attn"):
            rm = client.get(
                f"/api/jobs/{job1_id}/frames/1/diagnostics/{mname}",
                params={"fmt": "png", "colormap": "inferno", "full_res": True},
            )
            assert rm.status_code == 200
            assert rm.headers["x-image-width"] == "1280"
            assert rm.headers["x-image-height"] == "1024"
            assert float(rm.headers["x-mean"]) >= 0.0

        # 6. Panel 3: 3D point cloud
        r_pc = client.get(f"/api/jobs/{job1_id}/point-cloud", params={"valid_only": True})
        assert r_pc.status_code == 200
        pc = r_pc.json()
        assert pc["total"] == 1436
        assert len(pc["x_um"]) == 1436
        assert len(pc["z_mm"]) == 1436

        # 7. Panel 4: Single-particle axial focus curve + raw-vs-focused ROI
        first_valid = r_parts.json()["items"][0]
        r_fc = client.get(
            f"/api/jobs/{job1_id}/frames/{first_valid['frame_index']}/particles/{first_valid['particle_id']}/focus-curve",
            params={"span_mm": 6.0, "step_mm": 0.25},
        )
        assert r_fc.status_code == 200, r_fc.text
        fc = r_fc.json()
        assert len(fc["z_mm"]) >= 40
        assert len(fc["focus_score"]) == len(fc["z_mm"])
        assert len(fc["tenengrad_score"]) == len(fc["z_mm"])
        assert len(fc["roi_raw_base64_png"]) > 100
        assert len(fc["roi_focused_base64_png"]) > 100
        print(f"[Panel 4 focus-curve] {len(fc['z_mm'])} planes computed in {fc['compute_ms']:.2f} ms")

        # 8. Panel 5 + Warm Model Cache verification (second job in `particles` mode on same 12 frames)
        t_warm_start = time.perf_counter()
        r_create2 = client.post(
            "/api/jobs",
            json={
                "name": "MgCF4_12f_particles_warm_verify",
                "pipeline": "holoresnet_v4_dual_pga",
                "optics": "CF4",
                "lens_calibration": str(MGCF4_CALIB),
                "images": MGCF4_12_IMAGES,
                "substrate_mode": "auto",
                "mask_reference": str(MGCF4_MASK_REF),
                "physical_focus": {"mode": "particles"},
                "save_diagnostics": False,
                "complex_physical_focus": False,
                "morph_contour_sizing": False,
                "large_particle_soot_review": False,
            },
        )
        assert r_create2.status_code == 201
        job2_id = r_create2.json()["job_id"]
        job2 = _wait_for_job(client, job2_id, timeout_s=180.0)
        wall_12f_particles = time.perf_counter() - t_warm_start
        assert job2["status"] == "completed", f"Job2 failed: {job2.get('error_message')}"
        assert job2["particle_count"] == 4160
        assert job2["sized_particle_count"] == 756
        assert verify_csv("mgcf4_12f_particles", Path(job2["artifacts"]["particles_csv"]), z_tol_mm=1e-4, d_tol_um=1e-3) == 0

        # Multi-batch comparison
        r_cmp = client.post(
            "/api/analytics/compare",
            json={"job_ids": [job1_id, job2_id], "bin_count": 20, "valid_only": True},
        )
        assert r_cmp.status_code == 200
        cmp_data = r_cmp.json()
        assert len(cmp_data["batches"]) == 2
        assert len(cmp_data["bin_centers_um"]) == 20
        assert cmp_data["batches"][0]["smd_d32_um"] > 0
        assert cmp_data["batches"][1]["smd_d32_um"] > 0

        # Export endpoints
        for art in ("csv", "parquet", "batch_summary", "hybrid_summary", "run_manifest"):
            rexp = client.get(f"/api/jobs/{job1_id}/export/{art}")
            assert rexp.status_code == 200, f"Export {art} failed: {rexp.status_code}"
            assert len(rexp.content) > 50

        # Static frame image endpoints (raw TIFF->PNG, ALL_FOCUS, particles)
        for kind in ("raw", "all_focus", "all_focus_clean", "particles"):
            rimg = client.get(f"/api/jobs/{job1_id}/frames/1/image", params={"kind": kind})
            assert rimg.status_code == 200, f"Frame image {kind} failed"
            assert rimg.content[:8] == b"\x89PNG\r\n\x1a\n"

        # 9. Cancel mid-batch & Checkpoint Resume verification (6 frames)
        r_create3 = client.post(
            "/api/jobs",
            json={
                "name": "MgCF4_6f_resume_verify",
                "pipeline": "holoresnet_v4_dual_pga",
                "optics": "CF4",
                "lens_calibration": str(MGCF4_CALIB),
                "images": MGCF4_12_IMAGES[:6],
                "temporal_context": MGCF4_12_IMAGES,
                "substrate_mode": "auto",
                "mask_reference": str(MGCF4_MASK_REF),
                "physical_focus": {"mode": "learned"},
                "save_diagnostics": False,
            },
        )
        assert r_create3.status_code == 201
        job3_id = r_create3.json()["job_id"]

        # Wait until at least 2 frames are saved, then cancel
        deadline = time.perf_counter() + 60.0
        while time.perf_counter() < deadline:
            cur = client.get(f"/api/jobs/{job3_id}").json()
            if cur["completed_frames"] >= 2 or cur["status"] == "completed":
                break
            time.sleep(0.2)

        r_cancel = client.post(f"/api/jobs/{job3_id}/cancel")
        assert r_cancel.status_code == 200
        job3_cancelled = _wait_for_job(client, job3_id, timeout_s=60.0)
        print(
            f"[Checkpoint Resume] after cancel: status={job3_cancelled['status']}, "
            f"completed_frames={job3_cancelled['completed_frames']}/6"
        )

        if job3_cancelled["status"] == "cancelled":
            r_res = client.post(f"/api/jobs/{job3_id}/resume")
            assert r_res.status_code == 200
            job3_final = _wait_for_job(client, job3_id, timeout_s=120.0)
            assert job3_final["status"] == "completed", f"Resume failed: {job3_final.get('error_message')}"
            assert job3_final["completed_frames"] == 6
            assert len(client.get(f"/api/jobs/{job3_id}/frames").json()) == 6
            pq3 = pq.read_table(Path(job3_final["artifacts"]["particles_parquet"]))
            assert pq3.num_rows == job3_final["particle_count"]
            assert job3_final["particle_count"] > 1500

        print(
            f"\n=== PHASE 2 ACCEPTANCE SUMMARY ===\n"
            f"  Job 1 (12f learned, cold->warm): {wall_12f:.2f}s ({wall_12f/12:.3f}s/f) | 4104p / 1436s | PARITY PASS\n"
            f"  Job 2 (12f particles, warm):     {wall_12f_particles:.2f}s ({wall_12f_particles/12:.3f}s/f) | 4160p / 756s | PARITY PASS\n"
            f"  Panel 1 z-slice (1280x1024):     avg {avg_z_ms:.2f}ms / max {max_z_ms:.2f}ms\n"
            f"  Panel 4 focus-curve (49 planes): {fc['compute_ms']:.2f}ms\n"
        )
