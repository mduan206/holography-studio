import base64
import csv
import io
import json
from types import SimpleNamespace
import time
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from backend.app import create_app
from backend import batch_suite
from backend.tracking import compute_3d_tracks, source_frame_ticks


def test_batch_validation_is_atomic_and_identity_includes_parameters(tmp_path):
    src = tmp_path / "sequence"
    src.mkdir()
    image = src / "CF4-0001.tiff"
    Image.new("L", (16, 16)).save(image)
    app = create_app(tmp_path / "db")
    # The worker is intentionally stopped. This isolates submission and queue state.
    client = TestClient(app)
    segment = {"segment_id": "a", "condition": "CF4", "segment_name": "a", "optics": "CF4",
               "directory": str(src), "images": [str(image)]}
    req = {"root_dir": str(src), "segments": [segment], "pipelines": ["planb_selective_sup"]}
    invalid = {**segment, "segment_id": "b", "images": [str(src / "missing.tiff")]}
    assert client.post("/api/batch-suite/submit", json={**req, "segments": [segment, invalid]}).status_code == 400
    assert client.get("/api/jobs").json() == []
    assert client.get("/api/batch-suite").json() == []
    assert client.post("/api/batch-suite/submit", json={**req, "pipelines": ["unknown"]}).status_code == 422

    first = client.post("/api/batch-suite/submit", json=req)
    assert first.status_code == 201, first.text
    job = first.json()["jobs"][0]
    job_id = job["job_id"]
    storage = app.state.storage
    out = Path(job["output_dir"])
    frame_dir = out / "frames" / "00001_CF4-0001"
    frame_dir.mkdir(parents=True)
    storage.record_inference_frame({"job_id": job_id, "frame_index": 1, "source_image": str(image),
                                    "frame_name": image.name, "frame_dir": str(frame_dir), "particle_count": 0}, [])
    storage.sync_job_disk_artifacts(job_id, finalize=True)
    storage.update_job(job_id, status="completed", completed_frames=1)
    assert client.post("/api/batch-suite/submit", json=req).json()["reused_jobs"] == 1
    changed = client.post("/api/batch-suite/submit", json={**req, "focus_mode": "particles"})
    assert changed.status_code == 201, changed.text
    assert changed.json()["reused_jobs"] == 0
    Image.new("L", (16, 16), 66).save(image)
    assert client.post("/api/batch-suite/submit", json=req).json()["reused_jobs"] == 0
    storage.close()


def test_compaction_keeps_png_on_failed_conversion(tmp_path, monkeypatch):
    png = tmp_path / "ALL_FOCUS_clean.png"
    Image.new("L", (16, 16)).save(png)
    monkeypatch.setattr(batch_suite, "_convert_png_to_jpeg", lambda *args, **kwargs: False)
    assert batch_suite.apply_storage_profile_to_frame(tmp_path, "compact") == 0
    assert png.is_file()
    assert not (tmp_path / ".compacted").exists()


def test_tracking_time_uses_original_frame_numbers():
    ticks = source_frame_ticks(["clip/camera0100.tiff", "clip/camera0103.tiff"])
    points = [{"frame_index": i, "particle_id": 1, "centroid_x_um": 30 * (i - 1),
               "centroid_y_um": 0, "reconstruction_z_mm": 10} for i in (1, 2)]
    tracks, _ = compute_3d_tracks(points, frame_ticks=ticks, fps_hz=10000)
    assert tracks[0]["points"][1]["t_ms"] == pytest.approx(0.3)
    assert tracks[0]["points"][1]["vx_mm_s"] == pytest.approx(100)
    assert not source_frame_ticks(["clip/camera0100.tiff", "other/camera0103.tiff"])


def test_png_export_stores_print_resolution(tmp_path, monkeypatch):
    from backend import app as app_module

    app = create_app(tmp_path / "db")
    dest = tmp_path / "chart.png"
    monkeypatch.setattr(app_module.subprocess, "run", lambda *a, **k: SimpleNamespace(
        returncode=0, stdout=json.dumps({"path": str(dest)}),
    ))
    img = io.BytesIO()
    Image.new("RGB", (16, 8), "white").save(img, format="PNG")
    response = TestClient(app).post("/api/files/save-content-dialog", json={
        "default_filename": dest.name, "file_ext": "png", "png_dpi": 300,
        "content_base64": base64.b64encode(img.getvalue()).decode("ascii"),
    })
    assert response.status_code == 200, response.text
    with Image.open(dest) as result:
        assert result.size == (16, 8)
        assert result.info["dpi"] == pytest.approx((300, 300), abs=.01)
    app.state.storage.close()


def test_resume_after_legacy_compaction_preserves_particle_counts_and_edits(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("real GPU checkpoint gate requires CUDA")
    folder = Path(r"E:\Lab_data\1104_千眼狼_s15_neo25\1104-5-MgCF4")
    sequence = [str(folder / f"MgCF4-{number}.tiff") for number in range(1735, 1747)]
    if not all(Path(p).is_file() for p in sequence):
        pytest.skip("real MgCF4 sample missing")
    app = create_app(tmp_path / "db")
    with TestClient(app) as client:
        created = client.post("/api/jobs", json={"images": sequence, "storage_profile": "balanced"})
        assert created.status_code == 201, created.text
        job = created.json()
        url = f"/api/jobs/{job['job_id']}"

        def wait_for(predicate):
            deadline = time.monotonic() + 140
            while time.monotonic() < deadline:
                state = client.get(url).json()
                assert state["status"] != "failed", state
                if predicate(state):
                    return state
                time.sleep(.05)
            raise AssertionError(f"任务等待超时：{state}")

        wait_for(lambda j: j["completed_frames"] >= 3)
        assert client.post(url + "/cancel").status_code == 200
        stopped = wait_for(lambda j: j["status"] == "cancelled")
        assert 3 <= stopped["completed_frames"] < len(sequence)
        particles = client.get(url + "/particles", params={"frame_index": 1, "valid_only": True, "limit": 1}).json()
        selected = particles["items"][0]
        review = url + f"/frames/1/particles/{selected['particle_id']}"
        new_z = selected["reconstruction_z_mm"] + .15
        r = client.patch(review + "/review", json={"review_status": "confirmed", "apply_refined_z_mm": new_z})
        assert r.status_code == 200, r.text
        compact = client.post(url + "/compact", json={"storage_profile": "balanced"})
        assert compact.status_code == 200, compact.text
        before = client.get(url + "/frames").json()
        for frame in before:
            checkpoint = Path(frame["frame_dir"]) / "focused_particle_measurements.csv"
            assert checkpoint.is_file()
            checkpoint.unlink()  # Simulate an old compacted checkpoint with only DuckDB rows remaining.

        assert client.post(url + "/resume").status_code == 200
        done = wait_for(lambda j: j["status"] == "completed")
        frames = client.get(url + "/frames").json()
        particles = list(csv.DictReader(io.StringIO(client.get(url + "/export/csv").content.decode("utf-8-sig"))))
        parquet = pq.read_table(pa.BufferReader(client.get(url + "/export/parquet").content))
        summary = client.get(url + "/export/batch_summary").json()
        assert len(frames) == done["completed_frames"] == len(sequence)
        assert len(particles) == parquet.num_rows == done["particle_count"] == summary["particle_count"]
        for frame in before:
            assert sum(int(r["frame_index"]) == frame["frame_index"] for r in particles) == frame["particle_count"]
        restored = client.post(review + "/undo", json={"to_original": False})
        assert restored.status_code == 200, restored.text
        assert restored.json()["particle"]["reconstruction_z_mm"] == pytest.approx(selected["reconstruction_z_mm"])
