"""Regression test for optics / lens_calibration mismatch guard on job submission."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile

from fastapi.testclient import TestClient

STUDIO_ROOT = Path(__file__).resolve().parents[2]
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from backend.app import create_app


CF3_IMAGE = Path(r"E:\Lab_data\1118_sszn_S8_125\Mg_CF3\Mg_CF3_40_0200.bmp")
CF4_CALIB = Path(r"E:\Proc_data\标定结果文件夹\CF4\run_002\lens_calibration.json")
CF3_CALIB = Path(r"E:\Proc_data\标定结果文件夹\CF3\run_001\lens_calibration.json")


def test_mismatched_calibration_rejected_with_400() -> None:
    assert CF3_IMAGE.is_file(), f"Missing test image: {CF3_IMAGE}"
    assert CF4_CALIB.is_file(), f"Missing CF4 calibration: {CF4_CALIB}"
    assert CF3_CALIB.is_file(), f"Missing CF3 calibration: {CF3_CALIB}"

    with tempfile.TemporaryDirectory(prefix="holoresnet_calguard_") as tmp:
        app = create_app(data_dir=Path(tmp))
        with TestClient(app) as client:
            resp = client.post(
                "/api/jobs",
                json={
                    "pipeline": "holoresnet_v4_dual_pga",
                    "optics": "CF3",
                    "lens_calibration": str(CF4_CALIB),
                    "images": [str(CF3_IMAGE)],
                    "physical_focus": {"mode": "learned"},
                },
            )
            assert resp.status_code == 400, f"Expected 400, got {resp.status_code}: {resp.text}"
            detail = resp.json().get("detail", "")
            assert "CF3" in detail and "不一致" in detail, f"Unexpected detail: {detail}"

            # Confirm no dead failed job was inserted into storage
            jobs = client.get("/api/jobs").json()
            assert jobs == [], f"Expected 0 stored jobs after rejected submit, got {jobs}"
