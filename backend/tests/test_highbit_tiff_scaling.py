"""Regression tests for unified 8/10/12/14/16-bit TIFF grayscale scaling (`read_gray` & `load_grayscale`)."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

import cv2
import numpy as np
from PIL import Image, TiffImagePlugin

STUDIO_ROOT = Path(__file__).resolve().parents[2]
BUNDLE_DEPTH = STUDIO_ROOT / "runtime_bundle" / "depth_reconstruction"
for p in (str(STUDIO_ROOT), str(BUNDLE_DEPTH)):
    if p not in sys.path:
        sys.path.insert(0, p)

_ISOLATED_DATA_DIR = Path(tempfile.mkdtemp(prefix="studio_highbit_test_"))
os.environ["HOLORESNET_STUDIO_DATA_DIR"] = str(_ISOLATED_DATA_DIR)


def _save_tiff(path: Path, arr: np.ndarray, *, bps: int | None = None, desc: str | None = None) -> None:
    im = Image.fromarray(arr)
    info = TiffImagePlugin.ImageFileDirectory_v2()
    if bps is not None:
        info[258] = (bps,)
    if desc is not None:
        info[270] = desc
    im.save(path, format="TIFF", tiffinfo=info if len(info) else None)


def test_synthetic_bit_depths_and_alignment() -> None:
    from holography_core.images import load_grayscale
    from pod_attention_inference import read_gray

    tmp = Path(tempfile.mkdtemp(prefix="highbit_synth_"))
    try:
        # 1. 8-bit L TIFF: exact identity
        a8 = np.linspace(0, 245, 64 * 64, dtype=np.uint8).reshape(64, 64)
        p8 = tmp / "img_8bit.tiff"
        Image.fromarray(a8).save(p8)
        g8 = read_gray(p8)
        f8 = load_grayscale(p8)
        assert g8.dtype == np.uint8 and np.array_equal(g8, a8)
        assert f8.dtype == np.float32 and np.array_equal(f8, a8.astype(np.float32))

        # 2. Tagged 10-bit TIFF (normal + dark frame locked to 1023)
        a10 = np.linspace(0, 1023, 64 * 64, dtype=np.uint16).reshape(64, 64)
        p10 = tmp / "img_10bit_tagged.tiff"
        _save_tiff(p10, a10, bps=10, desc="10bit")
        g10, f10 = read_gray(p10), load_grayscale(p10)
        assert g10.min() == 0 and g10.max() == 255
        assert np.max(np.abs(g10.astype(np.float32) - np.rint(f10))) == 0.0

        a10_dark = np.full((64, 64), 200, dtype=np.uint16)
        p10d = tmp / "img_10bit_dark.tiff"
        _save_tiff(p10d, a10_dark, desc="10bit")
        g10d, f10d = read_gray(p10d), load_grayscale(p10d)
        expected_10d = 200.0 * 255.0 / 1023.0
        assert abs(float(f10d[0, 0]) - expected_10d) < 1e-4
        assert int(g10d[0, 0]) == int(round(expected_10d))

        # 3. Tagged 12-bit dark frame (max=500 < 1023) must stay locked to 4095 via tag!
        a12_dark = np.full((64, 64), 500, dtype=np.uint16)
        p12d = tmp / "img_12bit_dark_desc.tiff"
        _save_tiff(p12d, a12_dark, desc="12bit")
        g12d, f12d = read_gray(p12d), load_grayscale(p12d)
        expected_12d = 500.0 * 255.0 / 4095.0
        assert abs(float(f12d[0, 0]) - expected_12d) < 1e-4
        assert int(g12d[0, 0]) == int(round(expected_12d))

        # 4. When effective bit depth is unknown, keep the same container scale in every frame.
        for bits, ceil_v in ((10, 1023), (12, 4095), (14, 16383), (16, 65535)):
            arr = np.linspace(0, ceil_v, 64 * 64, dtype=np.uint16).reshape(64, 64)
            arr[0, 0] = 512
            p = tmp / f"img_{bits}bit_untagged.tiff"
            Image.fromarray(arr).save(p)
            g, f = read_gray(p), load_grayscale(p)
            assert abs(float(f.max()) - ceil_v * 255.0 / 65535.0) < 1e-4
            assert abs(float(f[0, 0]) - 512 * 255.0 / 65535.0) < 1e-4
            assert np.max(np.abs(g.astype(np.float32) - np.rint(f))) == 0.0

        # 5. Left-shifted 12-bit in 16-bit (0..65520) -> /257 -> [0, 255]
        a12_left = (np.linspace(0, 4095, 64 * 64, dtype=np.uint16).reshape(64, 64) << 4)
        p12l = tmp / "img_12bit_leftshift.tiff"
        Image.fromarray(a12_left).save(p12l)
        gl, fl = read_gray(p12l), load_grayscale(p12l)
        assert gl.min() == 0 and gl.max() == 255
        assert abs(float(fl.max()) - 65520.0 * 255.0 / 65535.0) < 1e-3

        print("[PASS] All synthetic 8/10/12/14/16-bit & dark-frame tests passed!", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_real_neo25_12bit_files_and_e2e() -> None:
    from holography_core.images import load_grayscale
    from pod_attention_inference import read_gray

    neo_dirs = [
        Path(r"E:\Lab_data\1104_千眼狼_s15_neo25\1104-6-MgCF4-NEO25"),
        Path(r"E:\Lab_data\1104_千眼狼_s15_neo25\1104-7-MgBCF4-NEO25"),
    ]
    for d in neo_dirs:
        if not d.is_dir():
            continue
        sample = sorted(d.glob("*.tif*"))[100]
        g = read_gray(sample)
        f = load_grayscale(sample)
        assert g.dtype == np.uint8 and f.dtype == np.float32
        assert g.max() >= 240 and 40 <= float(np.median(g)) <= 200, (
            f"{sample.name} crushed! min={g.min()} med={np.median(g)} max={g.max()}"
        )
        assert abs(float(np.median(f)) - float(np.median(g))) <= 1.0
        assert np.max(np.abs(g.astype(np.float32) - np.rint(f))) == 0.0
        print(
            f"[PASS] Real 12-bit {sample.name}: read_gray=[{g.min()}, med={np.median(g):.1f}, {g.max()}] "
            f"load_grayscale=[{f.min():.2f}, med={np.median(f):.2f}, {f.max():.2f}]",
            flush=True,
        )

    # E2E inference + raw view + z-slice check on 12 frames of 1104-6-MgCF4-NEO25
    neo6 = neo_dirs[0]
    if not neo6.is_dir():
        return
    all_imgs = sorted(neo6.glob("*.tif*"))
    # Pick 12 mid-sequence frames (around index 4000) so combustion particles are present
    seq12 = all_imgs[4000:4012]
    assert len(seq12) == 12
    img_strs = [str(p.resolve()) for p in seq12]

    from fastapi.testclient import TestClient
    from backend.app import create_app

    app = create_app(data_dir=_ISOLATED_DATA_DIR, telemetry_interval_s=5.0)
    with TestClient(app) as client:
        t0 = time.perf_counter()
        r_create = client.post(
            "/api/jobs",
            json={
                "name": "neo25_12bit_smoke_3f",
                "pipeline": "ortho_dual_pga",
                "optics": "CF4",
                "images": img_strs[4:7],
                "temporal_context": img_strs,
                "substrate_mode": "off",
                "physical_focus": {"mode": "learned"},
                "v5_band_mode": "full100",
                "save_diagnostics": True,
                "high_fidelity_sizing": True,
                "large_particle_soot_review": True,
            },
        )
        assert r_create.status_code == 201, r_create.text
        jid = r_create.json()["job_id"]
        job = None
        for _ in range(240):
            job = client.get(f"/api/jobs/{jid}").json()
            if job["status"] in ("completed", "failed", "cancelled"):
                break
            time.sleep(0.5)
        assert job is not None and job["status"] == "completed", f"NEO25 job failed: {job}"
        elapsed = time.perf_counter() - t0
        assert int(job["particle_count"]) > 100 and int(job["sized_particle_count"]) > 20, job

        # Verify raw hologram endpoint is bright (not crushed [0, 16])
        r_raw = client.get(f"/api/jobs/{jid}/frames/1/image?kind=raw")
        assert r_raw.status_code == 200, f"raw image failed: {r_raw.status_code} {r_raw.text}"
        raw_png = cv2.imdecode(np.frombuffer(r_raw.content, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        assert raw_png is not None and raw_png.max() >= 200 and float(np.median(raw_png)) >= 40.0, (
            f"Raw preview crushed: min={raw_png.min()} med={np.median(raw_png)} max={raw_png.max()}"
        )

        # Verify z-slice reconstruction endpoint works on 12-bit TIFF
        r_zs = client.get(f"/api/jobs/{jid}/frames/1/z-slice?z_mm=40.0&fmt=raw_u8")
        assert r_zs.status_code == 200 and len(r_zs.content) == 1024 * 1280

        print(
            f"[PASS] Real NEO25 12-bit E2E (3f w/ 12f ctx, {elapsed:.2f}s): "
            f"P={job['particle_count']}, sized={job['sized_particle_count']}, "
            f"D50={job['d50_um']:.2f} um, SMD={job['smd_d32_um']:.2f} um | "
            f"raw_png=[{raw_png.min()}, med={np.median(raw_png):.1f}, {raw_png.max()}] | z-slice=200 OK",
            flush=True,
        )


def main() -> None:
    try:
        test_synthetic_bit_depths_and_alignment()
        test_real_neo25_12bit_files_and_e2e()
        print("\nALL HIGH-BIT TIFF TESTS PASSED!")
    finally:
        shutil.rmtree(_ISOLATED_DATA_DIR, ignore_errors=True)


if __name__ == "__main__":
    main()
