"""WP-SW-06 Acceptance Test Suite: ALGO-004 v2 (ALGO-006) + FF-05 Context Parity.

Covers all 4 mandatory gates from TRACK_A_TO_C_DELIVERY_ALGO004_V2_20261231.md Section 5:
  Gate 0: SHA-256 exactness, Clean-LogPOD4 pod_rel/mad_s2 passthrough, stitch_2band bands=[ctx_lo, ctx_hi], near-camera guard.
  Gate 1: V0 vs ALGO-004 v1 on 2 real frames (max|z_diff| < 1e-5 mm, status_mismatch == 0)
          AND score_single_particle_curve_v2 vs batch (max_score_diff < 1e-5).
  Gate 2: Batch `particles` vs 2D interactive panel (`/focus-curve` & `/recheck` 0.05 mm) on `mg_cf4_qyl/01 F10`
          with `bg_eff_s2` (< 120 KB/frame) persisted in `diagnostics.npz`.
  Gate 3: Historical SW-00 `mgcf4_12f_particles` regression with `complex_physical_focus=False` -> 0.000e+00.
  Gate 4: Chinese status labels for `accepted_consensus_tog` / `accepted_dubois_override` in Panel 4 API & CSV export.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import time
import zipfile

from fastapi.testclient import TestClient
import numpy as np
import torch

STUDIO_ROOT = Path(__file__).resolve().parents[2]
BUNDLE_DR = STUDIO_ROOT / "runtime_bundle" / "depth_reconstruction"
for p in (STUDIO_ROOT, BUNDLE_DR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from backend.app import create_app
from backend.config import FOCUS_STATUS_LABELS, focus_status_label
from benchmarks.sw00_baseline.sw00_verify_regression import verify_csv

EXPECTED_V2_SHA256 = "6bf23e23fee5262c526ac8113a5e3ee28d6a4f055c4555ead2dfd86428043ec9"
MG_CF4_QYL01_DIR = Path(r"E:\Lab_data\测试集_18帧\mg_cf4_qyl\01_1628-1645")
CF4_CALIB = STUDIO_ROOT / "runtime_bundle" / "calibrations" / "CF4" / "run_002" / "lens_calibration.json"
W_PLANB = BUNDLE_DR / "holoresnet_b5_weights" / "v5_planb_selective_sup_step400_ema.pt"
W_POD4 = BUNDLE_DR / "holoresnet_b5_weights" / "v5_clean_pod4_step400_ema.pt"
FROZEN_V4_PGA = Path(r"E:\processing program\codexing file\multimag_v4_pga_20261224\v4_dual_pga_step400_ema.pt")
MGCF4_DIR = Path(r"E:\Lab_data\1104_千眼狼_s15_neo25\1104-5-MgCF4")
MGCF4_12_IMAGES = [str(MGCF4_DIR / f"MgCF4-{i}.tiff") for i in range(1735, 1747)]
MGCF4_MASK_REF = str(MGCF4_DIR / "MgCF4-1400.tiff")


def _wait_job(client: TestClient, job_id: str, timeout_s: float = 240.0) -> dict:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        r = client.get(f"/api/jobs/{job_id}")
        assert r.status_code == 200
        d = r.json()
        if d["status"] in ("completed", "failed", "cancelled"):
            return d
        time.sleep(0.3)
    raise TimeoutError(f"Job {job_id} timed out after {timeout_s}s")


def run_gate0_sha_and_ff05(device: torch.device) -> dict:
    print("\n=== [Gate 0] SHA-256 + FF-05 Context Patches (Clean-LogPOD4 & stitch_2band) ===", flush=True)
    v2_path = BUNDLE_DR / "complex_physical_focus_v2.py"
    h = hashlib.sha256(v2_path.read_bytes()).hexdigest().lower()
    assert h == EXPECTED_V2_SHA256, f"SHA-256 mismatch: {h} != {EXPECTED_V2_SHA256}"

    from holoresnet_b5 import HoloResNetCleanPod4Detector, HoloResNetPlanBDetector
    from pod_attention_inference import read_gray

    cal = json.loads(CF4_CALIB.read_text(encoding="utf-8"))
    mag = float(cal["geometry"]["nominal_magnification"])
    imgs = sorted(p for p in MG_CF4_QYL01_DIR.iterdir() if p.suffix.lower() in (".tif", ".tiff", ".bmp", ".png"))
    f10 = imgs[9]
    gray = read_gray(f10)
    H, W = gray.shape

    # 1. Clean-LogPOD4 FF-05: pod_rel -> alpha_pod_s2 & mad_s2
    det_pod4 = HoloResNetCleanPod4Detector(W_POD4, device, "CF4", mag, imgs, imgs, v5_band_mode="full100")
    c_pod4, _ = det_pod4.predict(f10, gray, lambda: None)
    rctx_pod4 = det_pod4.last_review_context
    assert isinstance(rctx_pod4, dict), "Clean-LogPOD4 missing review_ctx"
    assert rctx_pod4.get("alpha_pod_s2") is not None, "FF-05 fail: Clean-LogPOD4 alpha_pod_s2 is None"
    assert rctx_pod4.get("mad_s2") is not None, "FF-05 fail: Clean-LogPOD4 mad_s2 is None"
    assert rctx_pod4["alpha_pod_s2"].shape == (H // 2, W // 2), f"alpha_pod_s2 shape {rctx_pod4['alpha_pod_s2'].shape}"
    assert rctx_pod4["mad_s2"].shape == (H // 2, W // 2), f"mad_s2 shape {rctx_pod4['mad_s2'].shape}"
    del det_pod4

    # 2. stitch_2band FF-05: bands=[ctx_lo, ctx_hi] + split_mm=50.0 (explicitly bypass SW-Fix-1 native proxy)
    det_stitch = HoloResNetPlanBDetector(
        W_PLANB, device, "CF4", mag, imgs, imgs, v5_band_mode="stitch_2band", force_native_proxy=False
    )
    c_st, _ = det_stitch.predict(f10, gray, lambda: None)
    rctx_st = det_stitch.last_review_context
    assert isinstance(rctx_st, dict), "stitch_2band missing review_ctx"
    assert rctx_st.get("split_mm") == 50.0, f"split_mm={rctx_st.get('split_mm')}"
    bands = rctx_st.get("bands")
    assert isinstance(bands, list) and len(bands) == 2, f"bands missing or wrong len: {type(bands)}"
    assert bands[0]["z_min_mm"] == 0.0 and bands[0]["z_max_mm"] == 55.0
    assert bands[1]["z_min_mm"] == 45.0 and bands[1]["z_max_mm"] == 100.0
    del det_stitch
    torch.cuda.empty_cache()

    print(
        f"  PASS Gate 0: SHA-256 exact | Clean-LogPOD4 alpha_pod_s2={rctx_pod4['alpha_pod_s2'].shape} "
        f"(mean={float(rctx_pod4['alpha_pod_s2'].mean()):.3f}), mad_s2={rctx_pod4['mad_s2'].shape} "
        f"(med={float(np.median(rctx_pod4['mad_s2'])):.2f}) | stitch_2band bands=2 split_mm=50.0",
        flush=True,
    )
    return {
        "sha256": h,
        "pod4_alpha_mean": round(float(rctx_pod4["alpha_pod_s2"].mean()), 4),
        "pod4_mad_med": round(float(np.median(rctx_pod4["mad_s2"])), 3),
        "stitch_cands": int(len(c_st)),
    }


def run_gate1_v0_and_single_curve_parity(device: torch.device) -> dict:
    print("\n=== [Gate 1] V0 vs ALGO-004 v1 (2 frames) + score_single_particle_curve_v2 vs Batch ===", flush=True)
    from complex_physical_focus import search_and_measure_complex_focus as search_v1
    from complex_physical_focus_v2 import (
        FocusV2Config,
        FullFrameComplexASM,
        _build_local_weights_v2,
        _extract_roi_pad_complex,
        _get_dark_im_floor,
        _get_particle_attn_crop,
        _score_both_complex_v2,
        build_clean_transmittance_v2,
        decode_scale_priors_v2,
        score_single_particle_curve_v2,
        search_and_measure_complex_focus_v2 as search_v2,
    )
    from holoresnet_b5 import HoloResNetPlanBDetector
    from pod_attention_inference import read_gray

    cal = json.loads(CF4_CALIB.read_text(encoding="utf-8"))
    mag = float(cal["geometry"]["nominal_magnification"])
    pitch = 20.0 / mag
    imgs = sorted(p for p in MG_CF4_QYL01_DIR.iterdir() if p.suffix.lower() in (".tif", ".tiff", ".bmp", ".png"))
    opts = dict(mode="particles", start_mm=0.0, stop_mm=100.0, coarse_step_mm=1.0, fine_step_mm=0.1, detector_confidence=0.05)

    det = HoloResNetPlanBDetector(W_PLANB, device, "CF4", mag, imgs, imgs, v5_band_mode="full100")

    max_z_diff = 0.0
    status_mismatch = 0
    total_checked = 0
    max_score_diff = 0.0

    for f_idx in (8, 9):  # F9 & F10
        gray = read_gray(imgs[f_idx])
        cands, _ = det.predict(imgs[f_idx], gray, lambda: None)
        rctx = det.last_review_context
        attn = det.last_focus_attn_map
        cs = cands[:60]

        _, res_v1, _, _ = search_v1(
            gray, cs[:, :2], cs[:, 3], cs[:, 2], pitch, opts, 1, device, lambda: None,
            review_ctx=rctx, attention_map=attn, batch_size=4, use_morph_segmenter=False,
        )
        _, res_v0, _, _ = search_v2(
            gray, cs[:, :2], cs[:, 3], cs[:, 2], pitch, opts, 1, device, lambda: None,
            cfg=FocusV2Config.v0_baseline(), review_ctx=rctx, attention_map=attn,
            batch_size=4, use_morph_segmenter=False,
        )
        for r1, r0 in zip(res_v1, res_v0, strict=True):
            total_checked += 1
            max_z_diff = max(max_z_diff, abs(float(r1.depth) - float(r0.depth)))
            if r1.status != r0.status:
                status_mismatch += 1

        # Exact score_single_particle_curve_v2 vs batch scoring parity on F10 (10 particles)
        if f_idx == 9:
            cfg_v5 = FocusV2Config.v5_full_v2()
            pred_d = decode_scale_priors_v2(cs[:, :2], cs[:, 2], rctx)
            all_nb = np.column_stack((cs[:, 0], cs[:, 1], cs[:, 2], cs[:, 3], pred_d)).astype(np.float64)
            i_clean, bg_eff = build_clean_transmittance_v2(
                gray,
                bg_pod=rctx.get("bg_dn"),
                alpha_pod_s2=rctx.get("alpha_pod_s2"),
                mad_s2=rctx.get("mad_s2"),
                adaptive_dark=True,
                return_bg_eff=True,
            )
            asm = FullFrameComplexASM(i_clean, pitch, device)
            h, w = asm.h, asm.w
            for pi in range(10):
                cx, cy, z_c = float(cs[pi, 0]), float(cs[pi, 1]), float(cs[pi, 2])
                dp = float(pred_d[pi])
                lo = max(1.0 if z_c >= 2.0 else 0.0, z_c - 2.0)
                hi = min(100.0, z_c + 2.0)
                z_grid = np.round(np.arange(lo, hi + 1e-6, 0.25), 4).tolist()
                curve_res = score_single_particle_curve_v2(
                    asm, bg_eff, cx, cy, z_c, dp, pitch, z_grid,
                    direction=1, attention_map=attn, review_ctx=rctx,
                    all_neighbors=all_nb, cfg=cfg_v5, batch_size=8,
                )
                # Direct batch-path scoring on the identical grid
                rad = max(24, min(96, int(np.ceil(2.4 * max(dp, 6.0)))))
                icx, icy = int(round(cx)), int(round(cy))
                attn_c = _get_particle_attn_crop(
                    z_c=z_c, cx=icx, cy=icy, rad=rad, attn_src=attn, review_ctx=rctx, use_3d_local_attn=True
                )
                wpack = _build_local_weights_v2(
                    2 * rad, dp, attn_c, asm.device, cx=cx, cy=cy, z_c=z_c,
                    neighbors=all_nb, use_neighbor_exclusion=True,
                )
                im_floor = _get_dark_im_floor(bg_eff, icx, icy, cfg_v5)
                half_w = max(1.2, 0.5 * (z_grid[-1] - z_grid[0]))
                ref_dub, ref_tog = [], []
                for zv, f_hw in asm.propagate_depths(z_grid, direction=1, batch_size=4):
                    roi_c = _extract_roi_pad_complex(f_hw, icx, icy, rad)
                    st, sd, _, _, _ = _score_both_complex_v2(
                        roi_c, wpack, zv, z_c, half_w, im_floor=im_floor, phys_consensus=True
                    )
                    ref_tog.append(st)
                    ref_dub.append(sd)
                max_score_diff = max(
                    max_score_diff,
                    float(np.max(np.abs(np.array(curve_res["dubois_scores"]) - np.array(ref_dub)))),
                    float(np.max(np.abs(np.array(curve_res["tog_scores"]) - np.array(ref_tog)))),
                )
            del asm

    del det
    torch.cuda.empty_cache()

    assert max_z_diff < 1e-5, f"V0 vs v1 max|z_diff|={max_z_diff:.3e} >= 1e-5"
    assert status_mismatch == 0, f"V0 vs v1 status_mismatch={status_mismatch}"
    assert max_score_diff < 1e-5, f"single_curve vs batch max_score_diff={max_score_diff:.3e} >= 1e-5"
    print(
        f"  PASS Gate 1: V0 vs v1 ({total_checked} particles / 2 frames) max|z_diff|={max_z_diff:.3e} mm, "
        f"status_mismatch={status_mismatch} | single_curve vs batch max_score_diff={max_score_diff:.3e}",
        flush=True,
    )
    return {
        "v0_vs_v1_particles": total_checked,
        "v0_vs_v1_max_z_diff_mm": max_z_diff,
        "v0_vs_v1_status_mismatch": status_mismatch,
        "single_vs_batch_max_score_diff": max_score_diff,
    }


def run_gate2_and_gate4_studio_e2e() -> dict:
    print("\n=== [Gate 2 & 4] Batch vs 2D Interactive Parity on mg_cf4_qyl/01 F10 + bg_eff_s2 + CSV/UI Labels ===", flush=True)
    imgs = sorted(str(p.resolve()) for p in MG_CF4_QYL01_DIR.iterdir() if p.suffix.lower() in (".tif", ".tiff", ".bmp", ".png"))
    f10_img = imgs[9]

    with tempfile.TemporaryDirectory(prefix="wp_sw06_gate2_") as td:
        data_dir = Path(td) / "studio_data"
        app = create_app(data_dir=data_dir, telemetry_interval_s=1.0)
        with TestClient(app) as client:
            r_cap = client.get("/api/system/capabilities")
            assert r_cap.status_code == 200
            algos = r_cap.json().get("algorithms", [])
            assert any("ALGO-004 v2" in a for a in algos), f"capabilities missing ALGO-004 v2: {algos}"

            # Submit 1-frame F10 particles job with full 18-frame temporal_context (so 9-ref POD matches batch)
            r_sub = client.post(
                "/api/jobs",
                json={
                    "name": "WP_SW06_mg_cf4_qyl01_F10_v2",
                    "pipeline": "planb_selective_sup",
                    "optics": "CF4",
                    "lens_calibration": str(CF4_CALIB),
                    "images": [f10_img],
                    "temporal_context": imgs,
                    "substrate_mode": "auto",
                    "physical_focus": {
                        "mode": "particles",
                        "start_mm": 0.0,
                        "stop_mm": 100.0,
                        "coarse_step_mm": 1.0,
                        "fine_step_mm": 0.1,
                        "detector_confidence": 0.05,
                    },
                    "save_diagnostics": True,
                    "complex_physical_focus": True,
                    "morph_contour_sizing": True,
                    "large_particle_soot_review": True,
                    "storage_profile": "balanced",
                },
            )
            assert r_sub.status_code == 201, r_sub.text
            job_id = r_sub.json()["job_id"]
            job = _wait_job(client, job_id, timeout_s=180.0)
            assert job["status"] == "completed", f"Job failed: {job.get('error_message')}"

            # Verify diagnostics.npz contains bg_eff_webp (or bg_eff_s2) and compressed size < 120 KB
            frames = client.get(f"/api/jobs/{job_id}/frames").json()
            assert len(frames) == 1
            fdir = Path(frames[0]["frame_dir"])
            npz_path = fdir / "diagnostics.npz"
            assert npz_path.is_file(), "diagnostics.npz missing"
            with np.load(npz_path) as data:
                bg_key = "bg_eff_webp" if "bg_eff_webp" in data.files else "bg_eff_s2"
                assert bg_key in data.files, f"bg_eff missing from diagnostics.npz: {data.files}"
                bg_s2 = data[bg_key]
                assert bg_s2.dtype == np.uint8, f"{bg_key} dtype={bg_s2.dtype}"
            with zipfile.ZipFile(npz_path, "r") as zf:
                bg_info = zf.getinfo(f"{bg_key}.npy")
                bg_kb = bg_info.compress_size / 1024.0
            assert bg_kb < 120.0, f"{bg_key} compressed size {bg_kb:.1f} KB >= 120 KB"

            # Inspect particles and verify ALGO-004 v2 statuses
            parts = client.get(f"/api/jobs/{job_id}/particles", params={"frame_index": 1, "limit": 500}).json()["items"]
            assert len(parts) > 50
            statuses = {}
            for p in parts:
                st = str(p.get("focus_status") or "")
                statuses[st] = statuses.get(st, 0) + 1
            print(f"  [F10 batch] particles={len(parts)}, sized={job['sized_particle_count']}, "
                  f"bg_eff_s2={bg_s2.shape} ({bg_kb:.1f} KB), status_counts={statuses}", flush=True)
            assert ("accepted_consensus_tog" in statuses) or ("accepted_dubois_override" in statuses), (
                f"Expected new ALGO-004 v2 statuses, got {statuses}"
            )

            # Gate 2: Check batch focus_peak_z_mm vs 2D /focus-curve & /recheck (0.05 mm) on accepted particles
            # Pick top-confidence accepted particles (spanning consensus_tog, dubois_override, complex_tog)
            accepted_parts = [
                p for p in parts
                if p.get("measurement_valid")
                and p.get("focus_status") in ("accepted_consensus_tog", "accepted_dubois_override", "accepted_complex_tog", "accepted_complex_dubois")
                and p.get("focus_peak_z_mm") is not None
            ]
            accepted_parts.sort(key=lambda x: -float(x["confidence"]))
            sample_parts = accepted_parts[:12]
            assert len(sample_parts) >= 5, f"Too few accepted particles: {len(sample_parts)}"

            curve_diffs = []
            recheck_diffs = []
            for p in sample_parts:
                pid = int(p["particle_id"])
                z_batch = float(p["focus_peak_z_mm"])
                # 2D focus curve (0.15 mm default for ALGO-004 v2)
                rfc = client.get(
                    f"/api/jobs/{job_id}/frames/1/particles/{pid}/focus-curve",
                    params={"span_mm": 2.5, "step_mm": 0.15, "method": "complex_algo004"},
                )
                assert rfc.status_code == 200, rfc.text
                fc = rfc.json()
                assert fc["has_bg_eff_s2"] is True
                assert fc["focus_status"] in FOCUS_STATUS_LABELS
                assert fc["focus_status_label"] == focus_status_label(fc["focus_status"])
                # Near-camera guard check if z_c >= 2.0
                if p.get("coarse_z_mm") is not None and float(p["coarse_z_mm"]) >= 2.0:
                    assert min(fc["z_mm"]) >= 1.0 - 1e-5
                curve_diffs.append(abs(float(fc["peak_z_mm"]) - z_batch))

                # 2D 0.05 mm dense recheck
                rrc = client.post(
                    f"/api/jobs/{job_id}/frames/1/particles/{pid}/recheck",
                    json={"span_mm": 2.5, "step_mm": 0.05, "auto_flag": False, "method": "complex_algo004"},
                )
                assert rrc.status_code == 200, rrc.text
                rc = rrc.json()
                assert rc["has_bg_eff_s2"] is True
                assert rc["focus_status"] in FOCUS_STATUS_LABELS
                assert rc["focus_status_label"] == focus_status_label(rc["focus_status"])
                recheck_diffs.append(abs(float(rc["refined_z_mm"]) - z_batch))

            med_curve = float(np.median(curve_diffs))
            med_recheck = float(np.median(recheck_diffs))
            p75_recheck = float(np.percentile(recheck_diffs, 75))
            n_lt_005 = sum(d < 0.05 for d in recheck_diffs)
            print(
                f"  [Gate 2 F10 N={len(sample_parts)}] "
                f"recheck(0.05mm) med_diff={med_recheck:.4f} mm, p75={p75_recheck:.4f} mm, "
                f"(<0.05mm: {n_lt_005}/{len(sample_parts)}) | "
                f"curve(0.25mm) med_diff={med_curve:.4f} mm | "
                f"recheck_diffs={[round(d, 4) for d in recheck_diffs]}",
                flush=True,
            )
            assert med_recheck < 0.05, f"Gate 2 FAIL: 0.05mm recheck median diff {med_recheck:.4f} mm >= 0.05 mm"
            assert med_curve < 0.05, f"Gate 2 FAIL: focus-curve median diff {med_curve:.4f} mm >= 0.05 mm"

            # Manual ROI recompute smoke test (with bg_eff_s2 + near-camera guard)
            p0 = sample_parts[0]
            rmr = client.post(
                f"/api/jobs/{job_id}/frames/1/roi-recompute",
                json={
                    "x0_px": p0["box_left_px"],
                    "y0_px": p0["box_top_px"],
                    "x1_px": p0["box_right_px"],
                    "y1_px": p0["box_bottom_px"],
                    "z_hint_mm": float(p0["coarse_z_mm"]),
                    "span_mm": 2.5,
                    "step_mm": 0.1,
                },
            )
            assert rmr.status_code == 200, rmr.text
            mr_z = float(rmr.json()["particle"]["reconstruction_z_mm"])
            print(f"  [Manual ROI v2] z={mr_z:.3f} mm vs batch={float(p0['focus_peak_z_mm']):.3f} mm "
                  f"(diff={abs(mr_z - float(p0['focus_peak_z_mm'])):.4f} mm)", flush=True)

            # Gate 4: Export CSV Chinese label check (direct default endpoint, no unlink needed)
            rexp = client.get(f"/api/jobs/{job_id}/export/csv")
            assert rexp.status_code == 200
            reader = list(csv.DictReader(io.StringIO(rexp.content.decode("utf-8-sig"))))
            assert len(reader) >= len(parts)
            assert "focus_status" in reader[0] and "focus_status_label" in reader[0]
            mapped_rows = [
                r for r in reader
                if r["focus_status"] in ("accepted_consensus_tog", "accepted_dubois_override")
            ]
            assert len(mapped_rows) > 0
            for r in mapped_rows:
                assert r["focus_status_label"] == FOCUS_STATUS_LABELS[r["focus_status"]], (
                    f"CSV label mismatch: {r['focus_status']} -> {r['focus_status_label']}"
                )

            # Check FocusCurvePanel.tsx has Chinese mappings for both new statuses
            fcp_txt = (STUDIO_ROOT / "frontend" / "src" / "components" / "FocusCurvePanel.tsx").read_text(encoding="utf-8")
            assert "accepted_consensus_tog" in fcp_txt and "共识精聚焦" in fcp_txt
            assert "accepted_dubois_override" in fcp_txt and "Dubois 否决跳峰" in fcp_txt
            print(f"  PASS Gate 2 & 4: bg_eff_s2={bg_kb:.1f} KB | med_recheck={med_recheck:.4f} mm | "
                  f"med_curve={med_curve:.4f} mm | CSV/UI Chinese labels verified ({len(mapped_rows)} rows)", flush=True)

            return {
                "bg_eff_s2_kb": round(bg_kb, 2),
                "status_counts": statuses,
                "med_recheck_diff_mm": round(med_recheck, 4),
                "med_curve_diff_mm": round(med_curve, 4),
                "n_lt_005": f"{n_lt_005}/{len(sample_parts)}",
                "csv_labeled_new_statuses": len(mapped_rows),
            }


def run_gate3_sw00_particles_regression() -> dict:
    print("\n=== [Gate 3] SW-00 mgcf4_12f_particles Regression (complex_physical_focus=False -> 0.000e+00) ===", flush=True)
    assert FROZEN_V4_PGA.is_file(), f"Frozen v4_dual_pga checkpoint missing: {FROZEN_V4_PGA}"
    from backend.inference_engine import WARM_REGISTRY
    import hybrid_release as hr

    worker_mod = WARM_REGISTRY.ensure_initialized()
    orig_assets = dict(hr.ASSETS)
    orig_upgrade = hr.upgrade_hybrid_pipeline
    orig_b5_pipelines = hr.B5_PIPELINES

    # Read-only test hook: temporarily bind legacy `holoresnet_v4_dual_pga` to frozen archive weight
    # without modifying any file on disk!
    v4_sha = hashlib.sha256(FROZEN_V4_PGA.read_bytes()).hexdigest().lower()
    hr.ASSETS["holoresnet_v4_dual_pga"] = (FROZEN_V4_PGA, v4_sha)
    if "holoresnet_v4_dual_pga" not in hr.B5_PIPELINES:
        hr.B5_PIPELINES = (*hr.B5_PIPELINES, "holoresnet_v4_dual_pga")
    hr.upgrade_hybrid_pipeline = lambda p: p if p == "holoresnet_v4_dual_pga" else orig_upgrade(p)
    try:
        with tempfile.TemporaryDirectory(prefix="wp_sw06_gate3_") as td:
            out_dir = Path(td) / "sw00_particles"
            out_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                "method": "depth_reconstruction_hybrid",
                "task": "focus",
                "pipeline": "holoresnet_v4_dual_pga",
                "optics": "CF4",
                "lens_calibration": str(CF4_CALIB),
                "images": MGCF4_12_IMAGES,
                "temporal_context": MGCF4_12_IMAGES,
                "substrate_mode": "auto",
                "mask_reference": MGCF4_MASK_REF,
                "candidate_cap": 350,
                "max_particles_per_frame": 350,
                "physical_focus": {
                    "mode": "particles",
                    "start_mm": 0.0,
                    "stop_mm": 80.0,
                    "coarse_step_mm": 1.0,
                    "fine_step_mm": 0.1,
                    "detector_confidence": 0.05,
                },
                "particle_merge": {"box_iou": 0.50, "area_similarity": 0.80},
                "all_focus": {"direction": 1},
                "complex_physical_focus": False,
                "morph_contour_sizing": False,
                "large_particle_soot_review": False,
                "neural_flame_pod": False,
                "gpu_device": 0,
            }
            from core_cpp.accelerated_pipeline import FULLFRAME_SIZING_CTX
            FULLFRAME_SIZING_CTX.enabled = False
            t0 = time.perf_counter()
            summary = worker_mod.run_hybrid(payload, out_dir, lambda _p, _m: None, lambda: None)
            wall_s = time.perf_counter() - t0
            csv_path = out_dir / "particle_measurements.csv"
            rc = verify_csv("mgcf4_12f_particles", csv_path, z_tol_mm=1e-4, d_tol_um=1e-3)
            assert rc == 0, f"Gate 3 FAIL: SW-00 regression rc={rc}"
            print(
                f"  PASS Gate 3: mgcf4_12f_particles ({wall_s:.2f}s, {summary['particle_count']}p / "
                f"{summary['sized_particle_count']}s) -> SW-00 0.000e+00 PASS",
                flush=True,
            )
            return {
                "wall_s": round(wall_s, 2),
                "particles": int(summary["particle_count"]),
                "sized": int(summary["sized_particle_count"]),
                "sw00_rc": rc,
            }
    finally:
        hr.ASSETS.clear()
        hr.ASSETS.update(orig_assets)
        hr.B5_PIPELINES = orig_b5_pipelines
        hr.upgrade_hybrid_pipeline = orig_upgrade


def test_wp_sw06_all_gates():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    g0 = run_gate0_sha_and_ff05(device)
    g1 = run_gate1_v0_and_single_curve_parity(device)
    g24 = run_gate2_and_gate4_studio_e2e()
    g3 = run_gate3_sw00_particles_regression()
    print("\n=== ALL WP-SW-06 GATES PASSED ===")
    print(json.dumps({"gate0": g0, "gate1": g1, "gate2_4": g24, "gate3": g3}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    test_wp_sw06_all_gates()
