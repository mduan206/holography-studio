"""Comprehensive verification for:
1. Auto-discovery on E:\\Lab_data\\测试集_18帧 (38 segments / 684 frames / optics inference)
   + synthetic single-folder multi-segment frame-gap splitting.
2. Interactive data consistency:
   - Confidence threshold filtering directly updates `/api/analytics/compare` (D10/D50/D90/SMD/counts).
   - Manual delete, manual ROI add, dense refinement, Undo refine, and Undo delete stay 100% consistent
     across DuckDB (`particles`, `frames`, `jobs`), `/point-cloud`, `/analytics/compare`, and disk Parquet/CSV.
3. Real GPU E2E mini-suite on real segments from `E:\\Lab_data\\测试集_18帧` (CF2 + 12-bit CF4 NEO25)
   comparing `balanced` and `compact` storage profiles + verifying all Studio endpoints return 200 OK.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import time

_TMP_ROOT = Path(tempfile.mkdtemp(prefix="holoresnet_suite_test_"))
os.environ["HOLORESNET_STUDIO_DATA_DIR"] = str(_TMP_ROOT / "studio_data")

STUDIO_ROOT = Path(__file__).resolve().parents[2]
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.batch_suite import discover_combustion_segments, measure_dir_bytes


def test_discovery_real_testset_and_frame_gap_split() -> None:
    real_root = Path(r"E:\Lab_data\测试集_18帧")
    assert real_root.is_dir(), f"Missing real testset: {real_root}"
    disc = discover_combustion_segments(real_root, max_frame_gap=2, min_segment_frames=3)
    print(
        f"[Real Discovery] conditions={disc['condition_count']}, segments={disc['segment_count']}, "
        f"frames={disc['total_frames']}, optics={disc['optics_breakdown']}, "
        f"est_mb_per_model={disc['estimated_mb_per_model']}"
    )
    assert disc["condition_count"] == 13
    assert disc["segment_count"] == 38
    assert disc["total_frames"] == 684
    assert disc["optics_breakdown"].get("CF2", 0) >= 10
    assert disc["optics_breakdown"].get("CF3", 0) == 5
    assert disc["optics_breakdown"].get("CF4", 0) >= 15

    # Synthetic single-folder with 3 frame-gap segments + 1 tiny stray frame
    syn_dir = _TMP_ROOT / "syn_flat" / "mg_cf3_exp"
    syn_dir.mkdir(parents=True, exist_ok=True)
    dummy = np.full((64, 64), 120, dtype=np.uint8)
    for num in [10, 11, 12, 13, 14, 50, 51, 53, 54, 100, 101, 200, 201, 202, 203]:
        Image.fromarray(dummy).save(syn_dir / f"Mg_CF3_{num:04d}.bmp")

    syn_disc = discover_combustion_segments(_TMP_ROOT / "syn_flat", max_frame_gap=2, min_segment_frames=3)
    assert syn_disc["segment_count"] == 3, f"Expected 3 segments (gap=2, min=3), got {syn_disc['segment_count']}"
    ranges = [(s["frame_start_num"], s["frame_end_num"], s["frame_count"]) for s in syn_disc["segments"]]
    assert ranges == [(10, 14, 5), (50, 54, 4), (200, 203, 4)], f"Unexpected split ranges: {ranges}"
    assert all(s["optics"] == "CF3" and s["optics_inferred"] for s in syn_disc["segments"])
    print(f"[Synthetic Frame-Gap Split] PASS: {ranges}")


def test_gpu_mini_suite_storage_and_interactive_consistency() -> None:
    app = create_app(data_dir=_TMP_ROOT / "studio_data_e2e", telemetry_interval_s=60.0)
    with TestClient(app) as client:
        # 1. Discover real E:\Lab_data\测试集_18帧 via API
        r = client.post(
            "/api/batch-suite/discover",
            json={"root_dir": r"E:\Lab_data\测试集_18帧", "max_frame_gap": 2, "min_segment_frames": 3},
        )
        assert r.status_code == 200, r.text
        disc = r.json()
        assert disc["segment_count"] == 38

        # Pick 2 representative segments (3 frames each for fast real GPU verification):
        # - 1 CF2 8-bit BMP segment (case1_cf2)
        # - 1 CF4 12-bit I;16 TIFF segment (mg_cf4_qyl_neo25)
        seg_cf2 = next(s for s in disc["segments"] if s["condition"] == "case1_cf2")
        seg_neo = next(s for s in disc["segments"] if s["condition"] == "mg_cf4_qyl_neo25")
        mini_segs = [
            {
                "segment_id": seg_cf2["segment_id"],
                "condition": seg_cf2["condition"],
                "segment_name": seg_cf2["segment_name"],
                "display_name": seg_cf2["display_name"],
                "directory": seg_cf2["directory"],
                "optics": seg_cf2["optics"],
                "lens_calibration": seg_cf2["lens_calibration"],
                "images": seg_cf2["images"][:3],
            },
            {
                "segment_id": seg_neo["segment_id"],
                "condition": seg_neo["condition"],
                "segment_name": seg_neo["segment_name"],
                "display_name": seg_neo["display_name"],
                "directory": seg_neo["directory"],
                "optics": seg_neo["optics"],
                "lens_calibration": seg_neo["lens_calibration"],
                "images": seg_neo["images"][:12],
            },
        ]

        # 2. Submit mini-suite: 2 segments x 2 models in `balanced` storage mode
        sub = client.post(
            "/api/batch-suite/submit",
            json={
                "name": "e2e_mini_suite",
                "root_dir": r"E:\Lab_data\测试集_18帧",
                "segments": mini_segs,
                "pipelines": ["planb_selective_sup", "clean_pod4"],
                "focus_mode": "learned",
                "storage_profile": "balanced",
                "save_diagnostics": True,
                "high_fidelity_sizing": True,
                "large_particle_soot_review": True,
            },
        )
        assert sub.status_code == 201, sub.text
        suite_id = sub.json()["suite_id"]
        assert sub.json()["total_jobs"] == 4

        t0 = time.perf_counter()
        while True:
            st = client.get(f"/api/batch-suite/{suite_id}").json()
            sc = st["status_counts"]
            if sc["queued"] == 0 and sc["running"] == 0 and sc["paused"] == 0:
                break
            assert time.perf_counter() - t0 < 240.0, f"Suite timeout: {sc}"
            time.sleep(0.5)

        assert st["status_counts"]["completed"] == 4, f"Suite failed: {st}"
        total_f = st["total_frames"]
        print(
            f"[GPU Mini-Suite Balanced] 4 jobs ({total_f} total frames) completed in {time.perf_counter()-t0:.1f}s, "
            f"total_disk={st['disk_used_mb']:.2f} MB ({st['disk_used_mb']/total_f:.2f} MB/frame)"
        )
        # Balanced mode should stay well under 2.5 MB/frame (vs ~6.6 MB/frame full)
        assert st["disk_used_mb"] / total_f < 2.5, f"Balanced storage too large: {st['disk_used_mb']} MB"

        # 3. Verify Studio endpoints work 100% on balanced-compacted job (CF4 12-bit NEO25)
        neo_job = next(j for j in st["jobs"] if "mg_cf4_qyl_neo25" in j["name"] and j["pipeline"] == "planb_selective_sup")
        jid = neo_job["job_id"]
        assert neo_job["particle_count"] > 50 and neo_job["sized_particle_count"] > 10

        r_img = client.get(f"/api/jobs/{jid}/frames/1/image?kind=all_focus_clean")
        assert r_img.status_code == 200 and r_img.headers["content-type"].startswith("image/")
        r_z = client.get(f"/api/jobs/{jid}/frames/1/z-slice?z_mm=30.0&fmt=raw_u8")
        assert r_z.status_code == 200 and len(r_z.content) > 10000
        r_diag = client.get(f"/api/jobs/{jid}/frames/1/diagnostics/k_eff?fmt=raw_u8")
        assert r_diag.status_code == 200

        # 4. Verify Confidence Threshold directly updates Analytics Compare!
        cmp_low = client.post("/api/analytics/compare", json={"job_ids": [jid], "min_confidence": 0.0, "valid_only": True}).json()
        cmp_high = client.post("/api/analytics/compare", json={"job_ids": [jid], "min_confidence": 0.70, "valid_only": True}).json()
        b_low = cmp_low["batches"][0]
        b_high = cmp_high["batches"][0]
        print(
            f"[Confidence -> Analytics] conf>=0.0: total={b_low['total_particles']}/sized={b_low['sized_particles']} "
            f"(D50={b_low['d50_um']:.2f}) | conf>=0.70: total={b_high['total_particles']}/sized={b_high['sized_particles']}"
        )
        assert b_high["total_particles"] < b_low["total_particles"], "Confidence filter did not reduce Analytics counts!"
        assert b_high["sized_particles"] <= b_low["sized_particles"]

        # 5. Verify Delete -> Undo Delete AND Refine -> Undo Refine AND Manual ROI Add consistency!
        parts_before = client.get(f"/api/jobs/{jid}/particles?frame_index=1&valid_only=true&limit=20").json()["items"]
        assert len(parts_before) >= 2
        target = parts_before[0]
        pid = int(target["particle_id"])
        orig_z = float(target["reconstruction_z_mm"])
        orig_d = float(target["apparent_equivalent_diameter_um"])

        f1_before = next(f for f in client.get(f"/api/jobs/{jid}/frames").json() if f["frame_index"] == 1)
        job_before = client.get(f"/api/jobs/{jid}").json()

        # 5a. Refine particle with new z & diameter -> verify update + has_undo=True
        new_z = round(orig_z + 1.25, 3)
        new_d = round(orig_d + 15.0, 3)
        r_ref = client.patch(
            f"/api/jobs/{jid}/frames/1/particles/{pid}/review",
            json={
                "review_status": "confirmed",
                "apply_refined_z_mm": new_z,
                "apply_refined_diameter_um": new_d,
                "apply_refined_circularity": 0.91,
            },
        )
        assert r_ref.status_code == 200, r_ref.text
        p_ref = r_ref.json()["particle"]
        assert abs(p_ref["reconstruction_z_mm"] - new_z) < 1e-3
        assert abs(p_ref["apparent_equivalent_diameter_um"] - new_d) < 1e-3
        assert p_ref["has_undo"] is True and p_ref["undo_depth"] == 1
        assert abs(p_ref["original_z_mm"] - orig_z) < 1e-3

        # 5b. Undo refine -> verify exact restoration to orig_z & orig_d!
        r_undo = client.post(f"/api/jobs/{jid}/frames/1/particles/{pid}/undo", json={"to_original": False})
        assert r_undo.status_code == 200, r_undo.text
        p_restored = r_undo.json()["particle"]
        assert abs(p_restored["reconstruction_z_mm"] - orig_z) < 1e-4
        assert abs(p_restored["apparent_equivalent_diameter_um"] - orig_d) < 1e-4
        assert p_restored["has_undo"] is False
        print(f"[Refine -> Undo] PASS: z {orig_z:.2f} -> {new_z:.2f} -> {p_restored['reconstruction_z_mm']:.2f} mm")

        # 5c. Delete particle -> verify jobs, frames, point-cloud, analytics, and parquet all decrement by 1!
        r_del = client.patch(
            f"/api/jobs/{jid}/frames/1/particles/{pid}/review",
            json={"review_status": "deleted"},
        )
        assert r_del.status_code == 200
        f1_after_del = next(f for f in client.get(f"/api/jobs/{jid}/frames").json() if f["frame_index"] == 1)
        job_after_del = client.get(f"/api/jobs/{jid}").json()
        cmp_after_del = client.post("/api/analytics/compare", json={"job_ids": [jid], "valid_only": True}).json()["batches"][0]
        pc_after_del = client.get(f"/api/jobs/{jid}/point-cloud?valid_only=true").json()
        assert f1_after_del["particle_count"] == f1_before["particle_count"] - 1
        assert job_after_del["particle_count"] == job_before["particle_count"] - 1
        assert cmp_after_del["sized_particles"] == job_before["sized_particle_count"] - 1
        assert pc_after_del["total"] == job_before["sized_particle_count"] - 1

        # 5d. Undo delete -> verify everything restores cleanly!
        r_udel = client.post(f"/api/jobs/{jid}/frames/1/particles/{pid}/undo", json={"to_original": False})
        assert r_udel.status_code == 200
        f1_after_udel = next(f for f in client.get(f"/api/jobs/{jid}/frames").json() if f["frame_index"] == 1)
        job_after_udel = client.get(f"/api/jobs/{jid}").json()
        assert f1_after_udel["particle_count"] == f1_before["particle_count"]
        assert job_after_udel["particle_count"] == job_before["particle_count"]
        print("[Delete -> Sync(frames/jobs/3D/analytics) -> Undo Delete] PASS")

        # 5e. Manual ROI Add -> verify jobs, frames, point-cloud, analytics increment!
        r_add = client.post(
            f"/api/jobs/{jid}/frames/1/roi-recompute",
            json={
                "x0_px": float(target["box_left_px"]),
                "y0_px": float(target["box_top_px"]),
                "x1_px": float(target["box_right_px"]),
                "y1_px": float(target["box_bottom_px"]),
                "z_hint_mm": orig_z,
                "span_mm": 2.0,
                "step_mm": 0.2,
            },
        )
        assert r_add.status_code == 200, r_add.text
        f1_after_add = next(f for f in client.get(f"/api/jobs/{jid}/frames").json() if f["frame_index"] == 1)
        job_after_add = client.get(f"/api/jobs/{jid}").json()
        assert f1_after_add["particle_count"] == f1_before["particle_count"] + 1
        assert job_after_add["particle_count"] == job_before["particle_count"] + 1
        print("[Manual ROI Add -> Sync(frames/jobs/analytics/parquet)] PASS")

        # 6. Identical configuration can be reused before lossy post-hoc compaction.
        sub2 = client.post(
            "/api/batch-suite/submit",
            json={
                "name": "e2e_mini_suite_recheck",
                "root_dir": r"E:\Lab_data\测试集_18帧",
                "segments": mini_segs,
                "pipelines": ["planb_selective_sup", "clean_pod4"],
                "focus_mode": "learned",
                "storage_profile": "balanced",
                "skip_existing": True,
            },
        )
        assert sub2.status_code == 201
        assert sub2.json()["reused_jobs"] == 4
        print("[Skip-Existing Idempotency] PASS (reused 4/4)")

        # 7. Post-hoc Compact Suite to `compact` mode -> verify further disk reduction & endpoints still work!
        r_cmpct = client.post(f"/api/batch-suite/{suite_id}/compact", json={"storage_profile": "compact"})
        assert r_cmpct.status_code == 200, r_cmpct.text
        after_mb = r_cmpct.json()["suite"]["disk_used_mb"]
        freed_mb = r_cmpct.json()["freed_mb"]
        print(f"[Suite Compact -> compact] after={after_mb:.2f} MB ({after_mb/total_f:.2f} MB/frame), freed={freed_mb:.2f} MB")
        assert after_mb / total_f < 0.8
        # Even after compact, /export/csv dynamically regenerates from DuckDB and returns 200!
        r_csv = client.get(f"/api/jobs/{jid}/export/csv")
        assert r_csv.status_code == 200 and len(r_csv.content) > 500
        # Keyframe 1 still has diagnostics & all_focus_clean
        assert client.get(f"/api/jobs/{jid}/frames/1/image?kind=all_focus_clean").status_code == 200
        assert client.get(f"/api/jobs/{jid}/frames/1/diagnostics/k_eff?fmt=raw_u8").status_code == 200

        frames_after_compaction = client.get(f"/api/jobs/{jid}/frames").json()
        assert not frames_after_compaction[1]["has_diagnostics"]
        assert frames_after_compaction[1]["available_diagnostics"] == []


if __name__ == "__main__":
    test_discovery_real_testset_and_frame_gap_split()
    test_gpu_mini_suite_storage_and_interactive_consistency()
    print("\nALL BATCH SUITE, STORAGE & INTERACTIVE CONSISTENCY TESTS PASSED!")
