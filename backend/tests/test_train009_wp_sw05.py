"""WP-SW-05 Acceptance Suite: TRAIN-009 (`ortho_dual_pga` & `clean_pod4`) Parity + MgCF4 E2E Smoke.

Verifies:
1. Bundled runtime_bundle SHA-256 integrity & legacy pipeline alias mapping.
2. Exact numerical parity (allow_tf32=False, max_abs_diff <= 1e-4; target 0.000e+00)
   between bundled Studio detectors and `train_v7_ortho.py` across 4 DATA-005 test
   anchors (1 per optical group: CF2, CF3, CF4, M8X) + single-frame Raw fallback.
3. Real experimental 12-frame `1104-5-MgCF4` E2E runs through FastAPI Studio backend
   for BOTH `ortho_dual_pga` and `clean_pod4` in `learned` and `particles` modes
   with ALGO-003 LP-SRV v2 + ALGO-004 A3c + ALGO-005 S3 v2 + diagnostics verification.
"""

from __future__ import annotations

import csv
from collections import defaultdict
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np
import torch

STUDIO_ROOT = Path(__file__).resolve().parents[2]
BUNDLE_DEPTH = STUDIO_ROOT / "runtime_bundle" / "depth_reconstruction"
for p in (str(STUDIO_ROOT), str(BUNDLE_DEPTH)):
    if p not in sys.path:
        sys.path.insert(0, p)

# Isolate DuckDB/runs from any live Studio desktop instance BEFORE any `backend.*` import
_ISOLATED_TEST_DATA_DIR = Path(tempfile.mkdtemp(prefix="studio_wp_sw05_smoke_"))
os.environ["HOLORESNET_STUDIO_DATA_DIR"] = str(_ISOLATED_TEST_DATA_DIR)


def _check_gate1_assets_and_aliases() -> None:
    from backend.schemas import JobCreateRequest
    from hybrid_release import (
        B5_PIPELINE,
        CLEAN_POD4_PIPELINE,
        ORTHO_PGA_PIPELINE,
        V4_PGA_PIPELINE,
        V4_RAW_PIPELINE,
        V5_PHYS_PIPELINE,
        upgrade_hybrid_pipeline,
        verify_assets,
    )

    recs = verify_assets(
        ORTHO_PGA_PIPELINE,
        CLEAN_POD4_PIPELINE,
        V5_PHYS_PIPELINE,
        V4_RAW_PIPELINE,
        V4_PGA_PIPELINE,
        B5_PIPELINE,
    )
    assert recs[ORTHO_PGA_PIPELINE]["sha256"] == "8e4afce12d8fb7be6ab3b0117028ed635f89c8594ca4cfc1c2d96aa01dd2c6a4"
    assert recs[CLEAN_POD4_PIPELINE]["sha256"] == "f4aa2e8e689a6b06fddf796e6ce22ffe6638e9e7df808682ec16d69755e9ebbc"
    assert recs[V5_PHYS_PIPELINE]["sha256"] == "1a79662bee8b3d64051cc9e9406bd4021f351a8faa3ab45f34ffd3ebb487edae"
    assert recs[V4_RAW_PIPELINE]["sha256"] == "57ce471539552a50481d5b64a7835df9ec47a49f3fa6e2f512794b7251eba604"

    assert upgrade_hybrid_pipeline("holoresnet_v4_dual_pga") == "ortho_dual_pga"
    assert upgrade_hybrid_pipeline("holoresnet_b5") == "clean_pod4"
    assert upgrade_hybrid_pipeline("holoresnet_v5_phys") == "holoresnet_v5_phys"
    assert upgrade_hybrid_pipeline("holoresnet_v4_raw_only") == "holoresnet_v4_raw_only"

    req_old_pga = JobCreateRequest(pipeline="holoresnet_v4_dual_pga", optics="CF4", images=["dummy.bmp"])
    assert req_old_pga.pipeline == "ortho_dual_pga"
    req_old_b5 = JobCreateRequest(pipeline="holoresnet_b5", optics="CF4", images=["dummy.bmp"])
    assert req_old_b5.pipeline == "clean_pod4"
    print("[GATE 1 PASS] All 4 bundled weights SHA-256 verified & legacy aliases mapped cleanly.", flush=True)


@torch.no_grad()
def _check_gate2_4frame_parity() -> dict:
    """Compare bundled Studio detectors vs `train_v7_ortho.py` on 4 DATA-005 test anchors."""
    device = torch.device("cuda:0")
    data_csv = Path(r"E:\Proc_data\合成全息图\multimag_v7_full\frames12_v7_full.csv")
    assert data_csv.is_file(), f"Missing DATA-005 csv: {data_csv}"

    # Load 1 test anchor clip per optical group (CF2, CF3, CF4, M8X)
    with data_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    clips = defaultdict(list)
    for r in rows:
        clips[r["clip_id"]].append(r)
    for k in clips:
        clips[k].sort(key=lambda r: int(r["offset"]))

    selected_anchors = []
    for grp in ("CF2", "CF3", "CF4", "M8X"):
        for cid, crows in sorted(clips.items()):
            if crows[0]["split"] == "test" and crows[0]["optical_group"] == grp:
                anch = next((r for r in crows if r["role"] == "target_anchor"), None)
                if anch is not None:
                    selected_anchors.append((grp, anch, crows))
                    break
    assert len(selected_anchors) == 4, f"Expected 4 test anchors, found {len(selected_anchors)}"

    # Import bundled Studio detectors BEFORE importing train_v7_ortho (which mutates sys.path)
    from holoresnet_b5 import (
        HoloResNetCleanPod4Detector,
        HoloResNetOrthoDualPGADetector,
    )
    from hybrid_release import ASSETS, CLEAN_POD4_PIPELINE, ORTHO_PGA_PIPELINE

    # Import reference train_v7_ortho functions cleanly (read-only, restore sys.path after)
    saved_sys_path = list(sys.path)
    if "matplotlib" not in sys.modules:
        import types
        _mpl = types.ModuleType("matplotlib")
        _mpl.use = lambda *a, **kw: None  # type: ignore[attr-defined]
        _plt = types.ModuleType("matplotlib.pyplot")
        sys.modules["matplotlib"] = _mpl
        sys.modules["matplotlib.pyplot"] = _plt
    ortho_train_dir = Path(r"E:\processing program\combustion foc\hybrid_ablation\multimag_v7_ortho")
    if str(ortho_train_dir) not in sys.path:
        sys.path.append(str(ortho_train_dir))
    import train_v7_ortho as ref_mod
    sys.path[:] = saved_sys_path

    results = {}
    for arm, det_cls, asset_key in (
        ("ortho_dual_pga", HoloResNetOrthoDualPGADetector, ORTHO_PGA_PIPELINE),
        ("clean_pod4", HoloResNetCleanPod4Detector, CLEAN_POD4_PIPELINE),
    ):
        ckpt_path = ASSETS[asset_key][0]
        # Reference model from train_v7_ortho.py
        ref_model = ref_mod.make_model_for_arm(arm, device, load_warm=False).eval()
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        ref_model.load_state_dict(ck["ema"], strict=True)

        arm_diffs = []
        for grp, anch, crows in selected_anchors:
            pitch = float(anch["pitch"])
            mag = float(anch["magnification"])
            wl = float(anch.get("wavelength_nm", 532.0))
            z_min, z_max = ref_mod.GROUP_BANDS[grp]

            imgs_by_off = {int(r["offset"]): ref_mod.read_gray(r["observed_path"]) for r in crows}
            ao = int(anch["offset"])
            obs = imgs_by_off[ao]
            refs = [imgs_by_off[o] for o in sorted(imgs_by_off.keys()) if o != ao]

            # --- Reference path (exact train_v7_ortho._eval_split + cache quantization) ---
            prev_tf32 = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False
            try:
                res_bg = ref_mod.estimate_clean_logpod4(obs, refs, device, rank=4, k_lp=31)
                nb = res_bg["naive_bg"].to(dtype=torch.float16).to(device=device, dtype=torch.float32)
                pb = res_bg["pod"]["bg"].to(dtype=torch.float16).to(device=device, dtype=torch.float32)
                pr = (res_bg["pod"]["reliability"] * 255.0).round().clamp(0.0, 255.0).to(dtype=torch.uint8).to(device=device, dtype=torch.float32) / 255.0
                mad_t = res_bg["phys_aux"]["mad"].to(dtype=torch.float16).to(device=device, dtype=torch.float32)
                neff_t = (res_bg["phys_aux"]["n_eff_frac"] * 255.0).round().clamp(0.0, 255.0).to(dtype=torch.uint8).to(device=device, dtype=torch.float32) / 255.0

                rb, rv, rp, rc = ref_mod.spatial_features_v5_gpu(obs, pitch, device, group=grp, z_min_mm=z_min, z_max_mm=z_max)
                bg_in, spv_d, ppv_d, _ = ref_mod._build_ortho_inputs(
                    arm, obs, nb, pb, pr, mad_t, neff_t, grp, pitch, z_min, z_max, device, drop_mode="both"
                )
                opt_v = ref_mod.optics_phys_vector(pitch, mag, wl, device=device)
                zr_t = torch.tensor([[z_min, z_max]], device=device, dtype=torch.float32)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = ref_model(
                        rb.unsqueeze(0), rv.unsqueeze(0),
                        raw_poly_s2=rp.unsqueeze(0), raw_cpx_s2=rc.unsqueeze(0),
                        optics=opt_v, z_range=zr_t, return_aux=False,
                        return_gate_maps=(arm == "ortho_dual_pga"), **bg_in,
                    )
                prop_dec = ref_mod._blend_prop_dec(spv_d, ppv_d, out.get("gate_maps"))
                ref_cands = ref_mod.decode_phys_v5(
                    out, raw_vol_s2=rv.unsqueeze(0), prop_vol_s2=prop_dec,
                    pitch_um=pitch, z_min_mm=z_min, z_max_mm=z_max,
                    limit=600, halo_dedup=True, vote_boost=0.0,
                )
                h, w = obs.shape
                valid = (
                    np.isfinite(ref_cands[:, :4]).all(axis=1)
                    & (ref_cands[:, 2] > -1e8)
                    & ((ref_cands[:, :2] >= 0) & (ref_cands[:, :2] < [w, h])).all(axis=1)
                )
                ref_xyzc = ref_cands[valid][:, [0, 1, 3, 2]]
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32

            # --- Bundled Studio Adapter path ---
            det = det_cls(ckpt_path, device, grp, mag, [], [], v5_band_mode="native")
            studio_xyzc, meta = det.predict_with_refs(obs, refs, lambda: None, candidate_limit=600)

            assert studio_xyzc.shape == ref_xyzc.shape, (
                f"[{arm}/{grp}] shape mismatch: studio={studio_xyzc.shape} vs ref={ref_xyzc.shape}"
            )
            max_diff = float(np.max(np.abs(studio_xyzc - ref_xyzc))) if len(ref_xyzc) else 0.0
            assert max_diff <= 1e-4, f"[{arm}/{grp}] max_abs_diff={max_diff:.6e} > 1e-4!"
            arm_diffs.append({"group": grp, "clip_id": anch["clip_id"], "n_cands": int(len(ref_xyzc)), "max_abs_diff": max_diff})
            print(f"  [PARITY] {arm:15s} | {grp:3s} ({anch['clip_id']}) | n={len(ref_xyzc):3d} | max_abs_diff={max_diff:.3e}", flush=True)

            # Verify single-frame raw-only fallback (no refs) on first group
            if grp == "CF4":
                raw_xyzc, raw_meta = det.predict_with_refs(obs, [], lambda: None, candidate_limit=350)
                assert raw_xyzc.ndim == 2 and raw_xyzc.shape[1] == 4 and len(raw_xyzc) > 0
                print(f"  [RAW-FALLBACK] {arm:15s} | CF4 no-refs -> {len(raw_xyzc)} cands | mode={raw_meta['mode']}", flush=True)

            del det
            torch.cuda.empty_cache()

        del ref_model
        torch.cuda.empty_cache()
        results[arm] = arm_diffs

    print("[GATE 2 PASS] 4-frame allow_tf32=False numerical parity & raw-only fallback verified!", flush=True)
    return results


def _check_gate3_mgcf4_e2e_smoke() -> dict:
    """Run real 12-frame 1104-5-MgCF4 through FastAPI Studio backend with ALGO-003/004/005."""
    tmp_data_dir = _ISOLATED_TEST_DATA_DIR
    try:
        from fastapi.testclient import TestClient
        from backend.app import create_app

        mg_dir = Path(r"E:\Lab_data\1104_千眼狼_s15_neo25\1104-5-MgCF4")
        all_mg_files = sorted(mg_dir.glob("MgCF4-*.tiff"))
        # Canonical 12-frame MgCF4 combustion benchmark (MgCF4-1735..1746, start_index=335)
        mg_files = all_mg_files[335:347]
        assert len(mg_files) == 12, f"Expected 12 MgCF4 combustion frames, got {len(mg_files)}"
        img_strs = [str(p.resolve()) for p in mg_files]
        mask_ref = str((mg_dir / "MgCF4-1400.tiff").resolve())

        app = create_app(data_dir=tmp_data_dir, telemetry_interval_s=5.0)
        summary_out = {}
        with TestClient(app) as client:
            r_cap = client.get("/api/system/capabilities")
            assert r_cap.status_code == 200
            pipes = r_cap.json()["pipelines"]
            assert pipes == ["ortho_dual_pga", "clean_pod4", "holoresnet_v5_phys", "holoresnet_v4_raw_only"], pipes
            print(f"[API CAPABILITIES] pipelines={pipes}", flush=True)

            runs = [
                ("ortho_dual_pga_learned_12f", "ortho_dual_pga", "learned", img_strs),
                ("ortho_dual_pga_particles_3f", "ortho_dual_pga", "particles", img_strs[4:7]),
                ("clean_pod4_learned_12f", "clean_pod4", "learned", img_strs),
                ("clean_pod4_particles_3f", "clean_pod4", "particles", img_strs[4:7]),
            ]
            for label, pipe, fmode, run_imgs in runs:
                t0 = time.perf_counter()
                payload = {
                    "name": f"wp_sw05_{label}",
                    "pipeline": pipe,
                    "optics": "CF4",
                    "images": run_imgs,
                    "temporal_context": img_strs,
                    "substrate_mode": "frame",
                    "mask_reference": mask_ref,
                    "physical_focus": {
                        "mode": fmode,
                        "start_mm": 0.0,
                        "stop_mm": 100.0 if fmode == "particles" else 80.0,
                        "coarse_step_mm": 1.0,
                        "fine_step_mm": 0.1,
                        "detector_confidence": 0.05,
                    },
                    "v5_band_mode": "full100",
                    "save_diagnostics": True,
                    "high_fidelity_sizing": True,
                    "complex_physical_focus": True,
                    "morph_contour_sizing": True,
                    "large_particle_soot_review": True,
                }
                r_create = client.post("/api/jobs", json=payload)
                assert r_create.status_code == 201, f"{label} create failed: {r_create.text}"
                jid = r_create.json()["job_id"]

                # Poll until completion
                deadline = time.perf_counter() + 420.0
                job_data = None
                while time.perf_counter() < deadline:
                    rj = client.get(f"/api/jobs/{jid}")
                    assert rj.status_code == 200
                    job_data = rj.json()
                    if job_data["status"] in ("completed", "failed", "cancelled"):
                        break
                    time.sleep(0.5)
                assert job_data is not None and job_data["status"] == "completed", (
                    f"{label} did not complete: {job_data}"
                )
                elapsed = time.perf_counter() - t0

                r_frames = client.get(f"/api/jobs/{jid}/frames")
                assert r_frames.status_code == 200
                frames = r_frames.json()
                assert len(frames) == len(run_imgs)
                avail_diags = frames[0]["available_diagnostics"]

                if pipe == "ortho_dual_pga":
                    expected = {"alpha_pod", "alpha_static", "focus_attn", "w_raw", "w_static", "w_pod"}
                    assert expected.issubset(set(avail_diags)), f"Missing ortho diags: {avail_diags}"
                    for dname in ("alpha_pod", "alpha_static", "focus_attn", "w_pod", "w_static", "w_raw"):
                        rd = client.get(f"/api/jobs/{jid}/frames/1/diagnostics/{dname}?fmt=raw_u8&full_res=true")
                        assert rd.status_code == 200, f"Diag {dname} failed: {rd.status_code}"
                else:
                    assert "focus_attn" in avail_diags, f"Missing focus_attn in clean_pod4: {avail_diags}"
                    rd = client.get(f"/api/jobs/{jid}/frames/1/diagnostics/focus_attn?fmt=raw_u8&full_res=true")
                    assert rd.status_code == 200

                p_cnt = int(job_data["particle_count"])
                s_cnt = int(job_data["sized_particle_count"])
                s_rate = 100.0 * s_cnt / max(1, p_cnt)
                rec = {
                    "frames": len(run_imgs),
                    "elapsed_s": round(elapsed, 2),
                    "sec_per_frame": round(elapsed / len(run_imgs), 3),
                    "particles": p_cnt,
                    "sized": s_cnt,
                    "sizing_rate_pct": round(s_rate, 1),
                    "d50_um": round(float(job_data["d50_um"]), 2) if job_data["d50_um"] is not None else None,
                    "smd_d32_um": round(float(job_data["smd_d32_um"]), 2) if job_data["smd_d32_um"] is not None else None,
                    "diagnostics": avail_diags,
                }
                summary_out[label] = rec
                print(
                    f"  [SMOKE PASS] {label:28s} | {rec['elapsed_s']:5.2f}s ({rec['sec_per_frame']:.2f} s/f) | "
                    f"P={p_cnt} sized={s_cnt} ({s_rate:.1f}%) | D50={rec['d50_um']} SMD={rec['smd_d32_um']} um | "
                    f"diags={avail_diags}",
                    flush=True,
                )

            # Verify legacy alias job submission works cleanly too (1-frame fast check)
            r_alias = client.post(
                "/api/jobs",
                json={
                    "name": "wp_sw05_legacy_alias_check",
                    "pipeline": "holoresnet_v4_dual_pga",
                    "optics": "CF4",
                    "images": img_strs[:1],
                    "temporal_context": img_strs,
                    "substrate_mode": "frame",
                    "mask_reference": mask_ref,
                    "physical_focus": {"mode": "learned"},
                },
            )
            assert r_alias.status_code == 201, r_alias.text
            assert r_alias.json()["pipeline"] == "ortho_dual_pga"
            ajid = r_alias.json()["job_id"]
            for _ in range(120):
                st = client.get(f"/api/jobs/{ajid}").json()["status"]
                if st in ("completed", "failed", "cancelled"):
                    break
                time.sleep(0.5)
            assert st == "completed", f"Legacy alias job failed: {st}"
            print("[ALIAS PASS] Legacy pipeline 'holoresnet_v4_dual_pga' -> 'ortho_dual_pga' completed cleanly.", flush=True)

        print("[GATE 3 PASS] Real MgCF4 12-frame E2E smoke (ALGO-003/004/005 + diagnostics) PASSED!", flush=True)
        return summary_out
    finally:
        shutil.rmtree(tmp_data_dir, ignore_errors=True)


def main() -> None:
    _check_gate1_assets_and_aliases()
    parity = _check_gate2_4frame_parity()
    smoke = _check_gate3_mgcf4_e2e_smoke()
    print("\n=== WP-SW-05 SUMMARY ===")
    print(json.dumps({"parity": parity, "mgcf4_smoke": smoke}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
