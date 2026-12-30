"""TRAIN-010 Integration Suite: Plan B (3 variants) + Updated clean_pod4 & ortho_dual_pga.

Verifies:
1. All 6 bundled weights SHA-256 integrity, removal of `holoresnet_v4_raw_only` from
   dropdown roster, and backward-compatible legacy alias resolution.
2. Exact numerical parity (allow_tf32=False, max_abs_diff <= 1e-4; target 0.000e+00)
   between bundled `HoloResNetPlanBDetector` and `train_train010_planb.py` across
   all 4 optical groups (CF2, CF3, CF4, M8X) + single-frame Raw-only fallback.
3. Real combustion `1104-5-MgCF4` (`MgCF4-1735..1746`) E2E runs through FastAPI Studio
   backend for all 5 TRAIN-010 models + `planb_selective_sup` particles mode (ALGO-003/004/005)
   + `k_eff` / `alpha_pod` / `focus_attn` diagnostic map verification.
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
import types

import numpy as np
import torch

STUDIO_ROOT = Path(__file__).resolve().parents[2]
BUNDLE_DEPTH = STUDIO_ROOT / "runtime_bundle" / "depth_reconstruction"
for p in (str(STUDIO_ROOT), str(BUNDLE_DEPTH)):
    if p not in sys.path:
        sys.path.insert(0, p)

_ISOLATED_DATA_DIR = Path(tempfile.mkdtemp(prefix="studio_train010_test_"))
os.environ["HOLORESNET_STUDIO_DATA_DIR"] = str(_ISOLATED_DATA_DIR)


def _check_gate1_assets_and_roster() -> None:
    from backend.config import SUPPORTED_PIPELINES
    from backend.schemas import JobCreateRequest
    from hybrid_release import (
        CLEAN_POD4_PIPELINE,
        ORTHO_PGA_PIPELINE,
        PLANB_NESTED_PIPELINE,
        PLANB_SELECTIVE_PIPELINE,
        PLANB_SELFSUP_PIPELINE,
        V5_PHYS_PIPELINE,
        upgrade_hybrid_pipeline,
        verify_assets,
    )

    assert "holoresnet_v4_raw_only" not in SUPPORTED_PIPELINES
    assert list(SUPPORTED_PIPELINES) == [
        "planb_selective_sup",
        "planb_nested_sup",
        "planb_nested_selfsup",
        "clean_pod4",
        "ortho_dual_pga",
        "holoresnet_v5_phys",
    ]
    assert not (BUNDLE_DEPTH / "holoresnet_b5_weights" / "v4_raw_only_step400_ema.pt").exists()

    recs = verify_assets(
        PLANB_SELECTIVE_PIPELINE,
        PLANB_NESTED_PIPELINE,
        PLANB_SELFSUP_PIPELINE,
        CLEAN_POD4_PIPELINE,
        ORTHO_PGA_PIPELINE,
        V5_PHYS_PIPELINE,
    )
    assert recs[PLANB_SELECTIVE_PIPELINE]["sha256"] == "4b765454bb8a927b24952c048f5b62d3483e76ed47887d1dc8f6f88383a5543d"
    assert recs[PLANB_NESTED_PIPELINE]["sha256"] == "a386807926562d2960bffadce6dbd0e5f054df2abe36c84e91535100be420538"
    assert recs[PLANB_SELFSUP_PIPELINE]["sha256"] == "b3c1132c1611c304d3cf7f08ae36223d9477b78e5e88028fe62b56c7eeda6bfd"
    assert recs[CLEAN_POD4_PIPELINE]["sha256"] == "bf99406ba60cf1e83396bb45f6c86d5eddb981306eada0798098486dc6f9b9b3"
    assert recs[ORTHO_PGA_PIPELINE]["sha256"] == "da6dec0f7ac4e76fd53bf4dd23dafbc05fdce4719ce3faab2fcc78b084dfccb6"
    assert recs[V5_PHYS_PIPELINE]["sha256"] == "1a79662bee8b3d64051cc9e9406bd4021f351a8faa3ab45f34ffd3ebb487edae"

    assert upgrade_hybrid_pipeline("holoresnet_v4_raw_only") == "clean_pod4"
    assert upgrade_hybrid_pipeline("holoresnet_v4_dual_pga") == "ortho_dual_pga"
    assert upgrade_hybrid_pipeline("holoresnet_b5") == "clean_pod4"
    assert JobCreateRequest(pipeline="holoresnet_v4_raw_only", optics="CF4", images=["x.bmp"]).pipeline == "clean_pod4"
    assert JobCreateRequest(pipeline="holoresnet_v4_dual_pga", optics="CF4", images=["x.bmp"]).pipeline == "ortho_dual_pga"
    assert JobCreateRequest(pipeline="holoresnet_b5", optics="CF4", images=["x.bmp"]).pipeline == "clean_pod4"
    print("[GATE 1 PASS] All 6 bundled weights SHA-256 verified, v4_raw_only removed, aliases active.", flush=True)


@torch.no_grad()
def _check_gate2_planb_parity() -> dict:
    device = torch.device("cuda:0")
    data_csv = Path(r"E:\Proc_data\合成全息图\multimag_v7_full\frames12_v7_full.csv")
    assert data_csv.is_file(), f"Missing DATA-005 csv: {data_csv}"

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
    assert len(selected_anchors) == 4

    from holoresnet_b5 import HoloResNetPlanBDetector
    from hybrid_release import (
        ASSETS,
        PLANB_NESTED_PIPELINE,
        PLANB_SELECTIVE_PIPELINE,
        PLANB_SELFSUP_PIPELINE,
    )

    saved_sys_path = list(sys.path)
    if "matplotlib" not in sys.modules:
        _mpl = types.ModuleType("matplotlib")
        _mpl.use = lambda *a, **kw: None  # type: ignore[attr-defined]
        _plt = types.ModuleType("matplotlib.pyplot")
        sys.modules["matplotlib"] = _mpl
        sys.modules["matplotlib.pyplot"] = _plt
    planb_train_dir = Path(r"E:\processing program\combustion foc\hybrid_ablation\multimag_v7_planb")
    if str(planb_train_dir) not in sys.path:
        sys.path.append(str(planb_train_dir))
    import train_train010_planb as ref_mod
    sys.path[:] = saved_sys_path

    results = {}
    for arm in (PLANB_SELECTIVE_PIPELINE, PLANB_NESTED_PIPELINE, PLANB_SELFSUP_PIPELINE):
        ckpt_path = ASSETS[arm][0]
        ref_model, ref_mixer, _ = ref_mod.make_arm_modules(arm, device, load_warm=False)
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        ref_model.load_state_dict(ck["ema"], strict=True)
        ref_mixer.load_state_dict(ck["mixer_ema"], strict=True)
        ref_model.eval()
        ref_mixer.eval()

        arm_diffs = []
        # Full 4-mag parity for flagship selective_sup; CF4+M8X for nested_sup & nested_selfsup
        check_list = selected_anchors if arm == PLANB_SELECTIVE_PIPELINE else [x for x in selected_anchors if x[0] in ("CF4", "M8X")]
        for grp, anch, crows in check_list:
            pitch = float(anch["pitch"])
            mag = float(anch["magnification"])
            wl = float(anch.get("wavelength_nm", 532.0))
            z_min, z_max = ref_mod.GROUP_BANDS[grp]

            imgs_by_off = {int(r["offset"]): ref_mod.read_gray(r["observed_path"]) for r in crows}
            ao = int(anch["offset"])
            obs = imgs_by_off[ao]
            refs = [imgs_by_off[o] for o in sorted(imgs_by_off.keys()) if o != ao]

            prev_tf32 = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False
            try:
                bk = ref_mod.estimate_subspace_bank(obs, refs, device, rank_coarse=4, rank_mid=2, k_coarse=31, k_mid=21, eps=12.0)
                aug_e = {
                    "raw_img": obs,
                    "mu_log": bk["mu_log"].to(dtype=torch.float16).to(device=device, dtype=torch.float32),
                    "mode_maps": bk["mode_maps"].to(dtype=torch.float16).to(device=device, dtype=torch.float32),
                    "energy_ratios": bk["energy_ratios"].to(device=device, dtype=torch.float32),
                    "mov_leak": bk["mov_leak"].to(device=device, dtype=torch.float32),
                    "rel_base": (bk["rel_base"] * 255.0).round().clamp(0.0, 255.0).to(dtype=torch.uint8).to(device=device, dtype=torch.float32) / 255.0,
                    "mad": bk["mad"].to(dtype=torch.float16).to(device=device, dtype=torch.float32),
                    "neff_frac": (bk["neff_frac"] * 255.0).round().clamp(0.0, 255.0).to(dtype=torch.uint8).to(device=device, dtype=torch.float32) / 255.0,
                }
                rb, rv, rp, rc = ref_mod.spatial_features_v5_gpu(obs, pitch, device, group=grp, z_min_mm=z_min, z_max_mm=z_max)
                opt_v = ref_mod.optics_phys_vector(pitch, mag, wl, device=device)
                zr_t = torch.tensor([[z_min, z_max]], device=device, dtype=torch.float32)
                bg_kw, ppv_d, *_ = ref_mod._forward_planb_slot(
                    ref_mixer, aug_e, opt_v, grp, pitch, z_min, z_max, device, use_ckpt=False
                )
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = ref_model(
                        rb.unsqueeze(0), rv.unsqueeze(0),
                        raw_poly_s2=rp.unsqueeze(0), raw_cpx_s2=rc.unsqueeze(0),
                        optics=opt_v, z_range=zr_t, return_aux=False, return_gate_maps=False, **bg_kw,
                    )
                ref_cands = ref_mod.decode_phys_v5(
                    out, raw_vol_s2=rv.unsqueeze(0), prop_vol_s2=ppv_d,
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

            det = HoloResNetPlanBDetector(ckpt_path, device, grp, mag, [], [], v5_band_mode="native")
            det.pitch = pitch  # Match exact CSV-rounded pitch string (e.g. 9.615385 vs 20/2.08)
            studio_xyzc, _meta = det.predict_with_refs(obs, refs, lambda: None, candidate_limit=600)
            assert studio_xyzc.shape == ref_xyzc.shape, f"[{arm}/{grp}] shape mismatch: {studio_xyzc.shape} vs {ref_xyzc.shape}"
            max_diff = float(np.max(np.abs(studio_xyzc - ref_xyzc))) if len(ref_xyzc) else 0.0
            assert max_diff <= 1e-4, f"[{arm}/{grp}] max_abs_diff={max_diff:.6e} > 1e-4!"
            arm_diffs.append({"group": grp, "clip_id": anch["clip_id"], "n_cands": int(len(ref_xyzc)), "max_abs_diff": max_diff})
            print(f"  [PARITY] {arm:21s} | {grp:3s} ({anch['clip_id']}) | n={len(ref_xyzc):3d} | max_abs_diff={max_diff:.3e}", flush=True)

            if grp == "CF4" and arm == PLANB_SELECTIVE_PIPELINE:
                raw_xyzc, raw_meta = det.predict_with_refs(obs, [], lambda: None, candidate_limit=350)
                assert raw_xyzc.ndim == 2 and raw_xyzc.shape[1] == 4 and len(raw_xyzc) > 0
                print(f"  [RAW-FALLBACK] {arm:21s} | CF4 no-refs -> {len(raw_xyzc)} cands | mode={raw_meta['mode']}", flush=True)

            del det
            torch.cuda.empty_cache()

        del ref_model, ref_mixer
        torch.cuda.empty_cache()
        results[arm] = arm_diffs

    print("[GATE 2 PASS] Plan B allow_tf32=False parity & single-frame fallback verified!", flush=True)
    return results


def _check_gate3_mgcf4_e2e_smoke() -> dict:
    from fastapi.testclient import TestClient
    from backend.app import create_app

    mg_dir = Path(r"E:\Lab_data\1104_千眼狼_s15_neo25\1104-5-MgCF4")
    all_mg = sorted(mg_dir.glob("MgCF4-*.tiff"))
    seq12 = all_mg[335:347]  # MgCF4-1735..1746 combustion benchmark
    assert len(seq12) == 12
    img_strs = [str(p.resolve()) for p in seq12]
    mask_ref = str((mg_dir / "MgCF4-1400.tiff").resolve())

    app = create_app(data_dir=_ISOLATED_DATA_DIR, telemetry_interval_s=5.0)
    out_summary = {}
    with TestClient(app) as client:
        pipes = client.get("/api/system/capabilities").json()["pipelines"]
        assert pipes == [
            "planb_selective_sup",
            "planb_nested_sup",
            "planb_nested_selfsup",
            "clean_pod4",
            "ortho_dual_pga",
            "holoresnet_v5_phys",
        ], pipes

        runs = [
            ("planb_selective_learned", "planb_selective_sup", "learned"),
            ("planb_selective_particles", "planb_selective_sup", "particles"),
            ("planb_nested_learned", "planb_nested_sup", "learned"),
            ("planb_selfsup_learned", "planb_nested_selfsup", "learned"),
            ("clean_pod4_t010_learned", "clean_pod4", "learned"),
            ("ortho_dual_pga_t010_learned", "ortho_dual_pga", "learned"),
        ]
        for label, pipe, fmode in runs:
            t0 = time.perf_counter()
            r_create = client.post(
                "/api/jobs",
                json={
                    "name": f"t010_{label}",
                    "pipeline": pipe,
                    "optics": "CF4",
                    "images": img_strs[4:7],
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
                },
            )
            assert r_create.status_code == 201, f"{label} create failed: {r_create.text}"
            jid = r_create.json()["job_id"]
            job = None
            for _ in range(360):
                job = client.get(f"/api/jobs/{jid}").json()
                if job["status"] in ("completed", "failed", "cancelled"):
                    break
                time.sleep(0.5)
            assert job is not None and job["status"] == "completed", f"{label} failed: {job}"
            elapsed = time.perf_counter() - t0

            frames = client.get(f"/api/jobs/{jid}/frames").json()
            assert len(frames) == 3
            diags = frames[0]["available_diagnostics"]
            if pipe.startswith("planb_"):
                assert {"alpha_pod", "k_eff", "focus_attn"}.issubset(set(diags)), diags
                for dn in ("alpha_pod", "k_eff", "focus_attn"):
                    rd = client.get(f"/api/jobs/{jid}/frames/1/diagnostics/{dn}?fmt=raw_u8&full_res=true")
                    assert rd.status_code == 200, f"{label} diag {dn} failed: {rd.status_code}"
            elif pipe == "ortho_dual_pga":
                assert {"alpha_pod", "alpha_static", "focus_attn", "w_pod", "w_static", "w_raw"}.issubset(set(diags)), diags
            else:
                assert "focus_attn" in diags, diags

            p_cnt = int(job["particle_count"])
            s_cnt = int(job["sized_particle_count"])
            rec = {
                "elapsed_s": round(elapsed, 2),
                "sec_per_frame": round(elapsed / 3.0, 2),
                "particles": p_cnt,
                "sized": s_cnt,
                "sizing_rate_pct": round(100.0 * s_cnt / max(1, p_cnt), 1),
                "d50_um": round(float(job["d50_um"]), 2) if job["d50_um"] is not None else None,
                "smd_d32_um": round(float(job["smd_d32_um"]), 2) if job["smd_d32_um"] is not None else None,
                "diagnostics": diags,
            }
            out_summary[label] = rec
            print(
                f"  [SMOKE PASS] {label:28s} | {rec['elapsed_s']:5.2f}s ({rec['sec_per_frame']:.2f} s/f) | "
                f"P={p_cnt:4d} sized={s_cnt:3d} ({rec['sizing_rate_pct']:4.1f}%) | "
                f"D50={rec['d50_um']} SMD={rec['smd_d32_um']} um | diags={diags}",
                flush=True,
            )

    print("[GATE 3 PASS] All 5 TRAIN-010 models E2E MgCF4 combustion smoke PASSED!", flush=True)
    return out_summary


def main() -> None:
    try:
        _check_gate1_assets_and_roster()
        parity = _check_gate2_planb_parity()
        smoke = _check_gate3_mgcf4_e2e_smoke()
        print("\n=== TRAIN-010 INTEGRATION SUMMARY ===")
        print(json.dumps({"parity": parity, "mgcf4_smoke": smoke}, ensure_ascii=False, indent=2))
    finally:
        shutil.rmtree(_ISOLATED_DATA_DIR, ignore_errors=True)


if __name__ == "__main__":
    main()
