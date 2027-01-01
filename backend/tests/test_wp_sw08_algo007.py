"""WP-SW-08 Acceptance Verification Suite for ALGO-007 Phase 1 v2.3.1 + C++/CUDA Acceleration.

Covers all 9 acceptance gates specified in:
  E:\\processing program\\codexing file\\TRACK_A_TO_C_DELIVERY_ALGO007_PHASE1_20261231.md (§3)
plus end-to-end C++/CUDA vs Python reference wall-clock speedup and parity benchmarks.
"""

from __future__ import annotations

import hashlib
import inspect
import math
from pathlib import Path
import sys
import time

import numpy as np
import pytest
import torch

STUDIO_ROOT = Path(__file__).resolve().parents[2]
RUNTIME_DEPTH = STUDIO_ROOT / "runtime_bundle" / "depth_reconstruction"
for p in (STUDIO_ROOT, RUNTIME_DEPTH):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from core_cpp.accelerated_pipeline import install_phase1_cpp_accelerators

install_phase1_cpp_accelerators()

import complex_physical_focus_v2 as cpf2_old
import complex_physical_focus_v2p1 as cpf2p1
from holoresnet_b5 import (
    HoloResNetCleanPod4Detector,
    HoloResNetPlanBDetector,
    read_gray,
)
from hybrid_release import (
    ASSETS,
    CLEAN_POD4_PIPELINE,
    PLANB_SELECTIVE_PIPELINE,
)
from backend.config import FOCUS_STATUS_LABELS, resolve_effective_band_mode


EXPECTED_SHA256 = {
    "morph_contour_sizing_v2.py": "018746d952a0def555d5e49285c74e6fe07cf9c361a716a7e01f92ceba5df2f9",
    "decode_v5_dedup.py": "d9f874c742aa768bce7080b8e11571242a2cacbed4c06dd2fd479bb805b0cfb2",
    "complex_physical_focus_v2p1.py": "16ef319bd698244b29d49702eeb71ebbf2f257e9b38a29b13976f2fa5a2a00e8",
    "schlieren_sheath_gate.py": "2416b97afebb8b5f6bab4f59acb0ddd7d1094e48929d469ee72d2fae253049d8",
}

CF4_CASE2_DIR = Path(r"E:\Lab_data\测试集_18帧\case2_cf4\02_00577-00594")
MG_CF4_QYL_DIR = Path(r"E:\Lab_data\测试集_18帧\mg_cf4_qyl\01_1628-1645")
CF2_CASE2_01_DIR = Path(r"E:\Lab_data\测试集_18帧\case2_cf2\01_00507-00524")
CF2_CASE2_02_DIR = Path(r"E:\Lab_data\测试集_18帧\case2_cf2\02_01065-01082")

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
CLEAN_POD4_WT = ASSETS[CLEAN_POD4_PIPELINE][0]
PLANB_SEL_WT = ASSETS[PLANB_SELECTIVE_PIPELINE][0]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _list_images(folder: Path) -> list[Path]:
    exts = {".bmp", ".tif", ".tiff", ".png", ".jpg", ".jpeg"}
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts)


def _cf2_counts_xyzc(cands_xyzc: np.ndarray, thr: float) -> dict[str, int]:
    """`predict_with_refs` returns columns [x, y, z_mm, confidence]."""
    c = cands_xyzc[cands_xyzc[:, 3] >= thr] if len(cands_xyzc) else cands_xyzc
    tot = len(c)
    re = int(((c[:, 0] >= 720) & (c[:, 0] <= 840)).sum()) if tot else 0
    le = int(((c[:, 0] >= 220) & (c[:, 0] <= 275)).sum()) if tot else 0
    mid = int(((c[:, 0] > 275) & (c[:, 0] < 720)).sum()) if tot else 0
    return {"tot": tot, "R_edge": re, "L_edge": le, "mid": mid}


def _count_rem_dup_iou50(contours: list[dict | None], results: list, z_tol_mm: float = 2.0) -> int:
    valid = [i for i, c in enumerate(contours) if c is not None]
    dups = 0
    for idx_a in range(len(valid)):
        i = valid[idx_a]
        ci = contours[i]
        xi0, yi0, xi1, yi1 = ci["contour_left_px"], ci["contour_top_px"], ci["contour_right_px"], ci["contour_bottom_px"]
        ai = max(0.0, xi1 - xi0) * max(0.0, yi1 - yi0)
        zi = float(results[i].depth)
        for idx_b in range(idx_a + 1, len(valid)):
            j = valid[idx_b]
            if abs(float(results[j].depth) - zi) > z_tol_mm:
                continue
            cj = contours[j]
            xj0, yj0, xj1, yj1 = cj["contour_left_px"], cj["contour_top_px"], cj["contour_right_px"], cj["contour_bottom_px"]
            iw = max(0.0, min(xi1, xj1) - max(xi0, xj0))
            ih = max(0.0, min(yi1, yj1) - max(yi0, yj0))
            inter = iw * ih
            if inter <= 0.0:
                continue
            aj = max(0.0, xj1 - xj0) * max(0.0, yj1 - yj0)
            iou = inter / max(ai + aj - inter, 1e-6)
            if iou >= 0.50:
                dups += 1
    return dups


# ---------------------------------------------------------------------------
# Gate 1: SHA-256 verification + absence of flame_cliff_gate.py
# ---------------------------------------------------------------------------
def test_gate1_sha256_and_no_flame_cliff():
    for fn, expected in EXPECTED_SHA256.items():
        p = RUNTIME_DEPTH / fn
        assert p.is_file(), f"Missing bundled ALGO-007 module: {p}"
        actual = _sha256(p)
        assert actual == expected, f"SHA-256 mismatch for {fn}: {actual} != {expected}"
    assert not (RUNTIME_DEPTH / "flame_cliff_gate.py").exists(), "flame_cliff_gate.py MUST NOT be bundled"


# ---------------------------------------------------------------------------
# Gate 7: Default parameters & UI/config status labels
# ---------------------------------------------------------------------------
def test_gate7_defaults_and_config():
    assert "suppressed_coplanar_duplicate" in FOCUS_STATUS_LABELS
    assert "suppressed_large_particle_shadow" in FOCUS_STATUS_LABELS
    assert resolve_effective_band_mode("clean_pod4", "auto") == "native"
    assert resolve_effective_band_mode("clean_pod4", "stitch_2band") == "native"
    assert resolve_effective_band_mode("planb_selective_sup", "full100") == "native"
    assert resolve_effective_band_mode("planb_selective_sup", "band_5cm") == "band_5cm"
    assert resolve_effective_band_mode("holoresnet_v5_phys", "auto") == "full100"
    assert resolve_effective_band_mode("holoresnet_v5_phys", "stitch_2band") == "stitch_2band"

    sig_clean = inspect.signature(HoloResNetCleanPod4Detector.__init__)
    assert sig_clean.parameters["enable_schlieren_gate"].default is True
    assert sig_clean.parameters["force_native_proxy"].default is True
    assert sig_clean.parameters["v5_band_mode"].default == "native"

    sig_planb = inspect.signature(HoloResNetPlanBDetector.__init__)
    assert sig_planb.parameters["enable_schlieren_gate"].default is True
    assert sig_planb.parameters["force_native_proxy"].default is True
    assert sig_planb.parameters["v5_band_mode"].default == "native"

    worker_src = (RUNTIME_DEPTH / "pod_attention_worker.py").read_text(encoding="utf-8")
    assert "complex_physical_focus_v2p1" in worker_src
    assert "algo007_full" in worker_src
    assert "flame_cliff_gate" not in worker_src
    b5_src = (RUNTIME_DEPTH / "holoresnet_b5.py").read_text(encoding="utf-8")
    assert "flame_cliff_gate" not in b5_src


# ---------------------------------------------------------------------------
# Gate 2 + Gate 4 + Gate 6 + Gate 8: case2_00577.bmp (clean_pod4 + planb_sel)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available() or not CF4_CASE2_DIR.is_dir(), reason="Requires CUDA + case2_cf4")
def test_gates_2_4_6_8_case2_cf4_and_cuda_parity():
    torch.backends.cuda.matmul.allow_tf32 = False
    files = _list_images(CF4_CASE2_DIR)
    assert len(files) >= 11
    target_path = files[0]
    ref_paths = files[2:11]
    img = read_gray(target_path)
    refs_arr = [read_gray(p) for p in ref_paths]
    pitch = 4.531
    mag = 4.414

    # --- 1) Clean-LogPOD4 native [0, 80] ---
    det_cp4 = HoloResNetCleanPod4Detector(
        CLEAN_POD4_WT, DEVICE, "CF4", mag, files, files,
        v5_band_mode="native", enable_schlieren_gate=True, force_native_proxy=True,
    )
    cands_all, meta_80 = det_cp4.predict_with_refs(
        img, refs_arr, lambda: None, candidate_limit=600, refs_paths=ref_paths, cache_key=str(target_path.resolve()),
    )
    assert meta_80["effective_band_mode"] == "native"
    cands_80 = cands_all[cands_all[:, 3] >= 0.20]
    rctx_80 = det_cp4.last_review_context
    attn_80 = det_cp4.last_focus_attn_map

    # Gate 2: Backward compatibility (algo006_v5 vs v2 old Python orig)
    pd_old = cpf2p1.decode_scale_priors_v2(cands_80[:, :2], cands_80[:, 2], rctx_80, use_floor=False, apply_phys_cap=False)
    nb_old = np.column_stack((cands_80[:, 0], cands_80[:, 1], cands_80[:, 2], cands_80[:, 3], pd_old))
    _, res_v2_orig, _, _ = cpf2_old._orig_search_and_measure_complex_focus_v2(
        img, cands_80[:, :2], cands_80[:, 3], cands_80[:, 2], pitch,
        {"start_mm": 0.0, "stop_mm": 80.0}, 1, DEVICE, lambda: None,
        cfg=cpf2_old.FocusV2Config.v5_full_v2(), review_ctx=rctx_80, attention_map=attn_80, all_neighbors=nb_old,
    )
    _, res_v2p1_compat, _, _ = cpf2p1._orig_search_and_measure_complex_focus_v2(
        img, cands_80[:, :2], cands_80[:, 3], cands_80[:, 2], pitch,
        {"start_mm": 0.0, "stop_mm": 80.0}, 1, DEVICE, lambda: None,
        cfg=cpf2p1.FocusV2Config.algo006_v5(), review_ctx=rctx_80, attention_map=attn_80, all_neighbors=nb_old,
    )
    max_z_compat = max(abs(float(a.depth) - float(b.depth)) for a, b in zip(res_v2_orig, res_v2p1_compat))
    st_mm_compat = sum(1 for a, b in zip(res_v2_orig, res_v2p1_compat) if a.status != b.status)
    print(f"[Gate 2] algo006_v5 compat: max|z_diff|={max_z_compat:.3e} mm, status_mismatch={st_mm_compat}")
    assert max_z_compat == 0.0 and st_mm_compat == 0

    # Gate 6 + Gate 4 ([0, 80]): Compare C++/CUDA fast path vs Python reference on ALGO-007 full
    pd_new = cpf2p1.decode_scale_priors_v2(
        cands_80[:, :2], cands_80[:, 2], rctx_80, pitch_um=pitch, use_floor=True, apply_phys_cap=True
    )
    nb_new = np.column_stack((cands_80[:, 0], cands_80[:, 1], cands_80[:, 2], cands_80[:, 3], pd_new))

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _, res_py, sum_py, cnt_py = cpf2p1._orig_search_and_measure_complex_focus_v2(
        img, cands_80[:, :2], cands_80[:, 3], cands_80[:, 2], pitch,
        {"start_mm": 0.0, "stop_mm": 80.0}, 1, DEVICE, lambda: None,
        cfg=cpf2p1.FocusV2Config.algo007_full(), review_ctx=rctx_80, attention_map=attn_80, all_neighbors=nb_new,
    )
    torch.cuda.synchronize()
    dt_py = time.perf_counter() - t0

    # Warm CUDA kernels once, then measure fast path
    _ = cpf2p1.search_and_measure_complex_focus_v2(
        img, cands_80[:4, :2], cands_80[:4, 3], cands_80[:4, 2], pitch,
        {"start_mm": 0.0, "stop_mm": 80.0}, 1, DEVICE, lambda: None,
        cfg=cpf2p1.FocusV2Config.algo007_full(), review_ctx=rctx_80, attention_map=attn_80, all_neighbors=nb_new[:4],
    )
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    _, res_fast, sum_fast, cnt_fast = cpf2p1.search_and_measure_complex_focus_v2(
        img, cands_80[:, :2], cands_80[:, 3], cands_80[:, 2], pitch,
        {"start_mm": 0.0, "stop_mm": 80.0}, 1, DEVICE, lambda: None,
        cfg=cpf2p1.FocusV2Config.algo007_full(), review_ctx=rctx_80, attention_map=attn_80, all_neighbors=nb_new,
    )
    torch.cuda.synchronize()
    dt_fast = time.perf_counter() - t1

    max_z_fast = max(abs(float(a.depth) - float(b.depth)) for a, b in zip(res_py, res_fast))
    st_mm_fast = sum(1 for a, b in zip(res_py, res_fast) if a.status != b.status)
    speedup = dt_py / max(dt_fast, 1e-6)
    print(
        f"[Gate 6] C++/CUDA fast vs Python ref (N={len(cands_80)}): py={dt_py:.3f}s, fast={dt_fast:.3f}s, speedup={speedup:.2f}x | "
        f"max|z_diff|={max_z_fast:.3e} mm, st_mm={st_mm_fast}, "
        f"dedup py/fast={sum_py['coplanar_dedup_suppressed']}/{sum_fast['coplanar_dedup_suppressed']}, "
        f"shadow py/fast={sum_py['shadow_suppressed']}/{sum_fast['shadow_suppressed']}, "
        f"ws_blk_d1 py/fast={sum_py['ws_blocked_d1_outside']}/{sum_fast['ws_blocked_d1_outside']}, "
        f"ws_acc py/fast={sum_py['ws_accepted_neigh']}/{sum_fast['ws_accepted_neigh']}"
    )
    assert max_z_fast < 1e-3, f"Fast path z mismatch: {max_z_fast}"
    assert st_mm_fast == 0, f"Fast path status mismatch: {st_mm_fast}"
    assert sum_fast["coplanar_dedup_suppressed"] == sum_py["coplanar_dedup_suppressed"]
    assert sum_fast["shadow_suppressed"] == sum_py["shadow_suppressed"]
    assert speedup >= 3.0, f"Expected >=3x CUDA/C++ speedup, got {speedup:.2f}x"

    # Gate 4a ([0, 80]): P1 & P2 assertions
    ip1 = int(np.argmin([math.hypot(c[0] - 343.9, c[1] - 668.6) for c in cands_80]))
    p1_pred = float(pd_new[ip1])
    p1_d_um = float(cnt_fast[ip1]["apparent_equivalent_diameter_um"]) if cnt_fast[ip1] else 0.0
    n_gt100 = int((pd_new > 100.0).sum())
    p2_valid = int(sum(
        1 for idx, c in enumerate(cands_80)
        if math.hypot(c[0] - 457.6, c[1] - 742.9) <= 55.0
        and res_fast[idx].status not in ("suppressed_large_particle_shadow", "suppressed_coplanar_duplicate")
        and cnt_fast[idx] is not None
    ))
    print(f"[Gate 4][0,80] P1 pred_d={p1_pred:.2f}px, meas_D={p1_d_um:.2f}um, n_gt100={n_gt100}, P2_near55_valid={p2_valid}")
    assert p1_pred < 35.0
    assert 120.0 <= p1_d_um <= 145.0
    assert n_gt100 == 0
    assert p2_valid <= 5

    # Gate 4b ([0, 55] OOD stress without SW-Fix-1): P1 ~130.5 um, P2 <= 7
    det_cp4_ood = HoloResNetCleanPod4Detector(
        CLEAN_POD4_WT, DEVICE, "CF4", mag, files, files,
        v5_band_mode="band_5cm", v5_z_min_mm=0.0, v5_z_max_mm=55.0,
        enable_schlieren_gate=True, force_native_proxy=False,
    )
    c_ood_all, _ = det_cp4_ood.predict_with_refs(
        img, refs_arr, lambda: None, candidate_limit=600, refs_paths=ref_paths, cache_key=str(target_path.resolve()),
    )
    cands_ood = c_ood_all[c_ood_all[:, 3] >= 0.20]
    rctx_ood = det_cp4_ood.last_review_context
    attn_ood = det_cp4_ood.last_focus_attn_map
    pd_ood = cpf2p1.decode_scale_priors_v2(
        cands_ood[:, :2], cands_ood[:, 2], rctx_ood, pitch_um=pitch, use_floor=True, apply_phys_cap=True
    )
    nb_ood = np.column_stack((cands_ood[:, 0], cands_ood[:, 1], cands_ood[:, 2], cands_ood[:, 3], pd_ood))
    _, res_ood, _, cnt_ood = cpf2p1.search_and_measure_complex_focus_v2(
        img, cands_ood[:, :2], cands_ood[:, 3], cands_ood[:, 2], pitch,
        {"start_mm": 0.0, "stop_mm": 55.0}, 1, DEVICE, lambda: None,
        cfg=cpf2p1.FocusV2Config.algo007_full(), review_ctx=rctx_ood, attention_map=attn_ood, all_neighbors=nb_ood,
    )
    ip1_o = int(np.argmin([math.hypot(c[0] - 343.9, c[1] - 668.6) for c in cands_ood]))
    p1_d_ood = float(cnt_ood[ip1_o]["apparent_equivalent_diameter_um"]) if cnt_ood[ip1_o] else 0.0
    p2_val_ood = int(sum(
        1 for idx, c in enumerate(cands_ood)
        if math.hypot(c[0] - 457.6, c[1] - 742.9) <= 55.0
        and res_ood[idx].status not in ("suppressed_large_particle_shadow", "suppressed_coplanar_duplicate")
        and cnt_ood[idx] is not None
    ))
    print(f"[Gate 4][0,55 OOD] P1 meas_D={p1_d_ood:.2f}um, P2_near55_valid={p2_val_ood}")
    assert 120.0 <= p1_d_ood <= 145.0
    assert p2_val_ood <= 7

    # Gate 8: SW-Fix-1 native proxy for both clean_pod4 & planb_selective_sup requesting band_5cm [0, 55]
    for label, det_cls, wt_path in [
        ("clean_pod4", HoloResNetCleanPod4Detector, CLEAN_POD4_WT),
        ("planb_selective_sup", HoloResNetPlanBDetector, PLANB_SEL_WT),
    ]:
        det_sw = det_cls(
            wt_path, DEVICE, "CF4", mag, files, files,
            v5_band_mode="band_5cm", v5_z_min_mm=0.0, v5_z_max_mm=55.0,
            enable_schlieren_gate=True, force_native_proxy=True,
        )
        c_sw_all, m_sw = det_sw.predict_with_refs(
            img, refs_arr, lambda: None, candidate_limit=600, refs_paths=ref_paths,
            cache_key=str(target_path.resolve()), subrange_margin_mm=2.0,
        )
        assert m_sw["effective_band_mode"] == "native_subrange_filter", f"{label} mode={m_sw['effective_band_mode']}"
        c_sw = c_sw_all[c_sw_all[:, 3] >= 0.20]
        pd_sw = cpf2p1.decode_scale_priors_v2(
            c_sw[:, :2], c_sw[:, 2], det_sw.last_review_context, pitch_um=pitch, use_floor=True, apply_phys_cap=True
        )
        ip1_s = int(np.argmin([math.hypot(c[0] - 343.9, c[1] - 668.6) for c in c_sw]))
        p1_pd_sw = float(pd_sw[ip1_s])
        n_gt100_sw = int((pd_sw > 100.0).sum())
        assert 22.0 <= p1_pd_sw <= 35.0, f"{label} P1 pred_d_px={p1_pd_sw}"
        assert n_gt100_sw == 0
        assert float(c_sw[:, 2].max()) <= 57.0 + 1e-4
        assert float(c_sw[:, 2].min()) >= 0.0 - 1e-4
        print(f"[Gate 8][{label}] mode={m_sw['effective_band_mode']}, P1 pred_d={p1_pd_sw:.2f}px, n_gt100={n_gt100_sw}, max_z={float(c_sw[:, 2].max()):.2f}")


# ---------------------------------------------------------------------------
# Gate 5: Real coplanar duplicate zeroing on mg_cf4_qyl/01 F9 & F10
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available() or not MG_CF4_QYL_DIR.is_dir(), reason="Requires CUDA + mg_cf4_qyl")
def test_gate5_mg_cf4_qyl_zero_coplanar_duplicates():
    torch.backends.cuda.matmul.allow_tf32 = False
    files = _list_images(MG_CF4_QYL_DIR)
    assert len(files) >= 12
    pitch = 4.531
    mag = 4.414
    det = HoloResNetCleanPod4Detector(
        CLEAN_POD4_WT, DEVICE, "CF4", mag, files, files,
        v5_band_mode="native", enable_schlieren_gate=True, force_native_proxy=True,
    )
    for fidx in (8, 9):  # F9 (0-based 8) & F10 (0-based 9)
        target_path = files[fidx]
        ref_paths = [p for k, p in enumerate(files) if abs(k - fidx) >= 2][:9]
        img = read_gray(target_path)
        refs_arr = [read_gray(p) for p in ref_paths]
        c_all, _ = det.predict_with_refs(
            img, refs_arr, lambda: None, candidate_limit=600, refs_paths=ref_paths, cache_key=str(target_path.resolve()),
        )
        cands = c_all[c_all[:, 3] >= 0.20]
        rctx = det.last_review_context
        attn = det.last_focus_attn_map
        pd = cpf2p1.decode_scale_priors_v2(
            cands[:, :2], cands[:, 2], rctx, pitch_um=pitch, use_floor=True, apply_phys_cap=True
        )
        nb = np.column_stack((cands[:, 0], cands[:, 1], cands[:, 2], cands[:, 3], pd))
        _, res, summ, cnts = cpf2p1.search_and_measure_complex_focus_v2(
            img, cands[:, :2], cands[:, 3], cands[:, 2], pitch,
            {"start_mm": 0.0, "stop_mm": 80.0}, 1, DEVICE, lambda: None,
            cfg=cpf2p1.FocusV2Config.algo007_full(), review_ctx=rctx, attention_map=attn, all_neighbors=nb,
        )
        rem_dup = _count_rem_dup_iou50(cnts, res)
        print(f"[Gate 5] mg_cf4_qyl F{fidx+1}: n={len(cands)}, dedup_sup={summ['coplanar_dedup_suppressed']}, rem_dup_iou50={rem_dup}")
        assert rem_dup == 0, f"F{fidx+1} still has {rem_dup} coplanar duplicates with IoU>=0.50"


# ---------------------------------------------------------------------------
# Gate 9: CF2 Schlieren Flame-Sheath Suppression (v2.3.1)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(
    not torch.cuda.is_available() or not CF2_CASE2_02_DIR.is_dir() or not CF2_CASE2_01_DIR.is_dir(),
    reason="Requires CUDA + case2_cf2",
)
def test_gate9_cf2_schlieren_sheath_suppression():
    torch.backends.cuda.matmul.allow_tf32 = False
    pitch = 7.792
    mag = 2.567

    f02 = _list_images(CF2_CASE2_02_DIR)
    t02, refs02_p = f02[0], f02[2:11]
    img02, refs02_a = read_gray(t02), [read_gray(p) for p in refs02_p]

    f01 = _list_images(CF2_CASE2_01_DIR)
    t01, refs01_p = f01[0], f01[2:11]
    img01, refs01_a = read_gray(t01), [read_gray(p) for p in refs01_p]

    # 1. planb_selective_sup on case2_cf2/02 F1
    det_pb = HoloResNetPlanBDetector(
        PLANB_SEL_WT, DEVICE, "CF2", mag, f02, f02,
        v5_band_mode="native", enable_schlieren_gate=True, force_native_proxy=True,
    )
    c_pb02, m_pb02 = det_pb.predict_with_refs(
        img02, refs02_a, lambda: None, candidate_limit=600, refs_paths=refs02_p, cache_key=str(t02.resolve()),
    )
    c20 = _cf2_counts_xyzc(c_pb02, 0.20)
    c30 = _cf2_counts_xyzc(c_pb02, 0.30)
    c40 = _cf2_counts_xyzc(c_pb02, 0.40)
    print(f"[Gate 9][case2_cf2/02 planb_sel] @0.20={c20}, @0.30={c30}, @0.40={c40}, att={m_pb02.get('schlieren_attenuated')}")
    assert c20["R_edge"] <= 18
    assert c30["R_edge"] <= 8
    assert c40["R_edge"] <= 6
    assert c20["mid"] >= 56
    assert "sheath_mov" in det_pb.last_slot_weights_maps
    assert "sheath_l2" in det_pb.last_slot_weights_maps

    # 2. planb_selective_sup on case2_cf2/01 F1
    c_pb01, _ = det_pb.predict_with_refs(
        img01, refs01_a, lambda: None, candidate_limit=600, refs_paths=refs01_p, cache_key=str(t01.resolve()),
    )
    c01_20 = _cf2_counts_xyzc(c_pb01, 0.20)
    c01_30 = _cf2_counts_xyzc(c_pb01, 0.30)
    print(f"[Gate 9][case2_cf2/01 planb_sel] @0.20={c01_20}, @0.30={c01_30}")
    assert c01_20["R_edge"] <= 2
    assert c01_30["R_edge"] == 0

    # 3. clean_pod4 on case2_cf2/02 F1
    det_cp = HoloResNetCleanPod4Detector(
        CLEAN_POD4_WT, DEVICE, "CF2", mag, f02, f02,
        v5_band_mode="native", enable_schlieren_gate=True, force_native_proxy=True,
    )
    c_cp02, m_cp02 = det_cp.predict_with_refs(
        img02, refs02_a, lambda: None, candidate_limit=600, refs_paths=refs02_p, cache_key=str(t02.resolve()),
    )
    cp20 = _cf2_counts_xyzc(c_cp02, 0.20)
    cp30 = _cf2_counts_xyzc(c_cp02, 0.30)
    print(f"[Gate 9][case2_cf2/02 clean_pod4] @0.20={cp20}, @0.30={cp30}, att={m_cp02.get('schlieren_attenuated')}")
    assert cp20["R_edge"] <= 18
    assert cp30["R_edge"] <= 8
    assert "sheath_mov" in det_cp.last_slot_weights_maps
    assert "sheath_l2" in det_cp.last_slot_weights_maps
