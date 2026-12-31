"""Verify automatic GPU VRAM tiering (8/12/16/24 GB+) and numerical parity across batch tiers."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

STUDIO_ROOT = Path(__file__).resolve().parents[2]
BUNDLE_DR = STUDIO_ROOT / "runtime_bundle" / "depth_reconstruction"
for p in (STUDIO_ROOT, BUNDLE_DR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from core_cpp.gpu_vram_profile import build_profile_for_vram, get_gpu_vram_profile
import holoresnet_b5 as hb5


def test_vram_tier_profiles():
    p24 = build_profile_for_vram(24 * 1024 ** 3, device_name="RTX 5090")
    assert p24.tier == "high_24g_plus"
    assert p24.asm_intensity_batch_size == 24
    assert p24.complex_asm_batch_size == 8
    assert p24.pytorch_cache_watermark_bytes == 12 * 1024 ** 3
    assert p24.crop_batch_sizes == (384, 192, 96)

    p16 = build_profile_for_vram(16 * 1024 ** 3, device_name="RTX 4080")
    assert p16.tier == "mid_high_16g"
    assert p16.asm_intensity_batch_size == 16
    assert p16.complex_asm_batch_size == 6
    assert p16.pytorch_cache_watermark_bytes == int(16 * 1024 ** 3 * 0.40)

    p12 = build_profile_for_vram(12 * 1024 ** 3, device_name="RTX 3060 12G")
    assert p12.tier == "mid_12g"
    assert p12.asm_intensity_batch_size == 12
    assert p12.complex_asm_batch_size == 4
    assert p12.pytorch_cache_watermark_bytes == int(12 * 1024 ** 3 * 0.25)
    assert p12.crop_batch_sizes == (256, 128, 64)

    p8 = build_profile_for_vram(8 * 1024 ** 3, device_name="RTX 4060 8G")
    assert p8.tier == "low_8g"
    assert p8.asm_intensity_batch_size == 6
    assert p8.complex_asm_batch_size == 2
    assert p8.pytorch_cache_watermark_bytes == 0
    assert p8.crop_batch_sizes == (128, 64, 32)


def test_env_override_and_b5_watermark():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for device watermark check")
    dev = torch.device("cuda:0")
    orig = os.environ.get("HOLORESNET_GPU_VRAM_GIB")
    try:
        for gib_str, exp_tier, exp_bs, exp_wm_zero in [
            ("8", "low_8g", 2, True),
            ("12", "mid_12g", 4, False),
            ("16", "mid_high_16g", 6, False),
            ("24", "high_24g_plus", 8, False),
        ]:
            os.environ["HOLORESNET_GPU_VRAM_GIB"] = gib_str
            prof = get_gpu_vram_profile(dev)
            assert prof.tier == exp_tier
            assert prof.complex_asm_batch_size == exp_bs
            wm = hb5._cuda_empty_cache_watermark_bytes(dev)
            assert (wm == 0) == exp_wm_zero
            assert wm == prof.pytorch_cache_watermark_bytes
    finally:
        if orig is None:
            os.environ.pop("HOLORESNET_GPU_VRAM_GIB", None)
        else:
            os.environ["HOLORESNET_GPU_VRAM_GIB"] = orig


def test_8gb_vs_24gb_complex_focus_v2_parity():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for GPU parity check")
    mg_dir = Path(r"E:\Lab_data\测试集_18帧\mg_cf4_qyl\01_1628-1645")
    cf4_calib = STUDIO_ROOT / "runtime_bundle" / "calibrations" / "CF4" / "run_002" / "lens_calibration.json"
    w_planb = BUNDLE_DR / "holoresnet_b5_weights" / "v5_planb_selective_sup_step400_ema.pt"
    if not (mg_dir.is_dir() and cf4_calib.is_file() and w_planb.is_file()):
        pytest.skip("Real CF4 test frame or weight missing")

    from calibration_profile import resolve_hybrid_optics
    from core_cpp.gpu_complex_focus_v2 import search_and_measure_complex_focus_v2_fast
    import complex_physical_focus_v2 as cpf2
    from pod_attention_inference import read_gray

    dev = torch.device("cuda:0")
    opt = resolve_hybrid_optics("CF4", None, str(cf4_calib))
    mag = float(opt.magnification)
    pitch = float(opt.pitch_um)
    imgs = sorted(p for p in mg_dir.iterdir() if p.suffix.lower() in (".tif", ".tiff", ".bmp", ".png"))
    f10 = imgs[9]
    gray = read_gray(f10)

    with torch.inference_mode():
        det = hb5.HoloResNetPlanBDetector(w_planb, dev, "CF4", mag, imgs, imgs)
        cands, _ = det.predict(f10, gray, lambda: None)
        rctx = det.last_review_context
        attn = det.last_focus_attn_map
        del det

        # Test first 60 particles under simulated 24 GB (batch=8) vs simulated 8 GB (batch=2)
        sub = cands[:60]
        centers = sub[:, :2].astype(np.float64)
        conf = sub[:, 3].astype(np.float64)
        coarse = sub[:, 2].astype(np.float64)
        pred_d = cpf2.decode_scale_priors_v2(centers, coarse, rctx)
        all_nb = np.column_stack((centers[:, 0], centers[:, 1], coarse, conf, pred_d)).astype(np.float64)
        scan = {"mode": "particles", "start_mm": 0.0, "stop_mm": 100.0}

        orig = os.environ.get("HOLORESNET_GPU_VRAM_GIB")
        try:
            os.environ["HOLORESNET_GPU_VRAM_GIB"] = "24"
            _, res24, _, cnt24, _ = search_and_measure_complex_focus_v2_fast(
                gray, centers, conf, coarse, pitch, scan, 1, dev, lambda: None,
                cfg=cpf2.FocusV2Config.v5_full_v2(), review_ctx=rctx, attention_map=attn,
                all_neighbors=all_nb, use_morph_segmenter=True, return_review_bodies=True,
            )
            os.environ["HOLORESNET_GPU_VRAM_GIB"] = "8"
            _, res8, _, cnt8, _ = search_and_measure_complex_focus_v2_fast(
                gray, centers, conf, coarse, pitch, scan, 1, dev, lambda: None,
                cfg=cpf2.FocusV2Config.v5_full_v2(), review_ctx=rctx, attention_map=attn,
                all_neighbors=all_nb, use_morph_segmenter=True, return_review_bodies=True,
            )
        finally:
            if orig is None:
                os.environ.pop("HOLORESNET_GPU_VRAM_GIB", None)
            else:
                os.environ["HOLORESNET_GPU_VRAM_GIB"] = orig

    z24 = np.array([r.depth for r in res24], dtype=np.float64)
    z8 = np.array([r.depth for r in res8], dtype=np.float64)
    max_z_diff = float(np.max(np.abs(z24 - z8)))
    status_mismatch = sum(r1.status != r2.status for r1, r2 in zip(res24, res8, strict=True))
    valid_mismatch = sum((c1 is None) != (c2 is None) for c1, c2 in zip(cnt24, cnt8, strict=True))
    d_diffs = [
        abs(float(c1["apparent_equivalent_diameter_um"]) - float(c2["apparent_equivalent_diameter_um"]))
        for c1, c2 in zip(cnt24, cnt8, strict=True)
        if c1 is not None and c2 is not None
    ]
    max_d_diff = max(d_diffs) if d_diffs else 0.0
    assert max_z_diff < 1e-5, f"8GB vs 24GB z_diff={max_z_diff}"
    assert status_mismatch == 0, f"8GB vs 24GB status_mismatch={status_mismatch}"
    assert valid_mismatch == 0, f"8GB vs 24GB valid_mismatch={valid_mismatch}"
    assert max_d_diff < 1e-4, f"8GB vs 24GB diam_diff={max_d_diff}"
