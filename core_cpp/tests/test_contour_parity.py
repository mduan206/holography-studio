"""Strict 1-to-1 numerical parity & speedup test: C++17+OpenMP core_cpp vs Python reference."""

from __future__ import annotations

from pathlib import Path
import sys
import time

import numpy as np

STUDIO_ROOT = Path(__file__).resolve().parents[2]
DEPTH_RECON_ROOT = Path(r"E:\processing program\depth reconstruction")
for p in (STUDIO_ROOT, DEPTH_RECON_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import core_cpp
from holography_core.particle_bodies import segment_seeded_body as py_segment_seeded_body
from pod_attention_inference import (
    contour_metrics as py_contour_metrics,
    _needs_larger_crop as py_needs_larger_crop,
    raw_signal,
    read_gray,
)

MGCF4_SAMPLE = Path(r"E:\Lab_data\1104_千眼狼_s15_neo25\1104-5-MgCF4\MgCF4-1735.tiff")


def test_segment_seeded_body_parity():
    rng = np.random.default_rng(42)
    # Synthetic dark particles of various diameters + real noise
    img = rng.normal(1.0, 0.02, size=(128, 128)).astype(np.float32)
    yy, xx = np.mgrid[:128, :128]
    for cx, cy, r, depth in ((40, 40, 2.0, 0.45), (85, 45, 5.5, 0.50), (64, 88, 12.0, 0.55)):
        img -= depth * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * (r * 0.6) ** 2)).astype(np.float32)

    checked = 0
    for cx, cy, d in ((40, 40, 3.5), (40, 40, 5.5), (85, 45, 8.0), (85, 45, 12.0), (64, 88, 18.0), (64, 88, 26.0)):
        ref = py_segment_seeded_body(img, (cx, cy), d, polarity=-1)
        got = core_cpp.segment_seeded_body(img, (cx, cy), d, polarity=-1)
        assert (ref is None) == (got is None), f"Mismatch validity at {(cx, cy, d)}: ref={ref is not None}, got={got is not None}"
        if ref is not None:
            assert ref[0] == got[0], f"BBox mismatch at {(cx, cy, d)}: {ref[0]} vs {got[0]}"
            assert np.array_equal(ref[1], got[1]), f"Mask mismatch at {(cx, cy, d)}"
            checked += 1
    assert checked >= 4, f"Expected >= 4 valid synthetic bodies, got {checked}"
    print(f"[PASS] segment_seeded_body parity ({checked} valid bodies bit-identical)")


def test_contour_metrics_parity_and_speedup():
    # Generate 64 realistic crops (mix of tiny subpixel, medium, large, and background-only)
    rng = np.random.default_rng(123)
    side = 128
    N = 64
    planes = rng.normal(1.0, 0.025, size=(N, side, side)).astype(np.float32)
    yy, xx = np.mgrid[:side, :side]
    mid = side // 2
    spans = np.full(N, 18.0, dtype=np.float32)
    anchors = np.full((N, 2), 512, dtype=np.int32)
    for i in range(N):
        if i % 4 == 0:
            # Tiny particle (< 5.2 px) -> triggers _fourier_4x_subpixel_metrics!
            r = 1.2 + 0.3 * (i % 3)
            planes[i] -= 0.38 * np.exp(-((xx - mid) ** 2 + (yy - mid) ** 2) / (2 * r * r)).astype(np.float32)
            spans[i] = 4.0
        elif i % 4 == 1:
            # Medium particle
            r = 4.0 + 0.5 * (i % 5)
            planes[i] -= 0.45 * np.exp(-((xx - mid) ** 2 + (yy - mid) ** 2) / (2 * r * r)).astype(np.float32)
            spans[i] = 12.0
        elif i % 4 == 2:
            # Elliptical larger particle
            planes[i] -= 0.42 * np.exp(-(((xx - mid) / 14.0) ** 2 + ((yy - mid) / 7.5) ** 2)).astype(np.float32)
            spans[i] = 28.0
        # i % 4 == 3: pure noise (tests rejection path)

    pitch = 4.530774610708839
    shape = (1024, 1280)

    t0 = time.perf_counter()
    py_res = []
    py_prom = []
    for i in range(N):
        r = py_contour_metrics(
            planes[i], (mid, mid), anchors[i] - mid, shape, float(spans[i]), pitch, adaptive=True, include_bbox=True
        )
        py_res.append(r)
        if py_needs_larger_crop(planes[i], r, pitch, side):
            py_prom.append(i)
    py_ms = (time.perf_counter() - t0) * 1000.0

    # Warmup OpenMP thread pool
    _ = core_cpp.batch_contour_metrics_crops(planes[:4], anchors[:4], spans[:4], shape, pitch, adaptive=True, include_bbox=True)

    t1 = time.perf_counter()
    cpp_res, cpp_prom = core_cpp.batch_contour_metrics_crops(
        planes, anchors, spans, shape, pitch, adaptive=True, include_bbox=True, check_promote=True
    )
    cpp_ms = (time.perf_counter() - t1) * 1000.0

    assert py_prom == cpp_prom, f"Promote mismatch: py={py_prom} vs cpp={cpp_prom}"

    max_diff = {}
    valid_cnt = 0
    for i, (pr, cr) in enumerate(zip(py_res, cpp_res)):
        assert (pr is None) == (cr is None), f"Validity mismatch at i={i}: py={pr is not None}, cpp={cr is not None}"
        if pr is None:
            continue
        valid_cnt += 1
        for key in (
            "centroid_x_px",
            "centroid_row_px_from_top",
            "apparent_area_px",
            "apparent_equivalent_diameter_um",
            "longest_diameter_um",
            "shortest_diameter_um",
            "circularity",
        ):
            pv, cv = pr[key], cr[key]
            if pv is None or cv is None:
                assert pv is None and cv is None, f"None mismatch on {key} at i={i}"
                continue
            d = abs(float(pv) - float(cv))
            max_diff[key] = max(max_diff.get(key, 0.0), d)
            assert d <= 1e-4, f"Diff too large on {key} at i={i}: py={pv} vs cpp={cv} (diff={d})"
        for bk in ("contour_left_px", "contour_top_px", "contour_right_px", "contour_bottom_px"):
            assert pr[bk] == cr[bk], f"BBox {bk} mismatch at i={i}: {pr[bk]} vs {cr[bk]}"

    speedup = py_ms / max(cpp_ms, 1e-6)
    print(
        f"[PASS] contour_metrics parity ({valid_cnt}/{N} valid, OMP threads={core_cpp.get_omp_max_threads()}): "
        f"py={py_ms:.1f}ms vs cpp={cpp_ms:.2f}ms ({speedup:.1f}x speedup!)"
    )
    print("       max_abs_diff:", {k: f"{v:.2e}" for k, v in max_diff.items()})


if __name__ == "__main__":
    test_segment_seeded_body_parity()
    test_contour_metrics_parity_and_speedup()
