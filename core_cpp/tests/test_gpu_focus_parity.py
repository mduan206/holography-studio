"""Strict 1-to-1 numerical parity test: FastFocusScorer CUDA kernel vs original FocusScorer."""

from __future__ import annotations

from pathlib import Path
import sys
import time

import cupy as cp
import numpy as np

STUDIO_ROOT = Path(__file__).resolve().parents[2]
DEPTH_RECON_ROOT = Path(r"E:\processing program\depth reconstruction")
for p in (STUDIO_ROOT, DEPTH_RECON_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from core_cpp.gpu_focus_scorer import FastFocusScorer
from hybrid_physical_focus import FocusScorer


class _DummyRecon:
    use_gpu = True


def _run_case(with_attn: bool):
    rng = np.random.default_rng(7 if with_attn else 11)
    H, W = 1024, 1280
    M = 600
    cx = rng.uniform(80, W - 80, size=M)
    cy = rng.uniform(80, H - 80, size=M)
    hw = rng.uniform(4.0, 40.0, size=M)
    hh = rng.uniform(4.0, 40.0, size=M)
    boxes = np.column_stack((cx - hw, cy - hh, cx + hw, cy + hh)).astype(np.float32)

    plane = cp.asarray(rng.uniform(0.2, 1.8, size=(H, W)).astype(np.float32))
    attn = rng.uniform(0.0, 1.0, size=(H, W)).astype(np.float32) if with_attn else None

    recon = _DummyRecon()
    orig = FocusScorer(recon, boxes, False, attention_map=attn, attn_threshold=0.20)
    fast = FastFocusScorer(recon, boxes, False, attention_map=attn, attn_threshold=0.20)

    members = np.arange(M, dtype=np.intp)
    # Warmup
    _ = fast.score(plane, members).get()
    cp.cuda.Stream.null.synchronize()

    t0 = time.perf_counter()
    for _ in range(20):
        ref = orig.score(plane, members).get()
    cp.cuda.Stream.null.synchronize()
    orig_ms = (time.perf_counter() - t0) * 1000.0 / 20.0

    # Batch of 16 planes (real scan_curves workload)
    planes_16 = cp.broadcast_to(plane[None], (16, H, W)).copy()
    p_ids = cp.repeat(cp.arange(16, dtype=cp.int32), M)
    m_ids = cp.tile(cp.arange(M, dtype=cp.int32), 16)
    cp.cuda.Stream.null.synchronize()

    t1 = time.perf_counter()
    for _ in range(20):
        got_16 = fast.score_batch(planes_16, p_ids, m_ids)
    cp.cuda.Stream.null.synchronize()
    fast_ms = (time.perf_counter() - t1) * 1000.0 / (20.0 * 16.0)
    got = got_16[:M].get()

    diff = float(np.max(np.abs(ref.astype(np.float64) - got.astype(np.float64))))
    assert diff <= 1e-5, f"Parity failed (with_attn={with_attn}): max_abs_diff={diff:.3e}"
    print(
        f"[PASS] FastFocusScorer (with_attn={with_attn}, M={M}): "
        f"max_abs_diff={diff:.3e} | orig={orig_ms:.3f}ms/plane vs cuda={fast_ms:.4f}ms/plane ({orig_ms/max(fast_ms,1e-6):.1f}x!)"
    )


if __name__ == "__main__":
    _run_case(with_attn=False)
    _run_case(with_attn=True)
