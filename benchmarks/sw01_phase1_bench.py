"""Phase 1 (SW-01) end-to-end speedup & strict parity benchmark vs SW-00 baseline."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import time

import torch

STUDIO_ROOT = Path(__file__).resolve().parents[1]
SW00_DIR = STUDIO_ROOT / "benchmarks" / "sw00_baseline"
SW01_DIR = STUDIO_ROOT / "benchmarks" / "sw01_phase1"
for p in (STUDIO_ROOT, SW00_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import core_cpp
from core_cpp.accelerated_pipeline import install_phase1_cpp_accelerators
from sw00_profile_runner import CF4_CALIBRATION, MGCF4_IMAGES, MGCF4_SUBSTRATE_REF, run_gate2_full200_suite, StageRecorder
from sw00_verify_regression import verify_csv, verify_gate2


def run_suite(name: str, focus_cfg: dict, worker, lru_reader, device: torch.device) -> dict:
    out_dir = SW01_DIR / "runs" / name
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    job = {
        "method": "depth_reconstruction_hybrid",
        "task": "focus",
        "pipeline": "holoresnet_v4_dual_pga",
        "optics": "CF4",
        "gpu_device": 0,
        "images": [str(p) for p in MGCF4_IMAGES],
        "temporal_context": [str(p) for p in MGCF4_IMAGES],
        "lens_calibration": str(CF4_CALIBRATION),
        "substrate_mode": "frame",
        "mask_reference": str(MGCF4_SUBSTRATE_REF),
        "physical_focus": focus_cfg,
        "all_focus": {"direction": 1},
        "candidate_cap": 350,
    }

    lru_reader.clear()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    summary = worker.run_hybrid(job, out_dir, lambda _p, _m: None, lambda: None)
    torch.cuda.synchronize(device)
    wall_s = time.perf_counter() - t0

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
    batch = json.loads((out_dir / "batch_summary.json").read_text(encoding="utf-8"))
    coarse_ms = [round(float(r.get("coarse_ms", 0.0)), 1) for r in batch.get("per_frame", [])]
    csv_path = out_dir / "particle_measurements.csv"

    # Also measure steady-state per-frame wall time (frames 2..12 average from summary timestamps/coarse)
    frame_times = []
    if len(coarse_ms) >= 2:
        warmup_excess_s = max(0.0, (coarse_ms[0] - sum(coarse_ms[1:]) / len(coarse_ms[1:])) / 1000.0)
    else:
        warmup_excess_s = 0.0
    substrate_s = max(0.0, float(summary["timing_seconds"]["total"]) - float(summary["timing_seconds"]["focus_seconds"]))
    steady_s_per_frame = (wall_s - warmup_excess_s - substrate_s) / len(MGCF4_IMAGES)

    parity_rc = verify_csv(name, csv_path, z_tol_mm=1e-4, d_tol_um=1e-3)
    return {
        "suite": name,
        "wall_total_s": round(wall_s, 3),
        "wall_per_frame_s": round(wall_s / len(MGCF4_IMAGES), 3),
        "steady_per_frame_s": round(steady_s_per_frame, 3),
        "one_time_substrate_s": round(substrate_s, 3),
        "frame0_warmup_excess_s": round(warmup_excess_s, 3),
        "particle_count": summary["particle_count"],
        "sized_particle_count": summary["sized_particle_count"],
        "peak_vram_allocated_mb": round(peak_mb, 2),
        "lru_hits": lru_reader.hits,
        "lru_misses": lru_reader.misses,
        "per_frame_coarse_ms": coarse_ms,
        "parity_pass": parity_rc == 0,
        "csv_path": str(csv_path),
    }


def main() -> int:
    SW01_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    torch.cuda.init()
    _ = torch.empty(1, device=device)
    torch.cuda.synchronize(device)

    print(f"[SW-01] core_cpp OMP max threads = {core_cpp.get_omp_max_threads()}", flush=True)
    worker, lru_reader = install_phase1_cpp_accelerators()

    # Load SW-00 baseline for speedup comparison
    sw00 = json.loads((SW00_DIR / "profiling_baseline.json").read_text(encoding="utf-8"))

    res_learned = run_suite("mgcf4_12f_learned", {"mode": "learned"}, worker, lru_reader, device)
    base_l = sw00["suites"]["mgcf4_12f_learned"]["wall_total_s"]
    res_learned["baseline_wall_total_s"] = base_l
    res_learned["speedup_vs_sw00"] = round(base_l / res_learned["wall_total_s"], 2)
    print(
        f"[SW-01] learned: {res_learned['wall_total_s']}s ({res_learned['wall_per_frame_s']}s/f) "
        f"vs SW-00 {base_l}s -> {res_learned['speedup_vs_sw00']}x | parity={res_learned['parity_pass']}",
        flush=True,
    )

    learned_only = "--learned-only" in sys.argv
    res_particles = None
    if not learned_only:
        res_particles = run_suite(
            "mgcf4_12f_particles",
            {
                "mode": "particles",
                "start_mm": 0.0,
                "stop_mm": 80.0,
                "coarse_step_mm": 1.0,
                "fine_step_mm": 0.1,
                "detector_confidence": 0.05,
            },
            worker,
            lru_reader,
            device,
        )
        base_p = sw00["suites"]["mgcf4_12f_particles"]["wall_total_s"]
        res_particles["baseline_wall_total_s"] = base_p
        res_particles["speedup_vs_sw00"] = round(base_p / res_particles["wall_total_s"], 2)
        print(
            f"[SW-01] particles: {res_particles['wall_total_s']}s ({res_particles['wall_per_frame_s']}s/f) "
            f"vs SW-00 {base_p}s -> {res_particles['speedup_vs_sw00']}x | parity={res_particles['parity_pass']}",
            flush=True,
        )

    # Gate 2 four-magnification parity check in studio .venv
    import holoresnet_b5
    import numpy as np
    from collections import defaultdict
    import csv
    from sw00_profile_runner import FULL200_CSV, GATE2_CLIPS, FROZEN_WEIGHT, ExplicitReferenceSelector
    from pod_attention_inference import read_gray
    from seq12_background import reference_offsets

    clip_rows = defaultdict(list)
    with FULL200_CSV.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["clip_id"] in GATE2_CLIPS.values():
                clip_rows[row["clip_id"]].append(row)
    gate2_npz_payload = {}
    gate2_timings = {}
    for group, clip_id in GATE2_CLIPS.items():
        rows = sorted(clip_rows[clip_id], key=lambda r: int(r["offset"]))
        by_off = {int(r["offset"]): r for r in rows}
        all_offs = sorted(by_off.keys())
        target_off = all_offs[6]
        target_row = by_off[target_off]
        target_path = Path(target_row["observed_path"])
        mag = float(target_row["magnification"])
        ref_offs, _ = reference_offsets(all_offs, target_off)
        nearest_9 = sorted(sorted(ref_offs, key=lambda j: (abs(j - target_off), j))[:9])
        ref_paths = [Path(by_off[o]["observed_path"]) for o in nearest_9]
        det = holoresnet_b5.HoloResNetV4DualPGADetector(str(FROZEN_WEIGHT), device, group, mag, [target_path], ref_paths)
        det.references = ExplicitReferenceSelector(target_path, ref_paths)
        img = read_gray(target_path)
        _ = det.predict(target_path, img, lambda: None, candidate_limit=350)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        cands, meta = det.predict(target_path, img, lambda: None, candidate_limit=350)
        torch.cuda.synchronize(device)
        gate2_timings[group] = round((time.perf_counter() - t0) * 1000.0, 2)
        gate2_npz_payload[f"{group}_candidates"] = np.asarray(cands, dtype=np.float32)
        gate2_npz_payload[f"{group}_focus_attn_map"] = np.asarray(det.last_focus_attn_map, dtype=np.float32)
        del det
        torch.cuda.empty_cache()

    cand_npz_path = SW01_DIR / "sw01_gate2_candidate.npz"
    np.savez_compressed(cand_npz_path, **gate2_npz_payload)
    gate2_rc = verify_gate2(cand_npz_path, tol=1e-4)

    out_json = SW01_DIR / "sw01_cpp_contour_results.json"
    payload = {
        "learned": res_learned,
        "gate2_full200_v6": {"steady_ms": gate2_timings, "parity_pass": gate2_rc == 0},
    }
    if res_particles is not None:
        payload["particles"] = res_particles
    elif out_json.is_file():
        prev = json.loads(out_json.read_text(encoding="utf-8"))
        if "particles" in prev:
            payload["particles"] = prev["particles"]
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SW-01] Wrote {out_json}", flush=True)
    ok = res_learned["parity_pass"] and (res_particles is None or res_particles["parity_pass"]) and (gate2_rc == 0)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
