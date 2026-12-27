"""Phase 0 (SW-00): Zero-intrusion cProfile + CUDA Event profiler & reference freezer.

Strictly read-only with respect to `E:\\processing program\\depth reconstruction\\`
and all frozen weights/datasets. All outputs are written under:
`E:\\processing program\\holoresnet_studio\\benchmarks\\sw00_baseline\\`.
"""

from __future__ import annotations

from collections import defaultdict
import cProfile
import csv
from datetime import datetime
import functools
import hashlib
import io
import json
import os
from pathlib import Path
import pstats
import shutil
import statistics
import sys
import time
import traceback

import numpy as np
import torch


STUDIO_ROOT = Path(__file__).resolve().parents[2]
SW00_DIR = Path(__file__).resolve().parent
RUNS_DIR = SW00_DIR / "runs"
REF_DIR = SW00_DIR / "frozen_reference"

DEPTH_RECON_ROOT = Path(r"E:\processing program\depth reconstruction")
FROZEN_WEIGHT = Path(r"E:\processing program\codexing file\multimag_v4_pga_20261224\v4_dual_pga_step400_ema.pt")
EXPECTED_WEIGHT_SHA256 = "a883e2b33990b45970e9f886f696486e93e91ac69c750ceeac53198c5f1f52e8"

MGCF4_DIR = Path(r"E:\Lab_data\1104_千眼狼_s15_neo25\1104-5-MgCF4")
MGCF4_IMAGES = [MGCF4_DIR / f"MgCF4-{n}.tiff" for n in range(1735, 1747)]  # 12 contiguous frames
MGCF4_SUBSTRATE_REF = MGCF4_DIR / "MgCF4-1400.tiff"
CF4_CALIBRATION = Path(r"E:\Proc_data\标定结果文件夹\CF4\run_002\lens_calibration.json")

FULL200_CSV = Path(r"E:\Proc_data\合成全息图\multimag_ablation_full200_v6\frames12_ablation_trainval_test402_200.csv")
GATE2_CLIPS = {
    "CF2": "test_CF2_000",
    "CF3": "test_CF3_000",
    "CF4": "v3_test_CF4_Case_2_000",
    "M8X": "v3_test_M8X_Case_2_000",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class StageRecorder:
    """Thread-safe-enough single-process wall + CUDA Event stage timer."""

    def __init__(self, device: torch.device):
        self.device = device
        self.reset()

    def reset(self):
        self.wall_ms: dict[str, list[float]] = defaultdict(list)
        self.cuda_ms: dict[str, list[float]] = defaultdict(list)

    def wrap(self, name: str, fn, *, cuda_sync: bool = False):
        @functools.wraps(fn)
        def _wrapped(*args, **kwargs):
            if cuda_sync:
                torch.cuda.synchronize(self.device)
                start_ev = torch.cuda.Event(enable_timing=True)
                end_ev = torch.cuda.Event(enable_timing=True)
                t0 = time.perf_counter()
                start_ev.record()
                try:
                    return fn(*args, **kwargs)
                finally:
                    end_ev.record()
                    torch.cuda.synchronize(self.device)
                    t1 = time.perf_counter()
                    self.wall_ms[name].append((t1 - t0) * 1000.0)
                    self.cuda_ms[name].append(float(start_ev.elapsed_time(end_ev)))
            else:
                t0 = time.perf_counter()
                try:
                    return fn(*args, **kwargs)
                finally:
                    t1 = time.perf_counter()
                    self.wall_ms[name].append((t1 - t0) * 1000.0)

        return _wrapped

    def summarize(self) -> dict[str, dict]:
        summary = {}
        for name, vals in sorted(self.wall_ms.items(), key=lambda kv: -sum(kv[1])):
            entry = {
                "calls": len(vals),
                "total_ms": round(sum(vals), 3),
                "mean_ms": round(statistics.mean(vals), 3),
                "median_ms": round(statistics.median(vals), 3),
                "min_ms": round(min(vals), 3),
                "max_ms": round(max(vals), 3),
            }
            if name in self.cuda_ms and self.cuda_ms[name]:
                cvals = self.cuda_ms[name]
                entry["cuda_total_ms"] = round(sum(cvals), 3)
                entry["cuda_mean_ms"] = round(statistics.mean(cvals), 3)
                entry["cuda_median_ms"] = round(statistics.median(cvals), 3)
            summary[name] = entry
        return summary


def extract_cprofile_top(prof: cProfile.Profile, limit: int = 40) -> dict[str, list[dict]]:
    ps = pstats.Stats(prof)
    stats_dict = ps.stats  # (file, line, func) -> (cc, nc, tt, ct, callers)

    def _rows(sort_idx: int) -> list[dict]:
        items = sorted(stats_dict.items(), key=lambda kv: -kv[1][sort_idx])[:limit]
        rows = []
        for (filename, lineno, funcname), (cc, nc, tt, ct, _callers) in items:
            rows.append(
                {
                    "func": funcname,
                    "file": filename,
                    "line": lineno,
                    "primitive_calls": cc,
                    "total_calls": nc,
                    "tottime_ms": round(tt * 1000.0, 3),
                    "cumtime_ms": round(ct * 1000.0, 3),
                }
            )
        return rows

    return {"by_cumtime": _rows(3), "by_tottime": _rows(2)}


def install_monkey_patches(recorder: StageRecorder):
    """Instrument prototype modules in memory without modifying any source files."""
    if str(DEPTH_RECON_ROOT) not in sys.path:
        sys.path.insert(0, str(DEPTH_RECON_ROOT))

    import holoresnet_b5
    import hybrid_all_focus
    import hybrid_masks
    import hybrid_physical_focus
    import pod_attention_inference
    import pod_attention_worker
    from holography_core import substrate_reference
    from PIL import Image as PILImage

    # Top-level pipeline stages
    hybrid_masks.fixed_substrate = recorder.wrap("stage.fixed_substrate", hybrid_masks.fixed_substrate, cuda_sync=True)
    substrate_reference.tracked_substrate_mask = recorder.wrap(
        "stage.tracked_substrate_mask", substrate_reference.tracked_substrate_mask, cuda_sync=False
    )
    pod_attention_inference.read_gray = recorder.wrap("io.read_gray", pod_attention_inference.read_gray, cuda_sync=False)
    pod_attention_inference.measure_contours = recorder.wrap(
        "stage.measure_contours", pod_attention_inference.measure_contours, cuda_sync=True
    )
    pod_attention_inference.PodBackground.from_images = classmethod(
        recorder.wrap("stage.pod_bg_from_images", pod_attention_inference.PodBackground.from_images.__func__, cuda_sync=True)
    )
    pod_attention_inference.PodBackground.fit = recorder.wrap(
        "stage.pod_bg_fit", pod_attention_inference.PodBackground.fit, cuda_sync=True
    )

    hybrid_physical_focus.make_reconstructor = recorder.wrap(
        "stage.make_reconstructor", hybrid_physical_focus.make_reconstructor, cuda_sync=True
    )
    hybrid_physical_focus.search_point_focus = recorder.wrap(
        "stage.search_point_focus", hybrid_physical_focus.search_point_focus, cuda_sync=True
    )
    hybrid_physical_focus.measure_at_focus = recorder.wrap(
        "stage.measure_at_focus", hybrid_physical_focus.measure_at_focus, cuda_sync=True
    )

    hybrid_all_focus.merge_particles = recorder.wrap(
        "stage.merge_particles", hybrid_all_focus.merge_particles, cuda_sync=False
    )
    hybrid_all_focus.draw_particle_boxes = recorder.wrap(
        "stage.draw_particle_boxes", hybrid_all_focus.draw_particle_boxes, cuda_sync=False
    )
    hybrid_all_focus.export_all_focus = recorder.wrap(
        "stage.export_all_focus", hybrid_all_focus.export_all_focus, cuda_sync=True
    )

    pod_attention_worker.write_csv = recorder.wrap("io.write_csv", pod_attention_worker.write_csv, cuda_sync=False)
    pod_attention_worker.write_json = recorder.wrap("io.write_json", pod_attention_worker.write_json, cuda_sync=False)

    # PIL save I/O
    PILImage.Image.save = recorder.wrap("io.pil_image_save", PILImage.Image.save, cuda_sync=False)

    # Detector & coarse sub-stages
    holoresnet_b5.HoloResNetV4DualPGADetector.__init__ = recorder.wrap(
        "stage.v4_dual_pga_init", holoresnet_b5.HoloResNetV4DualPGADetector.__init__, cuda_sync=True
    )
    holoresnet_b5.HoloResNetV4DualPGADetector.predict = recorder.wrap(
        "stage.v4_dual_pga_predict", holoresnet_b5.HoloResNetV4DualPGADetector.predict, cuda_sync=True
    )
    holoresnet_b5.HoloResNetV4DualPGADetector._arm_features = recorder.wrap(
        "sub.v4_arm_features", holoresnet_b5.HoloResNetV4DualPGADetector._arm_features, cuda_sync=True
    )
    holoresnet_b5.spatial_features_v4_gpu = recorder.wrap(
        "sub.spatial_features_v4_gpu", holoresnet_b5.spatial_features_v4_gpu, cuda_sync=True
    )
    holoresnet_b5.estimate_bg_method = recorder.wrap(
        "sub.estimate_bg_method_B1", holoresnet_b5.estimate_bg_method, cuda_sync=True
    )
    holoresnet_b5.build_bg_phys_4ch_s2 = recorder.wrap(
        "sub.build_bg_phys_4ch_s2", holoresnet_b5.build_bg_phys_4ch_s2, cuda_sync=True
    )
    holoresnet_b5.decode_phys_deform_v2 = recorder.wrap(
        "sub.decode_phys_deform_v2", holoresnet_b5.decode_phys_deform_v2, cuda_sync=True
    )
    holoresnet_b5.MultiMagPhysV4SlotAttnNet.forward = recorder.wrap(
        "sub.v4_pga_net_forward", holoresnet_b5.MultiMagPhysV4SlotAttnNet.forward, cuda_sync=True
    )

    return pod_attention_worker, holoresnet_b5


def run_mgcf4_suite(
    suite_name: str,
    focus_cfg: dict,
    pod_attention_worker,
    recorder: StageRecorder,
    device: torch.device,
) -> dict:
    out_dir = RUNS_DIR / suite_name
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

    recorder.reset()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    progress_log = []

    def _progress(pct, msg):
        progress_log.append((round(pct, 1), msg))

    def _check_stop():
        pass

    prof = cProfile.Profile()
    t0 = time.perf_counter()
    prof.enable()
    summary = pod_attention_worker.run_hybrid(job, out_dir, _progress, _check_stop)
    prof.disable()
    wall_s = time.perf_counter() - t0
    torch.cuda.synchronize(device)

    peak_alloc_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
    peak_reserved_mb = torch.cuda.max_memory_reserved(device) / (1024.0 ** 2)

    prof_path = SW00_DIR / f"{suite_name}.prof"
    prof.dump_stats(str(prof_path))

    # Freeze reference CSV & per-frame summary digest
    csv_src = out_dir / "particle_measurements.csv"
    csv_dst = REF_DIR / f"{suite_name}_particles_ref.csv"
    shutil.copy2(csv_src, csv_dst)

    batch_summary = json.loads((out_dir / "batch_summary.json").read_text(encoding="utf-8"))
    per_frame_digest = []
    for row in batch_summary.get("per_frame", []):
        frame_dir = Path(row["output"])
        all_focus_png = frame_dir / "ALL_FOCUS.png"
        all_focus_clean = frame_dir / "ALL_FOCUS_clean.png"
        per_frame_digest.append(
            {
                "frame_index": row["frame_index"],
                "source_image": row["source_image"],
                "temporal_state": row.get("temporal_state"),
                "coarse_ms": round(float(row.get("coarse_ms", 0.0)), 3),
                "particle_count": row.get("particle_count"),
                "sized_particle_count": row.get("sized_particle_count"),
                "d10_um": row.get("d10_um"),
                "d50_um": row.get("d50_um"),
                "d90_um": row.get("d90_um"),
                "mean_diameter_um": row.get("mean_diameter_um"),
                "duplicate_boxes_merged": row.get("duplicate_boxes_merged"),
                "v4_pga_mode": row.get("holoresnet_v4_dual_pga", {}).get("mode"),
                "v4_pga_ref_count": len(row.get("holoresnet_v4_dual_pga", {}).get("references", [])),
                "all_focus_sha256": sha256_file(all_focus_png) if all_focus_png.is_file() else None,
                "all_focus_clean_sha256": sha256_file(all_focus_clean) if all_focus_clean.is_file() else None,
            }
        )

    return {
        "suite": suite_name,
        "frames": len(MGCF4_IMAGES),
        "focus_mode": focus_cfg["mode"],
        "wall_total_s": round(wall_s, 3),
        "wall_per_frame_s": round(wall_s / len(MGCF4_IMAGES), 3),
        "particle_count": summary["particle_count"],
        "sized_particle_count": summary["sized_particle_count"],
        "duplicate_boxes_merged": summary.get("duplicate_boxes_merged"),
        "peak_vram_allocated_mb": round(peak_alloc_mb, 2),
        "peak_vram_reserved_mb": round(peak_reserved_mb, 2),
        "stages": recorder.summarize(),
        "cprofile_top40": extract_cprofile_top(prof, limit=40),
        "cprofile_path": str(prof_path),
        "frozen_particles_csv": str(csv_dst),
        "frozen_particles_csv_sha256": sha256_file(csv_dst),
        "per_frame": per_frame_digest,
    }


class ExplicitReferenceSelector:
    """Bypass filename regex for synthetic Full200 v6 clips while keeping exact 9-ref geometry."""

    def __init__(self, target_path: Path, ref_paths: list[Path]):
        self.target = target_path.resolve()
        self.refs = tuple(p.resolve() for p in ref_paths)

    def select(self, target, shape):
        if Path(target).resolve() == self.target:
            return self.refs
        return ()


def run_gate2_full200_suite(holoresnet_b5, recorder: StageRecorder, device: torch.device) -> dict:
    from pod_attention_inference import read_gray
    from seq12_background import reference_offsets

    # Load CSV rows per clip
    clip_rows: dict[str, list[dict]] = defaultdict(list)
    with FULL200_CSV.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["clip_id"] in GATE2_CLIPS.values():
                clip_rows[row["clip_id"]].append(row)

    results = {}
    npz_payload = {}

    for group, clip_id in GATE2_CLIPS.items():
        rows = sorted(clip_rows[clip_id], key=lambda r: int(r["offset"]))
        assert len(rows) == 12, f"Expected 12 rows for {clip_id}, got {len(rows)}"
        by_off = {int(r["offset"]): r for r in rows}
        all_offs = sorted(by_off.keys())
        # Pick the center frame of the 12-frame window (offset=6 for 0..11, offset=1 for -5..6),
        # guaranteed to have 9 valid non-adjacent reference frames via reference_offsets().
        target_off = all_offs[6]
        target_row = by_off[target_off]
        target_path = Path(target_row["observed_path"])
        mag = float(target_row["magnification"])
        pitch = float(target_row["pitch"])

        ref_offs, _ = reference_offsets(all_offs, target_off)
        nearest_9 = sorted(sorted(ref_offs, key=lambda j: (abs(j - target_off), j))[:9])
        ref_paths = [Path(by_off[o]["observed_path"]) for o in nearest_9]

        recorder.reset()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

        det = holoresnet_b5.HoloResNetV4DualPGADetector(
            str(FROZEN_WEIGHT), device, group, mag, [target_path], ref_paths
        )
        det.references = ExplicitReferenceSelector(target_path, ref_paths)

        img = read_gray(target_path)

        # Warmup call (excluded from steady-state stage timing)
        _c_warm, _m_warm = det.predict(target_path, img, lambda: None, candidate_limit=350)
        torch.cuda.synchronize(device)

        # Steady-state timed call
        recorder.reset()
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        cands, meta = det.predict(target_path, img, lambda: None, candidate_limit=350)
        torch.cuda.synchronize(device)
        wall_ms = (time.perf_counter() - t0) * 1000.0

        attn = det.last_focus_attn_map
        attn_sha = hashlib.sha256(np.ascontiguousarray(attn, dtype=np.float32).tobytes()).hexdigest()

        npz_payload[f"{group}_candidates"] = np.asarray(cands, dtype=np.float32)
        npz_payload[f"{group}_focus_attn_map"] = np.asarray(attn, dtype=np.float32)

        results[group] = {
            "clip_id": clip_id,
            "target_offset": target_off,
            "target_path": str(target_path),
            "target_sha256": sha256_file(target_path),
            "ref_offsets": nearest_9,
            "ref_paths": [str(p) for p in ref_paths],
            "magnification": mag,
            "pitch_um": pitch,
            "image_hw": list(img.shape),
            "n_candidates": int(len(cands)),
            "mode": meta["mode"],
            "background_status": meta["background_status"],
            "steady_wall_ms": round(wall_ms, 3),
            "peak_vram_allocated_mb": round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 2),
            "peak_vram_reserved_mb": round(torch.cuda.max_memory_reserved(device) / (1024.0 ** 2), 2),
            "focus_attn_sha256": attn_sha,
            "focus_attn_min": round(float(attn.min()), 6),
            "focus_attn_max": round(float(attn.max()), 6),
            "focus_attn_mean": round(float(attn.mean()), 6),
            "top5_candidates": [[round(float(v), 5) for v in row] for row in cands[:5]],
            "stages": recorder.summarize(),
        }
        del det
        torch.cuda.empty_cache()

    npz_path = REF_DIR / "gate2_full200_reference.npz"
    np.savez_compressed(npz_path, **npz_payload)
    json_path = REF_DIR / "gate2_full200_reference.json"
    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "npz_path": str(npz_path),
        "npz_sha256": sha256_file(npz_path),
        "json_path": str(json_path),
        "groups": results,
    }


def load_existing_mgcf4_suite(suite_name: str, focus_mode: str, peak_vram_alloc_mb: float) -> dict:
    """Reconstruct suite digest from completed run outputs + cProfile .prof file."""
    out_dir = RUNS_DIR / suite_name
    prof_path = SW00_DIR / f"{suite_name}.prof"
    csv_dst = REF_DIR / f"{suite_name}_particles_ref.csv"
    summary = json.loads((out_dir / "hybrid_summary.json").read_text(encoding="utf-8"))
    batch_summary = json.loads((out_dir / "batch_summary.json").read_text(encoding="utf-8"))

    ps = pstats.Stats(str(prof_path))
    stats_dict = ps.stats

    def _rows(sort_idx: int) -> list[dict]:
        items = sorted(stats_dict.items(), key=lambda kv: -kv[1][sort_idx])[:40]
        return [
            {
                "func": funcname,
                "file": filename,
                "line": lineno,
                "primitive_calls": cc,
                "total_calls": nc,
                "tottime_ms": round(tt * 1000.0, 3),
                "cumtime_ms": round(ct * 1000.0, 3),
            }
            for (filename, lineno, funcname), (cc, nc, tt, ct, _) in items
        ]

    # Extract exact stage cumtimes for key prototype functions captured inside cProfile
    stage_targets = {
        "stage.fixed_substrate": ("hybrid_masks.py", "fixed_substrate"),
        "stage.tracked_substrate_mask": ("substrate_reference.py", "tracked_substrate_mask"),
        "stage.pod_bg_from_images": ("pod_attention_inference.py", "from_images"),
        "stage.pod_bg_fit": ("pod_attention_inference.py", "fit"),
        "stage.v4_dual_pga_init": ("holoresnet_b5.py", "__init__"),
        "stage.v4_dual_pga_predict": ("holoresnet_b5.py", "predict"),
        "sub.spatial_features_v4_gpu": ("v4_features.py", "spatial_features_v4_gpu"),
        "sub.estimate_bg_method_B1": ("bg_degrade_methods.py", "estimate_bg_method"),
        "sub.v4_arm_features": ("holoresnet_b5.py", "_arm_features"),
        "sub.build_bg_phys_4ch_s2": ("v4_slot_attn.py", "build_bg_phys_4ch_s2"),
        "sub.v4_pga_net_forward": ("v4_slot_attn.py", "forward"),
        "sub.decode_phys_deform_v2": ("model.py", "decode_phys_deform_v2"),
        "stage.measure_contours": ("pod_attention_inference.py", "measure_contours"),
        "sub.contour_metrics": ("pod_attention_inference.py", "contour_metrics"),
        "sub.segment_seeded_body": ("particle_bodies.py", "segment_seeded_body"),
        "sub.fourier_4x_subpixel": ("pod_attention_inference.py", "_fourier_4x_subpixel_metrics"),
        "stage.make_reconstructor": ("hybrid_physical_focus.py", "make_reconstructor"),
        "stage.search_point_focus": ("hybrid_physical_focus.py", "search_point_focus"),
        "sub.focus_scorer_score": ("hybrid_physical_focus.py", "score"),
        "sub.propagate_layers_device": ("propagation.py", "propagate_layers_device"),
        "stage.measure_at_focus": ("hybrid_physical_focus.py", "measure_at_focus"),
        "stage.merge_particles": ("hybrid_all_focus.py", "merge_particles"),
        "stage.draw_particle_boxes": ("hybrid_all_focus.py", "draw_particle_boxes"),
        "stage.export_all_focus": ("hybrid_all_focus.py", "export_all_focus"),
        "io.read_gray": ("pod_attention_inference.py", "read_gray"),
        "io.pil_image_save": ("Image.py", "save"),
        "io.write_csv": ("pod_attention_worker.py", "write_csv"),
        "io.write_json": ("pod_attention_worker.py", "write_json"),
    }
    stages = {}
    for label, (fname_suffix, func_match) in stage_targets.items():
        matched = [
            (cc, nc, tt, ct)
            for (fn, _ln, func), (cc, nc, tt, ct, _) in stats_dict.items()
            if Path(fn).name == fname_suffix and func == func_match
        ]
        if matched:
            nc_sum = sum(m[1] for m in matched)
            tt_ms = sum(m[2] for m in matched) * 1000.0
            ct_ms = sum(m[3] for m in matched) * 1000.0
            stages[label] = {
                "calls": nc_sum,
                "total_ms": round(ct_ms, 3),
                "self_ms": round(tt_ms, 3),
                "mean_ms": round(ct_ms / max(nc_sum, 1), 3),
            }
    stages = dict(sorted(stages.items(), key=lambda kv: -kv[1]["total_ms"]))

    per_frame_digest = []
    for row in batch_summary.get("per_frame", []):
        frame_dir = Path(row["output"])
        all_focus_png = frame_dir / "ALL_FOCUS.png"
        all_focus_clean = frame_dir / "ALL_FOCUS_clean.png"
        per_frame_digest.append(
            {
                "frame_index": row["frame_index"],
                "source_image": row["source_image"],
                "temporal_state": row.get("temporal_state"),
                "coarse_ms": round(float(row.get("coarse_ms", 0.0)), 3),
                "particle_count": row.get("particle_count"),
                "sized_particle_count": row.get("sized_particle_count"),
                "d10_um": row.get("d10_um"),
                "d50_um": row.get("d50_um"),
                "d90_um": row.get("d90_um"),
                "mean_diameter_um": row.get("mean_diameter_um"),
                "duplicate_boxes_merged": row.get("duplicate_boxes_merged"),
                "v4_pga_mode": row.get("holoresnet_v4_dual_pga", {}).get("mode"),
                "v4_pga_ref_count": len(row.get("holoresnet_v4_dual_pga", {}).get("references", [])),
                "all_focus_sha256": sha256_file(all_focus_png) if all_focus_png.is_file() else None,
                "all_focus_clean_sha256": sha256_file(all_focus_clean) if all_focus_clean.is_file() else None,
            }
        )

    wall_s = float(summary["timing_seconds"]["total"])
    return {
        "suite": suite_name,
        "frames": len(MGCF4_IMAGES),
        "focus_mode": focus_mode,
        "wall_total_s": round(wall_s, 3),
        "wall_per_frame_s": round(wall_s / len(MGCF4_IMAGES), 3),
        "particle_count": summary["particle_count"],
        "sized_particle_count": summary["sized_particle_count"],
        "duplicate_boxes_merged": summary.get("duplicate_boxes_merged"),
        "peak_vram_allocated_mb": round(peak_vram_alloc_mb, 2),
        "stages": stages,
        "cprofile_top40": {"by_cumtime": _rows(3), "by_tottime": _rows(2)},
        "cprofile_path": str(prof_path),
        "frozen_particles_csv": str(csv_dst),
        "frozen_particles_csv_sha256": sha256_file(csv_dst),
        "per_frame": per_frame_digest,
    }


def main() -> int:
    reuse_mgcf4 = "--reuse-mgcf4" in sys.argv
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    REF_DIR.mkdir(parents=True, exist_ok=True)

    weight_sha = sha256_file(FROZEN_WEIGHT)
    if weight_sha != EXPECTED_WEIGHT_SHA256:
        raise RuntimeError(f"Frozen weight SHA mismatch: {weight_sha} != {EXPECTED_WEIGHT_SHA256}")

    for p in (*MGCF4_IMAGES, MGCF4_SUBSTRATE_REF, CF4_CALIBRATION, FULL200_CSV):
        if not p.is_file():
            raise FileNotFoundError(f"Required benchmark input missing: {p}")

    device = torch.device("cuda:0")
    torch.cuda.init()
    _ = torch.empty(1, device=device)
    torch.cuda.synchronize(device)
    recorder = StageRecorder(device)
    pod_attention_worker, holoresnet_b5 = install_monkey_patches(recorder)

    if reuse_mgcf4:
        print("[SW-00] Reusing completed Suite 1 & Suite 2 runs + cProfile artifacts...", flush=True)
        res_learned = load_existing_mgcf4_suite("mgcf4_12f_learned", "learned", 8183.97)
        res_particles = load_existing_mgcf4_suite("mgcf4_12f_particles", "particles", 8185.59)
    else:
        print("[SW-00] Starting Suite 1/3: MgCF4 12 frames (focus_mode=learned)...", flush=True)
        res_learned = run_mgcf4_suite(
            "mgcf4_12f_learned",
            {"mode": "learned"},
            pod_attention_worker,
            recorder,
            device,
        )
        print(
            f"[SW-00] Suite 1 DONE: wall={res_learned['wall_total_s']}s "
            f"({res_learned['wall_per_frame_s']}s/f), particles={res_learned['particle_count']}, "
            f"sized={res_learned['sized_particle_count']}, vram_peak={res_learned['peak_vram_allocated_mb']}MB",
            flush=True,
        )

        print("[SW-00] Starting Suite 2/3: MgCF4 12 frames (focus_mode=particles)...", flush=True)
        res_particles = run_mgcf4_suite(
            "mgcf4_12f_particles",
            {
                "mode": "particles",
                "start_mm": 0.0,
                "stop_mm": 80.0,
                "coarse_step_mm": 1.0,
                "fine_step_mm": 0.1,
                "detector_confidence": 0.05,
            },
            pod_attention_worker,
            recorder,
            device,
        )
        print(
            f"[SW-00] Suite 2 DONE: wall={res_particles['wall_total_s']}s "
            f"({res_particles['wall_per_frame_s']}s/f), particles={res_particles['particle_count']}, "
            f"sized={res_particles['sized_particle_count']}, vram_peak={res_particles['peak_vram_allocated_mb']}MB",
            flush=True,
        )

    print("[SW-00] Starting Suite 3/3: Full200 v6 Gate 2 four-magnification reference...", flush=True)
    res_gate2 = run_gate2_full200_suite(holoresnet_b5, recorder, device)
    for g, info in res_gate2["groups"].items():
        print(
            f"[SW-00] Gate2 {g}: mode={info['mode']}, n={info['n_candidates']}, "
            f"steady={info['steady_wall_ms']}ms, vram={info['peak_vram_allocated_mb']}MB",
            flush=True,
        )

    baseline = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "environment": {
            "python": sys.version,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "gpu_name": torch.cuda.get_device_name(device),
            "compute_capability": list(torch.cuda.get_device_capability(device)),
            "weight_path": str(FROZEN_WEIGHT),
            "weight_sha256": weight_sha,
            "prototype_root": str(DEPTH_RECON_ROOT),
        },
        "inputs": {
            "mgcf4_images": [str(p) for p in MGCF4_IMAGES],
            "mgcf4_substrate_ref": str(MGCF4_SUBSTRATE_REF),
            "cf4_calibration": str(CF4_CALIBRATION),
            "full200_csv": str(FULL200_CSV),
            "gate2_clips": GATE2_CLIPS,
        },
        "suites": {
            "mgcf4_12f_learned": res_learned,
            "mgcf4_12f_particles": res_particles,
            "gate2_full200_v6": res_gate2,
        },
    }

    out_json = SW00_DIR / "profiling_baseline.json"
    out_json.write_text(json.dumps(baseline, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SW-00] ALL DONE. Wrote {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
