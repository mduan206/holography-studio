"""seq12 mask-bridge core (2026-12-15).

Two mask families for the twelve-frame HoloRes3D training task:

A) Historical v3.1 negative-supervision masks (``v31``)
   Generated with the **frozen** recipe used by the old 6-frame library:
   ``native_mask_v3.fit_clean_residual_gpu(raw_gray, refs24, device, "svd6")``
   followed by ``native_mask_v3.physics_v3_native_mask(raw_gray, bg_t, group,
   pitch, device)``.  ``raw_gray`` is the pre-injection BMP (``raw_id`` /
   main-library ``raw_source``), ``refs24`` are the 24 historical reference
   BMPs listed in the frozen main ``frames.csv`` ``reference_frames`` column.
   Output is uint8 {0, 51, 255} (weights 0.0 / 0.2 / 1.0).
   The frozen recipe is validated pixel-exactly against the
   ``v31_mask_hard_pixels`` / ``v31_mask_soft_pixels`` fields stored in the
   frozen ``native_truth_recovery/labels_hybrid_v1`` per-frame JSONs.

B) Observation-only masks (``obs``)
   Built **only** from the 12 particle-laden observations (``observed_path``),
   target excluded from its own background.  For target at time index i:
   - references are the other 9-10 frames after dropping i-1, i, i+1;
   - **primary implementation (``bg_source="lead"``)**: the protected static
     background of the shared training module ``seq12_background.py``
     (lead-owned, v2 slow-median protection): every reference frame and the
     target use the frozen v3.1 focal proposed core (``physics_v3_native_mask``
     with ``bg=None``, soft included); references additionally carry the slow
     footprint of the focal core of the reference-set temporal median dilated
     by ``ref_ring_um=40`` (CF2 4 px / CF3 6 px); references exclude t-1,t,t+1;
     trimmed temporal mean + spatial heal + target background-probe offset;
     observation-only, no labels / raw_id / 24-frame references.  The training
     static-arm ``bg`` is then fed to the same frozen physics proposal
     ``physics_v3_native_mask(target_observed, static_bg, group, pitch, device)``.
   - **independent fallback (``bg_source="own"``)**: a self-contained protected
     robust mean in this module (MaskConfig-style per-reference moving
     protection + static dark-core protection, 20% trimmed mean when >=4 valid,
     median for 1-3, temporal-median fallback for 0, shielded target-probe
     brightness offset), kept for sensitivity / if the shared module is absent.
   Output is uint8 {0, 51, 255}.

Caches live under ``temp/cache/v31_neg/{v31,obs}/`` and are content
addressed; existing cache entries are never overwritten.

CLI
---
    python seq12_masks.py v31  --scope pilot|test|manual|all [--workers N]
    python seq12_masks.py obs  --scope pilot|test|manual|all [--workers N]
    python seq12_masks.py align --scope pilot|test|manual [--out CSV]
    python seq12_masks.py index
    python seq12_masks.py readme
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(r"E:/processing program")
HYB = ROOT / "combustion foc" / "hybrid_ablation"
PROCESS = ROOT / "codexing temp file" / "holores3d_seq12_training_20261215"
RESULT = ROOT / "codexing file" / "holores3d_seq12_training_20261215"
CACHE = PROCESS / "cache" / "v31_neg"
V31_DIR = CACHE / "v31"
OBS_DIR = CACHE / "obs"
LOG_DIR = PROCESS / "logs"
TABLES = RESULT / "tables"

MAIN_LIB = Path(r"E:/Proc_data/合成全息图/unified_cf23_residual_training_20261209")
MAIN_FRAMES = MAIN_LIB / "frames.csv"
PILOT_DIR = PROCESS / "staging" / "seq12_pilot_v2"
ALL_STAGING = PROCESS / "staging" / "seq12_all_v2"
ALL_FINAL = Path(r"E:/Proc_data/合成全息图/holores3d_seq12_training_20261215")
HYBRID_LABELS = (
    ROOT
    / "codexing temp file"
    / "sota_autofocusing_comparison_20261212"
    / "native_truth_recovery"
    / "labels_hybrid_v1"
)
MANUAL_LABELS = (
    ROOT
    / "codexing file"
    / "sota_autofocusing_comparison_20261212"
    / "roboflow_cf2_pilot"
    / "replay_verified"
    / "joined"
    / "native_manual_labels_v2.csv"
)

PILOT_CLIPS = (
    "train_CF2_001",
    "train_CF2_002",
    "train_CF2_004",
    "val_CF2_007",
    "train_CF3_048",
    "train_CF3_052",
    "val_CF3_000",
    "val_CF3_015",
)
MANUAL_CLIP = "train_CF2_014"
MANUAL_FRAME_ID = "train_CF2_014/main/0"

V31_VERSION = "v31_neg_seq12_bridge_v1"
V31_RECIPE = (
    "fit_clean_residual_gpu(raw_id, refs24_from_main_frames.csv, device, 'svd6') "
    "+ physics_v3_native_mask(raw, bg_t, group, pitch, device) frozen defaults"
)
OBS_VERSION = "obs_mask_seq12_bridge_v1_protected_robust_mean"
OBS_VERSION_LEAD = "obs_mask_seq12_bridge_v2_lead_static_bg"
OBS_CFG = dict(
    exclude_offsets=(-1, 0, 1),
    border_px=8,
    dark_floor_dn=3.0,
    saturation_dn=250.0,
    moving_sigma=7.0,
    moving_floor_dn=6.0,
    highfreq_frac=0.35,
    protect_dilate_px=12,
    static_sigma=4.5,
    static_floor_dn=5.0,
    static_dilate_px=14,
    trim_frac=0.2,
    min_trim_samples=4,
    offset_border_px=6,
    offset_shield_sigma=3.0,
    offset_shield_floor_dn=4.0,
    offset_min_probes=200,
)

for _p in (str(HYB), str(ROOT / "depth reconstruction")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_FILE_SHA_CACHE: dict[str, str] = {}
_CODE_FP_CACHE: dict | None = None


# --------------------------------------------------------------------------- io


def read_gray(path: str | Path) -> np.ndarray:
    """Read a BMP/PNG as uint8 gray exactly like the frozen ``svd6ica1.gray``."""
    import cv2

    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(str(p))
    buf = np.fromfile(str(p), dtype=np.uint8)
    a = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if a is None:
        raise FileNotFoundError(str(p))
    if a.ndim == 3:
        a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    if a.dtype != np.uint8:
        if a.dtype == np.uint16:
            a = (a / 257.0).round().astype(np.uint8)
        else:
            a = np.clip(a, 0, 255).round().astype(np.uint8)
    return a


def sha256_file(path: str | Path) -> str:
    key = str(Path(path).resolve()) if Path(path).exists() else str(path)
    hit = _FILE_SHA_CACHE.get(key)
    if hit is not None:
        return hit
    h = hashlib.sha256()
    with open(key, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    _FILE_SHA_CACHE[key] = h.hexdigest()
    return _FILE_SHA_CACHE[key]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_csv(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def read_json(path: str | Path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path: str | Path, obj) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def write_csv(path: str | Path, rows: list[dict], columns: list[str] | None = None) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if columns is None:
        columns = list(rows[0].keys()) if rows else []
    with open(p, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    """Never overwrite an existing cache entry; atomic write otherwise."""
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with tmp.open("wb") as fh:
        np.save(fh, arr)
    try:
        os.replace(tmp, path)
    except OSError:
        if tmp.exists():
            tmp.unlink()
        if not path.exists():
            raise


def atomic_write_json(path: Path, obj) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    try:
        os.replace(tmp, path)
    except OSError:
        if tmp.exists():
            tmp.unlink()
        if not path.exists():
            raise


# --------------------------------------------------------------- frozen code


def frozen_code_fingerprint() -> dict:
    """SHA-256 of the frozen modules that define v3.1 / shared physics proposal."""
    global _CODE_FP_CACHE
    if _CODE_FP_CACHE is not None:
        return _CODE_FP_CACHE
    import native_mask_v3
    import svd6ica1
    import svd6fit

    mods = {
        "native_mask_v3": Path(native_mask_v3.__file__).resolve(),
        "svd6fit": Path(svd6fit.__file__).resolve(),
        "svd6ica1": Path(svd6ica1.__file__).resolve(),
    }
    for name in ("pod_temporal", "pod_attention_inference"):
        try:
            m = __import__(name)
            mods[name] = Path(m.__file__).resolve()
        except Exception as exc:  # pragma: no cover - recorded, not hidden
            mods[name] = f"<import failed: {type(exc).__name__}: {exc}>"
    out = {"files": {}, "sha256": {}}
    for name, p in mods.items():
        if isinstance(p, Path) and p.is_file():
            out["files"][name] = str(p)
            out["sha256"][name] = sha256_file(p)
        else:
            out["files"][name] = str(p)
            out["sha256"][name] = ""
    # compact fingerprint over the behaviour-defining modules
    joined = "|".join(f"{k}={out['sha256'][k]}" for k in sorted(out["sha256"]))
    out["combined_sha256"] = sha256_text(joined)
    # physics proposal defaults actually used (frozen signature defaults)
    import inspect

    sig = inspect.signature(native_mask_v3.physics_v3_native_mask)
    out["physics_defaults"] = {
        k: v.default
        for k, v in sig.parameters.items()
        if v.default is not inspect.Parameter.empty and k != "device"
    }
    _CODE_FP_CACHE = out
    return out


def _device():
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------- data loaders


def load_main_index() -> dict[str, list[dict]]:
    """``clip_id -> [main rows 0..5]`` sorted by frame index (variant == 'main')."""
    rows = [r for r in read_csv(MAIN_FRAMES) if r["variant"] == "main"]
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["clip_id"], []).append(r)
    for cid in by:
        by[cid].sort(key=lambda r: int(r["frame_id"].rsplit("/", 1)[1]))
    return by


def resolve_all_data_dir() -> Path | None:
    """Prefer the staging dir while rendering/archiving, else the final archive dir."""
    for cand in (ALL_STAGING, ALL_FINAL):
        if (cand / "clips").is_dir() and any((cand / "clips").glob("*/complete12.json")):
            return cand
    return None


def load_jobs_plan() -> dict[str, dict]:
    """Clip plan (195 clips) from jobs12.json in staging or final archiving dir."""
    for base in (ALL_STAGING, ALL_FINAL):
        p = base / "jobs12.json"
        if p.is_file():
            return {j["clip_id"]: j for j in read_json(p)}
    return {}


def load_pilot_frames() -> dict[str, list[dict]]:
    """Pilot twelve-frame sequences in time order (from seq12_pilot_v2/frames12.csv)."""
    p = PILOT_DIR / "frames12.csv"
    if not p.is_file():
        raise FileNotFoundError(p)
    rows = read_csv(p)
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["clip_id"], []).append(r)
    out = {}
    for cid, rr in by.items():
        rr = sorted(rr, key=lambda r: float(r["offset"]))
        if len(rr) != 12:
            raise ValueError(f"pilot clip {cid}: expected 12 rows, got {len(rr)}")
        out[cid] = [
            dict(
                clip_id=r["clip_id"],
                split=r["split"],
                group=r["optical_group"],
                pitch=float(r["pitch"]),
                magnification=float(r["magnification"]),
                wavelength_nm=float(r["wavelength_nm"]),
                role=r["role"],
                offset=float(r["offset"]),
                frame_number=int(r["frame_number"]),
                raw_id=r["raw_id"],
                raw_sha256=r["raw_sha256"],
                observed_path=r["observed_path"],
                observed_sha256=r["observed_sha256"],
                label_path=r["label_path"],
                label_sha256=r["label_sha256"],
                roi=r["roi"],
                image_hw=r["image_hw"],
                source="pilot_v2",
            )
            for r in rr
        ]
    return out


def load_complete12_sequence(clip_id: str, all_dir: Path | None = None) -> list[dict] | None:
    """Twelve-frame sequence of one clip from ``clips/<clip>/complete12.json`` (time order)."""
    all_dir = all_dir or resolve_all_data_dir()
    if all_dir is None:
        return None
    cp = all_dir / "clips" / clip_id / "complete12.json"
    if not cp.is_file():
        return None
    obj = read_json(cp)
    clip_dir = cp.parent
    frames = obj["frames"]
    if len(frames) != 12:
        raise ValueError(f"{clip_id}: complete12 has {len(frames)} frames")
    out = []
    for f in frames:
        obs = f.get("observed_path") or ""
        if not Path(obs).is_file():
            rel = f.get("observed_rel")
            if rel:
                cand = clip_dir / str(rel).replace("\\", "/")
                if cand.is_file():
                    obs = str(cand)
            if not Path(obs).is_file():
                cand = clip_dir / "main" / Path(obs.replace("\\", "/")).name
                if cand.is_file():
                    obs = str(cand)
        lab = f.get("label_path") or ""
        if not Path(lab).is_file():
            rel = f.get("label_rel")
            if rel:
                cand = clip_dir / str(rel).replace("\\", "/")
                if cand.is_file():
                    lab = str(cand)
            if not Path(lab).is_file():
                cand = clip_dir / "main" / Path(lab.replace("\\", "/")).name
                if cand.is_file():
                    lab = str(cand)
        out.append(
            dict(
                clip_id=clip_id,
                split=obj["split"],
                group=obj["group"],
                role=f["role"],
                offset=float(f["offset"]),
                frame_number=int(f["frame_number"]),
                raw_id=f.get("raw"),
                raw_sha256=f.get("raw_sha256"),
                observed_path=obs,
                observed_sha256=f.get("observed_sha256"),
                label_path=lab,
                label_sha256=f.get("label_sha256"),
                source="all_v2",
            )
        )
    out.sort(key=lambda r: r["offset"])
    return out


def resolve_observed_path(path: str, clip_id: str | None = None) -> str:
    """Resolve an observed frame path even if the staging dir was moved mid-run."""
    p = Path(path)
    if p.is_file():
        return str(p)
    cands = []
    if clip_id:
        for base in (ALL_STAGING, ALL_FINAL):
            cands.append(base / "clips" / clip_id / "main" / p.name)
    for base in (ALL_STAGING, ALL_FINAL):
        try:
            rel = p.relative_to(ALL_STAGING)
            cands.append(base / rel)
        except ValueError:
            pass
    for c in cands:
        if c.is_file():
            return str(c)
    return str(p)


def _job_clip_ids(scope: str) -> list[str]:
    plan = load_jobs_plan()
    if scope == "pilot":
        return [c for c in PILOT_CLIPS if c in plan] or list(PILOT_CLIPS)
    if scope == "test":
        return sorted(c for c, j in plan.items() if j["split"] == "test")
    if scope == "manual":
        return [MANUAL_CLIP]
    if scope == "all":
        return sorted(plan.keys())
    raise ValueError(f"unknown scope {scope}")


def clip_ids_for_scope(scope: str) -> list[str]:
    return _job_clip_ids(scope)


def anchor_specs(scope: str) -> list[dict]:
    """v3.1 target specs: one per main-variant anchor (6 per clip), aligned by clip + frame_id.

    ``raw_id`` / ``refs24`` / ``group`` / ``pitch`` all come from the frozen main
    ``frames.csv``; for pilot and rendered clips the alignment against
    ``frames12.csv`` / ``complete12.json`` is validated in :func:`alignment_rows`.
    """
    main = load_main_index()
    cids = clip_ids_for_scope(scope)
    specs: list[dict] = []
    for cid in cids:
        rows = main.get(cid)
        if not rows:
            raise KeyError(f"{cid}: no main rows in frozen frames.csv")
        if len(rows) != 6:
            raise ValueError(f"{cid}: expected 6 main anchors, got {len(rows)}")
        refs = tuple(json.loads(rows[0]["reference_frames"] or "[]"))
        for r in rows[1:]:
            if tuple(json.loads(r["reference_frames"] or "[]")) != refs:
                raise ValueError(f"{cid}: reference_frames differ between anchor frames")
        for idx, r in enumerate(rows):
            if int(r["frame_id"].rsplit("/", 1)[1]) != idx:
                raise ValueError(f"{cid}: anchor frame_id {r['frame_id']} not at index {idx}")
            specs.append(
                dict(
                    clip_id=cid,
                    split=r["split"],
                    group=r["optical_group"],
                    pitch=float(r["object_pitch_um"]),
                    magnification=float(r["magnification"]),
                    wavelength_nm=float(r["wavelength_nm"]),
                    frame_id=r["frame_id"],
                    anchor_index=idx,
                    raw_source=r["raw_source"],
                    raw_sha256=r["raw_sha256"],
                    label_source=str(MAIN_LIB / r["label_source"]),
                    image_source=str(MAIN_LIB / r["image_source"]),
                    image_sha256=r["image_sha256"],
                    label_sha256=r["label_sha256"],
                    refs=list(refs),
                    scope=scope,
                )
            )
    return specs


def alignment_rows(scope: str) -> list[dict]:
    """Validate v3.1 anchor alignment against pilot frames12.csv / all_v2 complete12.json."""
    specs = anchor_specs(scope)
    by_clip: dict[str, list[dict]] = {}
    for s in specs:
        by_clip.setdefault(s["clip_id"], []).append(s)
    rows: list[dict] = []
    for cid, ss in by_clip.items():
        seq = None
        if cid in PILOT_CLIPS and (PILOT_DIR / "frames12.csv").is_file():
            seq = load_pilot_frames().get(cid)
        if seq is None:
            seq = load_complete12_sequence(cid)
        if seq is None:
            for s in ss:
                rows.append(dict(clip_id=cid, split=s["split"], frame_id=s["frame_id"], seq_source="none", aligned=False, checks="no_12frame_sequence_yet"))
            continue
        anchors = [f for f in seq if f["role"] == "target_anchor"]
        if len(anchors) != 6:
            raise ValueError(f"{cid}: {len(anchors)} anchors in 12-frame sequence")
        for s, a in zip(ss, anchors):
            checks = {}
            checks["offset"] = int(round(a["offset"])) == s["anchor_index"]
            checks["raw_sha"] = a["raw_sha256"] == s["raw_sha256"]
            checks["observed_sha"] = a["observed_sha256"] == s["image_sha256"]
            checks["label_sha"] = a["label_sha256"] == s["label_sha256"]
            rows.append(
                dict(
                    clip_id=cid,
                    split=s["split"],
                    frame_id=s["frame_id"],
                    seq_source=a["source"],
                    aligned=bool(all(checks.values())),
                    checks=";".join(f"{k}={int(v)}" for k, v in checks.items()),
                )
            )
    return rows


def full_anchor_specs(scope: str) -> list[dict]:
    """Anchor specs with the 12-frame sequence attached (for observed masks / bridge)."""
    seqs: dict[str, list[dict]] = {}
    if scope in ("pilot", "all"):
        try:
            seqs.update(load_pilot_frames())
        except FileNotFoundError:
            pass
    all_dir = resolve_all_data_dir()
    cids = clip_ids_for_scope(scope)
    out: list[dict] = []
    missing: list[str] = []
    wanted = set(cids)
    for cid in cids:
        seq = seqs.get(cid)
        if seq is None:
            seq = load_complete12_sequence(cid, all_dir)
        if seq is None:
            missing.append(cid)
            continue
        if seq[0].get("source") == "all_v2":
            seqs[cid] = seq
        anchors = [(i, f) for i, f in enumerate(seq) if f["role"] == "target_anchor"]
        if len(anchors) != 6:
            raise ValueError(f"{cid}: {len(anchors)} anchors")
        main = load_main_index().get(cid)
        if main is None:
            raise KeyError(cid)
        for k, (seq_idx, a) in enumerate(anchors):
            mr = main[k]
            if int(round(a["offset"])) != k:
                raise ValueError(f"{cid}: anchor offset {a['offset']} != main index {k}")
            out.append(
                dict(
                    clip_id=cid,
                    split=a["split"],
                    group=a["group"],
                    pitch=float(mr["object_pitch_um"]),
                    magnification=float(mr["magnification"]),
                    wavelength_nm=float(mr["wavelength_nm"]),
                    frame_id=mr["frame_id"],
                    anchor_index=k,
                    seq_index=seq_idx,
                    offset=int(round(a["offset"])),
                    observed_paths=[f["observed_path"] for f in seq],
                    observed_sha256=[f["observed_sha256"] for f in seq],
                    observed_rel=[f.get("role") for f in seq],
                    offsets=[int(round(f["offset"])) for f in seq],
                    roles=[f["role"] for f in seq],
                    label_path=a["label_path"],
                    label_sha256=a["label_sha256"],
                    raw_source=mr["raw_source"],
                    raw_sha256=mr["raw_sha256"],
                    image_sha256=mr["image_sha256"],
                    refs=list(json.loads(mr["reference_frames"] or "[]")),
                    seq_source=a.get("source", "unknown"),
                )
            )
    if missing:
        print(f"[warn] scope={scope}: {len(missing)} clips have no rendered 12-frame sequence yet: {missing[:8]}", flush=True)
    return out


# ------------------------------------------------------------- v3.1 cache


def refs_content_sha(refs: list[str] | tuple[str, ...]) -> str:
    missing = [p for p in refs if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} reference BMPs missing, e.g. {missing[:2]}")
    parts = [f"{i}:{sha256_file(p)}" for i, p in enumerate(refs)]
    return sha256_text("\n".join(parts))


def v31_key(
    raw_sha256: str,
    refs_sha: str,
    group: str,
    pitch: float,
    shape: tuple[int, int],
    code_sha: str,
) -> str:
    payload = (
        f"{V31_VERSION}|raw={raw_sha256}|refs={refs_sha}|group={group}"
        f"|pitch={pitch:.9f}|hw={shape[0]}x{shape[1]}|code={code_sha}"
    )
    return sha256_text(payload)


def v31_paths(key: str) -> tuple[Path, Path]:
    return V31_DIR / f"v31_{key[:24]}.npy", V31_DIR / f"v31_{key[:24]}.json"


def _v31_read_cached(key: str, shape: tuple[int, int]) -> np.ndarray | None:
    npy, meta = v31_paths(key)
    if npy.is_file() and meta.is_file():
        arr = np.load(npy, mmap_mode=None)
        if arr.shape != shape or arr.dtype != np.uint8:
            raise ValueError(f"cache shape/dtype mismatch at {npy}: {arr.shape} {arr.dtype} != {shape} uint8")
        return np.asarray(arr)
    return None


def _v31_compute(spec: dict, device) -> tuple[np.ndarray, dict]:
    """Compute one v3.1 mask with the frozen recipe; returns (mask, meta)."""
    import torch

    from native_mask_v3 import fit_clean_residual_gpu, physics_v3_native_mask

    raw = read_gray(spec["raw_source"])
    shape = (int(raw.shape[0]), int(raw.shape[1]))
    if sha256_file(spec["raw_source"]) != spec["raw_sha256"]:
        raise ValueError(f"raw sha mismatch for {spec['frame_id']}")
    refs = list(spec["refs"])
    if len(refs) != 24:
        raise ValueError(f"{spec['frame_id']}: expected 24 refs, got {len(refs)}")
    refs_sha = refs_content_sha(refs)
    fp = frozen_code_fingerprint()
    key = v31_key(spec["raw_sha256"], refs_sha, spec["group"], spec["pitch"], shape, fp["combined_sha256"])
    cached = _v31_read_cached(key, shape)
    if cached is not None:
        meta = read_json(v31_paths(key)[1])
        meta = dict(meta, cache_hit=True)
        return cached, meta

    t0 = time.perf_counter()
    res_4ch, bg_t, status = fit_clean_residual_gpu(raw, tuple(refs), device, "svd6")
    t1 = time.perf_counter()
    if bg_t is None or res_4ch is None:
        raise RuntimeError(f"{spec['frame_id']}: fit_clean_residual_gpu failed status={status}")
    w = physics_v3_native_mask(raw, bg_t, spec["group"], spec["pitch"], device)
    t2 = time.perf_counter()
    w = np.ascontiguousarray(w, dtype=np.uint8)

    bg_np = bg_t.detach().float().cpu().numpy()
    meta = dict(
        version=V31_VERSION,
        recipe=V31_RECIPE,
        key=key,
        frame_id=spec["frame_id"],
        clip_id=spec["clip_id"],
        split=spec["split"],
        group=spec["group"],
        pitch=spec["pitch"],
        shape=list(shape),
        raw_source=spec["raw_source"],
        raw_sha256=spec["raw_sha256"],
        refs_sha256=refs_sha,
        n_refs=len(refs),
        refs=refs,
        status=status,
        hard_pixels=int(np.count_nonzero(w == 0)),
        soft_pixels=int(np.count_nonzero(w == 51)),
        bg_weight_pixels=int(np.count_nonzero(w == 255)),
        bg_mean=float(bg_np.mean()),
        bg_min=float(bg_np.min()),
        bg_max=float(bg_np.max()),
        fit_elapsed_s=round(t1 - t0, 4),
        mask_elapsed_s=round(t2 - t1, 4),
        elapsed_s=round(t2 - t0, 4),
        device=str(device),
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        code_fingerprint=fp,
        cache_hit=False,
        created_at=datetime.now().isoformat(timespec="seconds"),
    )
    npy, mpath = v31_paths(key)
    atomic_save_npy(npy, w)
    atomic_write_json(mpath, meta)
    return w, meta


def _v31_clip_worker(clip_specs: list[dict]) -> list[dict]:
    """Worker: compute v3.1 masks for all anchors of one clip (one SVD6 basis fit)."""
    import torch

    torch.set_num_threads(4)
    device = _device()
    rows = []
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for i, spec in enumerate(clip_specs):
        w, meta = _v31_compute(spec, device)
        rows.append(
            dict(
                frame_id=spec["frame_id"],
                clip_id=spec["clip_id"],
                split=spec["split"],
                group=spec["group"],
                anchor_index=spec["anchor_index"],
                key=meta["key"],
                npy=str(v31_paths(meta["key"])[0]),
                meta=str(v31_paths(meta["key"])[1]),
                hard_pixels=meta["hard_pixels"],
                soft_pixels=meta["soft_pixels"],
                fit_elapsed_s=meta["fit_elapsed_s"],
                mask_elapsed_s=meta["mask_elapsed_s"],
                elapsed_s=meta["elapsed_s"],
                first_in_clip=bool(i == 0),
                cache_hit=meta["cache_hit"],
                status=meta["status"],
            )
        )
    peak = float(torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else 0.0
    for r in rows:
        r["worker_peak_mib"] = round(peak, 1)
    return rows


def run_v31(scope: str, workers: int = 1, frames_file: str | None = None) -> dict:
    """Generate all v3.1 masks for a scope; returns summary dict."""
    if frames_file:
        keep = {x.strip() for x in Path(frames_file).read_text(encoding="utf-8").splitlines() if x.strip()}
        specs = [s for s in anchor_specs("all") if s["frame_id"] in keep]
    else:
        specs = anchor_specs(scope)
    by_clip: dict[str, list[dict]] = {}
    for s in specs:
        by_clip.setdefault(s["clip_id"], []).append(s)
    groups = [by_clip[c] for c in sorted(by_clip)]
    t0 = time.perf_counter()
    all_rows: list[dict] = []
    if workers <= 1:
        for gi, g in enumerate(groups):
            rows = _v31_clip_worker(g)
            all_rows.extend(rows)
            print(
                f"[v31 {scope}] clip {gi + 1}/{len(groups)} {g[0]['clip_id']}: "
                f"hard={[r['hard_pixels'] for r in rows]} elapsed={sum(r['elapsed_s'] for r in rows):.2f}s",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_v31_clip_worker, g): g[0]["clip_id"] for g in groups}
            done = 0
            for fut in as_completed(futs):
                cid = futs[fut]
                rows = fut.result()
                all_rows.extend(rows)
                done += 1
                if done % 10 == 0 or done == len(futs):
                    print(f"[v31 {scope}] clips {done}/{len(futs)} (last {cid}) elapsed={time.perf_counter() - t0:.1f}s", flush=True)
    wall = time.perf_counter() - t0
    all_rows.sort(key=lambda r: r["frame_id"])
    print(f"[v31 {scope}] done frames={len(all_rows)} wall={wall:.1f}s", flush=True)
    return dict(scope=scope, frames=len(all_rows), wall_s=wall, rows=all_rows)


# --------------------------------------------------------- observation masks


def robust_sigma(stack: np.ndarray, sample: int = 200_000) -> float:
    """Robust per-frame noise from consecutive-frame differences (frozen svd6ica1 definition)."""
    t = stack.shape[0]
    if t < 2:
        return 2.0
    flat = stack.reshape(t, -1)
    rng = np.random.default_rng(12345)
    idx = rng.choice(flat.shape[1], size=min(sample, flat.shape[1]), replace=False)
    d = np.abs(np.diff(flat[:, idx], axis=0))
    return float(max(1.0, 1.4826 * np.median(d) / math.sqrt(2.0)))


def _disk(radius: int) -> np.ndarray:
    r = int(max(1, radius))
    yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
    return (xx * xx + yy * yy <= r * r).astype(np.uint8)


def _mask_cfg_sha(cfg: dict) -> str:
    return sha256_text(json.dumps(cfg, sort_keys=True, separators=(",", ":")))


def obs_reference_indices(seq_len: int, target_idx: int, exclude_offsets=(-1, 0, 1)) -> list[int]:
    """Reference indices: all frames except target and its immediate neighbours (existing ones)."""
    bad = {target_idx + d for d in exclude_offsets if 0 <= target_idx + d < seq_len}
    return [i for i in range(seq_len) if i not in bad]


def build_obs_background(
    ref_imgs: np.ndarray,
    target_img: np.ndarray,
    cfg: dict | None = None,
) -> tuple[np.ndarray, dict]:
    """Protected robust temporal mean background from 9-10 particle-laden observations.

    Parameters follow the frozen ``MaskConfig`` protection semantics so the
    observation-only mask uses the same notion of "protected compact particle
    core" as the frozen SVD6 pipeline, adapted to a 9-10 reference window:
    per-reference moving protection (dilated compact residual vs temporal
    median), window-level static dark-core protection (dilated broad-blur minus
    median), saturation/dark/border exclusion, 20% trimmed mean when >=4 valid
    references, median for 1-3 valid (weak), temporal-median fallback for 0
    valid, then a global brightness offset fitted on shielded target probes.
    """
    import cv2

    cfg = cfg or OBS_CFG
    r, h, w = ref_imgs.shape
    stack = ref_imgs.astype(np.float32)
    sigma = robust_sigma(ref_imgs)
    common = np.median(stack, axis=0)
    common = np.where(np.isfinite(common), common, 128.0).astype(np.float32)

    yy, xx = np.mgrid[0:h, 0:w]
    border_px = int(cfg["border_px"])
    border = (yy < border_px) | (yy >= h - border_px) | (xx < border_px) | (xx >= w - border_px)

    # window-level static particle cores (slow particles baked into the median)
    blur = cv2.GaussianBlur(common, (0, 0), 12.0)
    static_core = ((blur - common) > max(cfg["static_floor_dn"], cfg["static_sigma"] * sigma)) & ~border
    static_core = cv2.dilate(static_core.astype(np.uint8), _disk(int(cfg["static_dilate_px"]))) > 0

    valid = np.zeros((r, h, w), dtype=bool)
    prot_frac = []
    move_disk = _disk(int(cfg["protect_dilate_px"]))
    thr = max(cfg["moving_floor_dn"], cfg["moving_sigma"] * sigma)
    for i in range(r):
        d = stack[i] - common
        ad = np.abs(d)
        hp = ad - cv2.GaussianBlur(ad, (0, 0), 6.0)
        cand = (ad > thr) & (hp > cfg["highfreq_frac"] * thr)
        prot = cv2.dilate(cand.astype(np.uint8), move_disk) > 0
        prot |= static_core
        v = (~prot) & (~border) & (ref_imgs[i] > cfg["dark_floor_dn"]) & (ref_imgs[i] < cfg["saturation_dn"])
        valid[i] = v
        prot_frac.append(float((~v).mean()))

    count = valid.sum(axis=0).astype(np.int32)
    # per-pixel protected robust mean; invalid entries -> +inf so valid values sort first
    vals = stack.copy()
    vals[~valid] = np.inf
    vals.sort(axis=0)
    trimmed = np.zeros((h, w), dtype=np.float32)
    weak = np.zeros((h, w), dtype=bool)
    fallback = np.zeros((h, w), dtype=bool)
    for c in range(1, r + 1):
        cm = count == c
        if not cm.any():
            continue
        if c >= int(cfg["min_trim_samples"]):
            lo = int(math.floor(cfg["trim_frac"] * c))
            hi = c - lo
            trimmed[cm] = vals[lo:hi, cm].mean(axis=0)
        else:
            weak[cm] = True
            trimmed[cm] = vals[c // 2, cm]
    none = count == 0
    fallback[none] = True
    trimmed[none] = common[none]
    bg_mean = trimmed.copy()

    # global brightness offset on shielded target probes (target probes only, no reference leakage)
    ri = target_img.astype(np.float32) - bg_mean
    ad = np.abs(ri)
    blur_ri = cv2.blur(cv2.blur(ad, (9, 9)), (9, 9))
    compact = np.clip(ad - blur_ri, 0.0, None)
    shield = cv2.dilate((compact > max(cfg["offset_shield_floor_dn"], cfg["offset_shield_sigma"] * sigma)).astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    ob = int(cfg["offset_border_px"])
    t_border = (yy < ob) | (yy >= h - ob) | (xx < ob) | (xx >= w - ob)
    t_ok = (target_img > cfg["dark_floor_dn"]) & (target_img < cfg["saturation_dn"])
    probes = (~shield) & (~t_border) & t_ok
    n_probe = int(probes.sum())
    if n_probe >= int(cfg["offset_min_probes"]):
        offset = float(np.median(ri[probes]))
    else:
        fallback_probe = (~t_border) & t_ok
        offset = float(np.median(ri[fallback_probe])) if fallback_probe.any() else 0.0
    bg_t = np.clip(bg_mean + offset, 0.0, 255.0).astype(np.float32)

    info = dict(
        n_refs=int(r),
        sigma_dn=round(float(sigma), 4),
        offset_dn=round(offset, 4),
        n_probes=n_probe,
        probe_frac=round(float(n_probe / max(1, h * w)), 5),
        mean_valid_frac=round(float(valid.mean()), 5),
        static_core_frac=round(float(static_core.mean()), 5),
        mean_reference_protected_frac=round(float(np.mean(prot_frac)), 5),
        weak_frac=round(float(weak.mean()), 5),
        noobs_frac=round(float(fallback.mean()), 5),
        count_hist={str(k): int((count == k).sum()) for k in range(0, r + 1)},
        bg_mean_dn=round(float(bg_t.mean()), 3),
        bg_min=round(float(bg_t.min()), 3),
        bg_max=round(float(bg_t.max()), 3),
    )
    return bg_t, info


def lead_bg_context(bg_source: str = "lead") -> dict:
    """Signature / config context for the observation background source.

    ``lead`` uses the training ``seq12_background.py`` static arm; ``own`` uses
    this module's independent protected robust mean (``OBS_CFG``).  The key
    commits to the module SHA-256, version strings, protection/BG config and
    frozen physics defaults, so a later protection edit invalidates the cache
    instead of silently mixing versions.
    """
    fp = frozen_code_fingerprint()
    own_sha = sha256_file(Path(__file__).resolve())
    if bg_source == "lead":
        import seq12_background as sb

        cfg = sb.BGConfig()
        mod_sha = sha256_file(Path(sb.__file__).resolve())
        cfg_dict = json.loads(json.dumps(cfg.as_dict()))
        signature = dict(
            bg_source="lead_static",
            obs_version=OBS_VERSION_LEAD,
            seq12_background_sha256=mod_sha,
            bg_module=sb.BG_VERSION,
            protect_version=sb.PROTECT_VERSION,
            bg_config=cfg_dict,
            bg_config_sha=cfg.sha(),
            physics_defaults=fp.get("physics_defaults"),
            frozen_modules_sha256=fp["combined_sha256"],
            seq12_masks_sha256=own_sha,
            proposal="physics_v3_native_mask(target_observed, static_arm_bg, defaults)",
        )
        version = OBS_VERSION_LEAD
        extra = dict(module=sb, cfg=cfg, module_sha=mod_sha, bg_module=sb.BG_VERSION, protect_version=sb.PROTECT_VERSION, bg_config=cfg_dict, bg_config_sha=cfg.sha())
    elif bg_source == "own":
        cfg_sha = _mask_cfg_sha(OBS_CFG)
        signature = dict(
            bg_source="own_protected_robust_mean",
            obs_version=OBS_VERSION,
            bg_cfg=OBS_CFG,
            bg_config_sha=cfg_sha,
            physics_defaults=fp.get("physics_defaults"),
            frozen_modules_sha256=fp["combined_sha256"],
            seq12_masks_sha256=own_sha,
            proposal="physics_v3_native_mask(target_observed, own_protected_robust_mean_bg, defaults)",
        )
        version = OBS_VERSION
        extra = dict(cfg=OBS_CFG)
    else:
        raise ValueError(f"unknown bg_source {bg_source!r}")
    sig = sha256_text(json.dumps(signature, sort_keys=True, ensure_ascii=False))
    return dict(version=version, bg_source=bg_source, bg_sig=sig, signature=signature, **extra)


def obs_key(
    obs_shas: list[str],
    seq_index: int,
    offset: int,
    group: str,
    pitch: float,
    shape: tuple[int, int],
    bg_sig: str,
) -> str:
    payload = (
        f"obs|obs={'|'.join(obs_shas)}|target_index={seq_index}|offset={offset}|group={group}"
        f"|pitch={pitch:.9f}|hw={shape[0]}x{shape[1]}|bgsig={bg_sig}"
    )
    return sha256_text(payload)


def obs_paths(key: str) -> tuple[Path, Path]:
    return OBS_DIR / f"obs_{key[:24]}.npy", OBS_DIR / f"obs_{key[:24]}.json"


def lead_clip_cores(imgs: list[np.ndarray], group: str, pitch: float, device, cfg) -> list[dict]:
    """Per-frame observed-image focal cores once per clip (reused by all 6 targets)."""
    import seq12_background as sb

    return [sb.frame_focal_core(im, pitch, group, device, cfg.protect) for im in imgs]


def lead_target_protection(
    imgs: list[np.ndarray],
    cores: list[dict],
    target_idx: int,
    offsets: list[int],
    target_offset: int,
    group: str,
    pitch: float,
    device,
    cfg,
) -> tuple[dict, list[int], list[int], list[int]]:
    """Build the v2 slow-median + focal protection for one target (same as training path).

    Mirrors ``seq12_background.background_for_clip_rows`` with the shared
    per-frame ``frame_focal_core`` cache: references exclude t-1, t, t+1; the
    slow footprint is the dilated focal core of the temporal median of the
    references; target probes use target focal core (``probe_ring_um``) plus the
    slow footprint.
    """
    import seq12_background as sb

    ref_offs, ex_offs = sb.reference_offsets(offsets, target_offset)
    by_off = {int(o): j for j, o in enumerate(offsets)}
    ref_idx = [by_off[int(o)] for o in ref_offs]
    ref_imgs = [imgs[j] for j in ref_idx]
    prot = sb.build_protection(
        ref_imgs,
        imgs[target_idx],
        pitch,
        group,
        device,
        cfg.protect,
        ref_cores=[cores[j] for j in ref_idx],
        target_core=cores[target_idx],
    )
    return prot, ref_offs, ex_offs, ref_idx


def _obs_compute(
    spec: dict,
    device,
    *,
    imgs: list[np.ndarray] | None = None,
    cores: list[dict] | None = None,
    bg_source: str = "lead",
    ctx: dict | None = None,
) -> tuple[np.ndarray, dict]:
    """Compute (or load) one observation-only mask.

    Only ``observed_path`` pixels enter the background and proposal.  For
    ``bg_source='lead'`` the target's training static-arm background is built
    by ``seq12_background.estimate_background`` (same protection/mean/probe
    logic as training) and fed to the frozen ``physics_v3_native_mask``.
    """
    import torch

    from native_mask_v3 import physics_v3_native_mask

    if imgs is None:
        imgs = []
        for p, e in zip(spec["observed_paths"], spec["observed_sha256"]):
            p = resolve_observed_path(p, spec.get("clip_id"))
            a = read_gray(p)
            if sha256_file(p) != e:
                raise ValueError(f"observed sha mismatch: {p}")
            imgs.append(a)
    shape = (int(imgs[0].shape[0]), int(imgs[0].shape[1]))
    target_idx = int(spec["seq_index"])
    ctx = ctx or lead_bg_context(bg_source)
    key = obs_key(list(spec["observed_sha256"]), target_idx, int(spec["offset"]), spec["group"], spec["pitch"], shape, ctx["bg_sig"])
    npy, mpath = obs_paths(key)
    if npy.is_file() and mpath.is_file():
        arr = np.load(npy)
        meta = dict(read_json(mpath), cache_hit=True)
        if arr.shape != shape:
            raise ValueError(f"obs cache shape mismatch {npy}: {arr.shape} != {shape}")
        return np.asarray(arr), meta

    fp = frozen_code_fingerprint()
    own_sha = sha256_file(Path(__file__).resolve())
    t0 = time.perf_counter()
    if bg_source == "lead":
        import seq12_background as sb

        cfg = ctx["cfg"]
        offsets = [int(o) for o in spec["offsets"]]
        if cores is None:
            cores = lead_clip_cores(imgs, spec["group"], spec["pitch"], device, cfg)
        protection, ref_offs, ex_offs, ref_idx = lead_target_protection(
            imgs, cores, target_idx, offsets, int(spec["offset"]), spec["group"], spec["pitch"], device, cfg
        )
        out = sb.estimate_background(
            target=imgs[target_idx],
            references=[imgs[j] for j in ref_idx],
            pitch_um=spec["pitch"],
            group=spec["group"],
            ref_offsets=ref_offs,
            target_offset=int(spec["offset"]),
            protection=protection,
            cfg=cfg,
            device=device,
        )
        bg_np = np.asarray(out["static"]["bg"], dtype=np.float32)
        diag = json.loads(json.dumps(out["diagnostics"], ensure_ascii=False))
        diag["excluded_offsets"] = list(ex_offs)
        diag["ref_offsets"] = list(ref_offs)
        diag["static_bg_mean"] = round(float(bg_np.mean()), 3)
        diag["static_bg_min"] = round(float(bg_np.min()), 3)
        diag["static_bg_max"] = round(float(bg_np.max()), 3)
        status = out["static"]["status"]
        del out
        bg_info = dict(
            support_ge4_frac=diag["support_ge4_frac"],
            support_lt4_frac=round(1.0 - float(diag["support_ge4_frac"]), 5),
            support_zero_frac=diag["support_zero_frac"],
            static_offset=diag["static_offset"],
            n_probes=diag["probes"],
            target_protect_frac=diag["target_protect_frac"],
            ref_protect_frac_mean=diag["ref_protect_frac_mean"],
            ref_focus_frac_mean=diag["ref_focus_frac_mean"],
            static_status=status,
            bg_mean_dn=diag["static_bg_mean"],
        )
        ref_offsets_meta = list(ref_offs)
        ref_indices_meta = list(ref_idx)
        excluded_offsets_meta = list(ex_offs)
    else:
        ref_idx = obs_reference_indices(len(imgs), target_idx, OBS_CFG["exclude_offsets"])
        ref_imgs = np.stack([imgs[j] for j in ref_idx])
        target_img = imgs[target_idx]
        bg_np, own_info = build_obs_background(ref_imgs, target_img, OBS_CFG)
        diag = dict(own_info)
        ex_offs = [o for o in spec["offsets"] if abs(int(o) - int(spec["offset"])) <= 1]
        ref_offsets_meta = [int(o) for o in spec["offsets"] if int(o) not in ex_offs]
        ref_indices_meta = list(ref_idx)
        excluded_offsets_meta = ex_offs
        diag["excluded_offsets"] = list(ex_offs)
        diag["ref_offsets"] = list(ref_offsets_meta)
        status = "own_protected_robust_mean"
        bg_info = dict(
            support_ge4_frac=round(1.0 - float(own_info["weak_frac"]) - float(own_info["noobs_frac"]), 5),
            support_lt4_frac=round(float(own_info["weak_frac"]) + float(own_info["noobs_frac"]), 5),
            support_zero_frac=own_info["noobs_frac"],
            static_offset=own_info["offset_dn"],
            n_probes=own_info["n_probes"],
            target_protect_frac=own_info["mean_reference_protected_frac"],
            ref_protect_frac_mean=own_info["mean_reference_protected_frac"],
            ref_focus_frac_mean=None,
            static_status=status,
            bg_mean_dn=own_info["bg_mean_dn"],
        )
    t1 = time.perf_counter()
    bg_t = torch.as_tensor(bg_np, dtype=torch.float32, device=device)
    w = physics_v3_native_mask(imgs[target_idx], bg_t, spec["group"], spec["pitch"], device)
    t2 = time.perf_counter()
    w = np.ascontiguousarray(w, dtype=np.uint8)
    meta = dict(
        version=ctx["version"],
        key=key,
        frame_id=spec["frame_id"],
        clip_id=spec["clip_id"],
        split=spec["split"],
        group=spec["group"],
        pitch=spec["pitch"],
        shape=list(shape),
        seq_index=target_idx,
        offset=spec["offset"],
        offsets=list(spec["offsets"]),
        observed_paths=[resolve_observed_path(p, spec.get("clip_id")) for p in spec["observed_paths"]],
        observed_sha256=spec["observed_sha256"],
        observed_seq_sha256=sha256_text("|".join(spec["observed_sha256"])),
        ref_offsets=ref_offsets_meta,
        ref_indices=ref_indices_meta,
        excluded_offsets=excluded_offsets_meta,
        n_refs=len(ref_indices_meta),
        bg_source=ctx["bg_source"],
        bg_signature=ctx["signature"],
        bg_sig=ctx["bg_sig"],
        bg_diagnostics=diag,
        bg_info=bg_info,
        bg_status=status,
        proposal="frozen physics_v3_native_mask(target_observed, bg, defaults)",
        hard_pixels=int(np.count_nonzero(w == 0)),
        soft_pixels=int(np.count_nonzero(w == 51)),
        bg_weight_pixels=int(np.count_nonzero(w == 255)),
        bg_elapsed_s=round(t1 - t0, 4),
        mask_elapsed_s=round(t2 - t1, 4),
        elapsed_s=round(t2 - t0, 4),
        device=str(device),
        torch_version=torch.__version__,
        code_fingerprint=dict(combined_sha256=fp["combined_sha256"], physics_defaults=fp.get("physics_defaults")),
        seq12_masks_sha256=own_sha,
        cache_hit=False,
        created_at=datetime.now().isoformat(timespec="seconds"),
    )
    atomic_save_npy(npy, w)
    atomic_write_json(mpath, meta)
    return w, meta


def _obs_clip_worker(clip_specs: list[dict], bg_source: str = "lead") -> list[dict]:
    import torch

    torch.set_num_threads(4)
    device = _device()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    ctx = lead_bg_context(bg_source)
    # load + verify the 12 observations once per clip
    first = clip_specs[0]
    imgs = []
    for p, e in zip(first["observed_paths"], first["observed_sha256"]):
        p = resolve_observed_path(p, first.get("clip_id"))
        a = read_gray(p)
        if sha256_file(p) != e:
            raise ValueError(f"observed sha mismatch: {p}")
        imgs.append(a)
    cores = None
    rows = []
    t_clip = time.perf_counter()
    for spec in clip_specs:
        # compute key first; only build protections when at least one mask is missing
        shape = (int(imgs[0].shape[0]), int(imgs[0].shape[1]))
        key = obs_key(list(spec["observed_sha256"]), int(spec["seq_index"]), int(spec["offset"]), spec["group"], spec["pitch"], shape, ctx["bg_sig"])
        npy, mpath = obs_paths(key)
        if not (npy.is_file() and mpath.is_file()) and bg_source == "lead" and cores is None:
            cfg = ctx["cfg"]
            t_p = time.perf_counter()
            cores = lead_clip_cores(imgs, spec["group"], spec["pitch"], device, cfg)
            print(f"[obs] {spec['clip_id']}: {len(cores)} frame focal cores {time.perf_counter() - t_p:.2f}s", flush=True)
        w, meta = _obs_compute(spec, device, imgs=imgs, cores=cores, bg_source=bg_source, ctx=ctx)
        rows.append(
            dict(
                frame_id=spec["frame_id"],
                clip_id=spec["clip_id"],
                split=spec["split"],
                group=spec["group"],
                offset=spec["offset"],
                key=meta["key"],
                npy=str(obs_paths(meta["key"])[0]),
                meta=str(obs_paths(meta["key"])[1]),
                hard_pixels=meta["hard_pixels"],
                soft_pixels=meta["soft_pixels"],
                bg_elapsed_s=meta["bg_elapsed_s"],
                mask_elapsed_s=meta["mask_elapsed_s"],
                elapsed_s=meta["elapsed_s"],
                cache_hit=meta["cache_hit"],
                support_lt4_frac=meta["bg_info"]["support_lt4_frac"],
                support_zero_frac=meta["bg_info"]["support_zero_frac"],
                static_offset=meta["bg_info"]["static_offset"],
                bg_status=meta["bg_status"],
            )
        )
    peak = float(torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else 0.0
    for r in rows:
        r["worker_peak_mib"] = round(peak, 1)
        r["clip_elapsed_s"] = round(time.perf_counter() - t_clip, 3)
    return rows


def run_obs(scope: str, workers: int = 1, frames_file: str | None = None, bg_source: str = "lead") -> dict:
    specs = full_anchor_specs(scope)
    if frames_file:
        keep = {x.strip() for x in Path(frames_file).read_text(encoding="utf-8").splitlines() if x.strip()}
        specs = [s for s in specs if s["frame_id"] in keep]
    by_clip: dict[str, list[dict]] = {}
    for s in specs:
        by_clip.setdefault(s["clip_id"], []).append(s)
    groups = [by_clip[c] for c in sorted(by_clip)]
    t0 = time.perf_counter()
    all_rows: list[dict] = []
    if workers <= 1:
        for gi, g in enumerate(groups):
            rows = _obs_clip_worker(g, bg_source)
            all_rows.extend(rows)
            print(
                f"[obs {scope}] clip {gi + 1}/{len(groups)} {g[0]['clip_id']}: "
                f"hard={[r['hard_pixels'] for r in rows]} clip_elapsed={rows[0].get('clip_elapsed_s')}s",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_obs_clip_worker, g, bg_source): g[0]["clip_id"] for g in groups}
            done = 0
            for fut in as_completed(futs):
                cid = futs[fut]
                rows = fut.result()
                all_rows.extend(rows)
                done += 1
                if done % 5 == 0 or done == len(futs):
                    print(f"[obs {scope}] clips {done}/{len(futs)} (last {cid}) elapsed={time.perf_counter() - t0:.1f}s", flush=True)
    wall = time.perf_counter() - t0
    all_rows.sort(key=lambda r: r["frame_id"])
    print(f"[obs {scope}] done frames={len(all_rows)} wall={wall:.1f}s", flush=True)
    return dict(scope=scope, frames=len(all_rows), wall_s=wall, rows=all_rows, bg_source=bg_source)


# ------------------------------------------------------------------ indexes


def scan_cache(subdir: Path) -> list[dict]:
    """Read all sidecar JSON metadata in a cache subdir (sorted by frame_id)."""
    out = []
    if not subdir.is_dir():
        return out
    for p in sorted(subdir.glob("*.json")):
        if p.name in ("index.json", "README.md"):
            continue
        try:
            out.append(read_json(p))
        except Exception as exc:  # pragma: no cover
            print(f"[warn] unreadable sidecar {p}: {exc}", flush=True)
    out.sort(key=lambda m: m.get("frame_id", ""))
    return out


def _v31_index_rows() -> list[dict]:
    rows = []
    for m in scan_cache(V31_DIR):
        rows.append(
            dict(
                frame_id=m["frame_id"],
                clip_id=m["clip_id"],
                split=m["split"],
                group=m["group"],
                key=m["key"],
                npy=str(v31_paths(m["key"])[0]),
                raw_sha256=m["raw_sha256"],
                refs_sha256=m["refs_sha256"],
                n_refs=m["n_refs"],
                hard_pixels=m["hard_pixels"],
                soft_pixels=m["soft_pixels"],
                bg_weight_pixels=m["bg_weight_pixels"],
                status=m["status"],
                fit_elapsed_s=m["fit_elapsed_s"],
                mask_elapsed_s=m["mask_elapsed_s"],
                elapsed_s=m["elapsed_s"],
                created_at=m["created_at"],
            )
        )
    return rows


def _obs_index_rows() -> list[dict]:
    rows = []
    for m in scan_cache(OBS_DIR):
        bi = m.get("bg_info", {})
        rows.append(
            dict(
                frame_id=m["frame_id"],
                clip_id=m["clip_id"],
                split=m["split"],
                group=m["group"],
                key=m["key"],
                npy=str(obs_paths(m["key"])[0]),
                n_refs=m["n_refs"],
                ref_offsets=";".join(str(o) for o in m.get("ref_offsets", [])),
                observed_seq_sha256=m["observed_seq_sha256"],
                seq_index=m["seq_index"],
                offset=m["offset"],
                bg_source=m.get("bg_source"),
                bg_version=m.get("version"),
                bg_status=m.get("bg_status"),
                bg_sig=m.get("bg_sig"),
                seq12_background_sha256=(m.get("bg_signature", {}) or {}).get("seq12_background_sha256"),
                support_lt4_frac=bi.get("support_lt4_frac"),
                support_zero_frac=bi.get("support_zero_frac"),
                static_offset=bi.get("static_offset"),
                hard_pixels=m["hard_pixels"],
                soft_pixels=m["soft_pixels"],
                bg_elapsed_s=m["bg_elapsed_s"],
                mask_elapsed_s=m["mask_elapsed_s"],
                elapsed_s=m["elapsed_s"],
                created_at=m["created_at"],
            )
        )
    return rows


def write_indexes() -> dict:
    CACHE.mkdir(parents=True, exist_ok=True)
    v31_rows = _v31_index_rows()
    obs_rows = _obs_index_rows()
    write_csv(CACHE / "v31_index.csv", v31_rows)
    write_csv(CACHE / "obs_index.csv", obs_rows)
    obs_versions = sorted({str(r.get("bg_version")) for r in obs_rows if r.get("bg_version")})
    write_json(
        CACHE / "index.json",
        dict(
            generated_at=datetime.now().isoformat(timespec="seconds"),
            v31_version=V31_VERSION,
            obs_version=OBS_VERSION_LEAD,
            obs_versions_present=obs_versions,
            v31_frames=len(v31_rows),
            v31_clips=len({r["clip_id"] for r in v31_rows}),
            v31_by_split={s: sum(1 for r in v31_rows if r["split"] == s) for s in sorted({r["split"] for r in v31_rows})},
            obs_frames=len(obs_rows),
            obs_clips=len({r["clip_id"] for r in obs_rows}),
            obs_by_split={s: sum(1 for r in obs_rows if r["split"] == s) for s in sorted({r["split"] for r in obs_rows})},
            v31_index="v31_index.csv",
            obs_index="obs_index.csv",
        ),
    )
    return dict(v31=len(v31_rows), obs=len(obs_rows))


def cache_maps(kind: str) -> dict[str, dict]:
    """``frame_id -> newest sidecar metadata`` for ``kind`` in {'v31', 'obs'}."""
    sub = V31_DIR if kind == "v31" else OBS_DIR
    out: dict[str, dict] = {}
    for m in scan_cache(sub):
        fid = m.get("frame_id")
        prev = out.get(fid)
        if prev is None or str(m.get("created_at", "")) >= str(prev.get("created_at", "")):
            out[fid] = m
    return out


def load_obs_mask(spec: dict, obs_map: dict[str, dict] | None = None) -> tuple[np.ndarray | None, dict | None]:
    """Load the cached observation mask for a full anchor spec (no computation).

    Looks up by ``frame_id`` and verifies the 12-frame ordered observation SHA,
    so it stays valid even if the background module is edited later (the meta
    records the version that actually produced the cached mask).
    """
    obs_map = obs_map if obs_map is not None else cache_maps("obs")
    meta = obs_map.get(spec["frame_id"])
    if meta is None:
        return None, None
    want = sha256_text("|".join(spec["observed_sha256"]))
    if meta.get("observed_seq_sha256") != want:
        return None, None
    npy = obs_paths(meta["key"])[0]
    if not npy.is_file():
        return None, None
    return np.load(npy), meta


def load_v31_mask(spec: dict, v31_map: dict[str, dict] | None = None) -> tuple[np.ndarray | None, dict | None]:
    """Load the cached v3.1 mask for an anchor spec (no computation)."""
    v31_map = v31_map if v31_map is not None else cache_maps("v31")
    meta = v31_map.get(spec["frame_id"])
    if meta is None:
        return None, None
    if meta.get("raw_sha256") != spec["raw_sha256"]:
        return None, None
    npy = v31_paths(meta["key"])[0]
    if not npy.is_file():
        return None, None
    return np.load(npy), meta


# ------------------------------------------------------------------- README


def write_cache_readme() -> Path:
    """Document cache layout / key format / coverage / timings for train-dev reuse."""
    v31_rows = _v31_index_rows()
    obs_rows = _obs_index_rows()
    idx = read_json(CACHE / "index.json") if (CACHE / "index.json").is_file() else {}
    fp = frozen_code_fingerprint()
    lines = []
    lines.append("# `temp/cache/v31_neg/` 缓存说明（mask-bridge 维护，2026-12-15）\n")
    lines.append("## 1. 目录\n")
    lines.append("| 路径 | 内容 |\n| --- | --- |")
    lines.append("| `v31/v31_<key24>.npy` | 历史 v3.1 负监督权重，uint8 `{0, 51, 255}` = 权重 `{0.0, 0.2, 1.0}`，shape `(H, W)` |")
    lines.append("| `v31/v31_<key24>.json` | 每帧 sidecar：raw sha、refs sha、refs 列表、hard/soft 像素数、背景统计、耗时、代码指纹 |")
    lines.append("| `obs/obs_<key24>.npy` | 十二帧带粒观测掩膜（obs 版本），uint8 `{0, 51, 255}` |")
    lines.append("| `obs/obs_<key24>.json` | 每帧 sidecar：12 帧观测 sha、目标索引、参考索引、保护/回退统计、耗时 |")
    lines.append("| `v31_index.csv` / `obs_index.csv` / `index.json` | 全部缓存索引（供 train-dev 直接查表） |")
    lines.append("| `temp/cache/v31_neg/README.md` | 本文件 |\n")
    lines.append("**不覆盖已有缓存**：所有写入都用 `tmp + os.replace`，且目标文件已存在时跳过；重复运行命中缓存（`cache_hit=true`），不重算。\n")
    lines.append("## 2. 版本与键格式\n")
    lines.append(f"- v31 版本：`{V31_VERSION}`；配方：`{V31_RECIPE}`。")
    lines.append(
        f"- obs 版本：`{OBS_VERSION_LEAD}`；背景＝共享训练模块 `seq12_background.py` 的 **static 臂**"
        f"（v2 慢核中值保护：参考帧/目标各用冻结 v3.1 focal 核心提议 `physics_v3_native_mask(img, None, ...)`（含 soft）；"
        f"参考侧另加参考集时序中值 focal 核心的慢核 footprint，按 `ref_ring_um=40` 膨胀（CF2 4 px / CF3 6 px）；"
        f"参考帧排除 `t-1,t,t+1`；`build_protection` + `estimate_background` 只取 static `bg`，POD 臂不参与掩膜），"
        f"再调用冻结 `physics_v3_native_mask(observed, static_bg, group, pitch)`；`bg_source='own'` 的独立保护稳健均值实现（`{OBS_VERSION}`）保留作敏感性对照。"
    )
    lines.append(
        "- obs 键内 `bgsig` 提交：`seq12_background.py` SHA-256、`BG_VERSION` / `PROTECT_VERSION`、"
        "`ProtectConfig`/`BGConfig` 全量配置与 sha、冻结物理提议默认阈值、`seq12_masks.py` SHA-256；"
        "因此保护半径/persistence 逻辑一改，旧缓存自动失效并重算。"
    )
    lines.append(f"- 冻结模块指纹：`native_mask_v3={fp['sha256'].get('native_mask_v3','')[:16]}…`, `svd6fit={fp['sha256'].get('svd6fit','')[:16]}…`, `svd6ica1={fp['sha256'].get('svd6ica1','')[:16]}…`, 合并 `{fp['combined_sha256'][:16]}…`。")
    lines.append("- **v31 键** = `sha256(V31_VERSION | raw=<raw_sha256> | refs=<refs_sha256> | group | pitch | hw | code=<frozen combined sha>)`；`refs_sha256 = sha256(join_i \"i:sha256(ref_i)\")`，`refs` 为主库 `frames.csv` 的 24 张历史参考（按原顺序）。")
    lines.append("- **obs 键** = `sha256(\"obs|obs=<12 帧 observed_sha256 以 | 连接>|target_index=<目标在 12 帧中的下标>|offset=<锚点 offset>|group|pitch|hw|bgsig=<背景签名 sha>\")`。")
    lines.append("- 文件名取 `key` 的前 24 位十六进制；完整 key、raw/refs/观测哈希、版本、代码 SHA-256 全部记录在 sidecar JSON 中。\n")
    lines.append("## 3. 覆盖范围\n")
    lines.append(f"- v31 缓存：**{len(v31_rows)} 帧 / {len({r['clip_id'] for r in v31_rows})} clips**；split 分布：{idx.get('v31_by_split', {})}。")
    lines.append(f"- obs 缓存：**{len(obs_rows)} 帧 / {len({r['clip_id'] for r in obs_rows})} clips**；split 分布：{idx.get('obs_by_split', {})}。")
    lines.append("- 历史 v3.1 与十二帧渲染无关，可按 `temp/cache/v31_neg/v31_index.csv` 的 `frame_id` 直接取用；`frame_id` 即冻结主库 `clip_id/main/{0..5}`，与 `frames12.csv` 的 `role=target_anchor` 行一一对应。")
    lines.append("- 未命中缓存的帧用 `seq12_masks.py v31 --scope <scope>` 按需补算；`--frames-file` 可传 frame_id 列表。\n")
    lines.append("## 3.1 校验\n")
    val_csv = PROCESS / "logs" / "mask_bridge_validate_v31.csv"
    if val_csv.is_file():
        vr = read_csv(val_csv)
        exact = sum(1 for r in vr if str(r.get("exact")) in ("True", "true", "1"))
        lines.append(
            f"- **v3.1 复现校验**：234 张 test 锚点的 hard/soft 像素数与冻结 `native_truth_recovery/labels_hybrid_v1` 每帧标签内 "
            f"`v31_mask_hard_pixels` / `v31_mask_soft_pixels` 比较，**{exact}/{len(vr)} 帧完全相等**（`temp/logs/mask_bridge_validate_v31.csv`）。"
        )
    val_obs = LOG_DIR / "mask_bridge_validate_obs.json"
    if val_obs.is_file():
        vo = read_json(val_obs)
        lines.append(
            f"- **obs 集成校验**：本模块 obs 路径（每 clip 12 帧 `frame_focal_core` 缓存 + `build_protection` + `estimate_background`）"
            f"与共享训练入口 `seq12_background.background_for_clip_rows` 的 static 背景在 {vo.get('clip')} 上 "
            f"`bg_exact={vo.get('all_exact')}`、掩膜一致 `{vo.get('all_masks_equal')}`、缓存掩膜与重算一致 `{vo.get('all_cached_equal')}`"
            f"（`temp/logs/mask_bridge_validate_obs.json`）。"
        )
    lines.append("")
    lines.append("## 4. 复现命令\n")
    lines.append("```powershell")
    lines.append("$env:PYTHONIOENCODING=\"utf-8\"")
    lines.append("E:/processing program/venv/Scripts/python.exe \"E:/processing program/combustion foc/hybrid_ablation/seq12_masks.py\" v31 --scope all --workers 2")
    lines.append("E:/processing program/venv/Scripts/python.exe \"E:/processing program/combustion foc/hybrid_ablation/seq12_masks.py\" obs --scope test --workers 2")
    lines.append("E:/processing program/venv/Scripts/python.exe \"E:/processing program/combustion foc/hybrid_ablation/seq12_masks.py\" index")
    lines.append("```\n")
    lines.append("## 5. train-dev 复用方式\n")
    lines.append("```python")
    lines.append("import sys, numpy as np, csv")
    lines.append("from pathlib import Path")
    lines.append(r"HYB = Path(r'E:/processing program/combustion foc/hybrid_ablation')")
    lines.append("sys.path.insert(0, str(HYB))")
    lines.append("import seq12_masks as sm")
    lines.append("idx = {r['frame_id']: r for r in csv.DictReader(open(sm.CACHE / 'v31_index.csv', encoding='utf-8-sig'))}")
    lines.append("frame_id = 'train_CF2_001/main/0'   # 即 frames12.csv 中 role=target_anchor 行的 clip_id/main/{offset}")
    lines.append("w = np.load(idx[frame_id]['npy'])    # uint8 (H,W) in {0,51,255}; weight = w/255.0")
    lines.append("```")
    lines.append("- 训练损失中权重的含义与冻结 `train_overlap3d_v2_ablation.py` 一致：`neg_weight_u8` 直接读入，按 `w / 255.0` 作为背景负项权重；本缓存**仅供训练损失**，前向/验证推理不得读取。")
    lines.append("- `frames12.csv` 中 `role=target_anchor` 行的 `clip_id` + `offset`（0..5）即 `frame_id`；若与旧主库对齐，也等于 `clip_id/main/{offset}`。")
    lines.append("- 若需要按需补算（如自定义子集）：调用 `sm._v31_compute(spec, device)` 或 `sm.run_v31(scope, frames_file=...)`。\n")
    lines.append("## 6. 耗时记录\n")
    if v31_rows:
        fit = sum(r["fit_elapsed_s"] for r in v31_rows)
        mask = sum(r["mask_elapsed_s"] for r in v31_rows)
        firsts = [r for r in v31_rows if r.get("first_in_clip")] or v31_rows[:1]
        lines.append("### v3.1（RTX 5090 D v2，本机，单进程或 2 进程并行）\n")
        lines.append(f"- {len(v31_rows)} 帧合计：fit `{fit:.1f}s` + physics mask `{mask:.1f}s`（仅代表性首轮；cache 命中帧不重算）。")
        lines.append(f"- 每 clip 首个锚点含 SVD6 24 参考基拟合（约 3.2 s），同 clip 其余 5 帧约 0.01–0.20 s/帧；实测首轮单进程约 4 s/clip。")
        lines.append("- 逐帧 `fit_elapsed_s` / `mask_elapsed_s` / `elapsed_s` 见 `v31_index.csv`；每 worker 峰值显存约 `worker_peak_mib`（基准单帧约 0.9 GiB）。")
    if obs_rows:
        bg = sum(r["bg_elapsed_s"] for r in obs_rows)
        mask = sum(r["mask_elapsed_s"] for r in obs_rows)
        bgvers = sorted({str(r.get("bg_version")) for r in obs_rows if r.get("bg_version")})
        bgsrc = sorted({str(r.get("bg_source")) for r in obs_rows if r.get("bg_source")})
        bggit = sorted({str(r.get("seq12_background_sha256")) for r in obs_rows if r.get("seq12_background_sha256")})
        lines.append("### 十二帧观测掩膜\n")
        lines.append(f"- {len(obs_rows)} 帧合计：背景估计 `{bg:.1f}s` + physics proposal `{mask:.1f}s`（另有每 clip 一次 12 帧 protection 开销，见日志）；逐帧耗时见 `obs_index.csv`。")
        lines.append(f"- 版本：{bgvers}；背景来源：{bgsrc}；`seq12_background.py` SHA-256：{bggit}。")
    lines.append("")
    p = CACHE / "README.md"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


# ---------------------------------------------------------------------- CLI


def _log_path(tag: str) -> Path:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    return LOG_DIR / f"mask_bridge_{tag}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"


def _tee_log(path: Path):
    class _Tee:
        def __init__(self, fh):
            self.fh = fh

        def write(self, s):
            sys.__stdout__.write(s)
            self.fh.write(s)
            self.fh.flush()

        def flush(self):
            sys.__stdout__.flush()
            self.fh.flush()

    fh = open(path, "a", encoding="utf-8")
    old = sys.stdout
    sys.stdout = _Tee(fh)
    return old, fh


def main(argv=None):
    ap = argparse.ArgumentParser(description="seq12 mask bridge cache generator")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("v31", "obs"):
        p = sub.add_parser(name)
        p.add_argument("--scope", default="pilot", choices=["pilot", "test", "manual", "all"])
        p.add_argument("--workers", type=int, default=1)
        p.add_argument("--frames-file", default=None)
        if name == "obs":
            p.add_argument("--bg-source", default="lead", choices=["lead", "own"])
    p = sub.add_parser("align")
    p.add_argument("--scope", default="pilot", choices=["pilot", "test", "manual", "all"])
    p.add_argument("--out", default=None)
    sub.add_parser("index")
    sub.add_parser("readme")
    args = ap.parse_args(argv)

    CACHE.mkdir(parents=True, exist_ok=True)
    if args.cmd == "v31":
        logp = _log_path(f"v31_{args.scope}")
        old, fh = _tee_log(logp)
        try:
            print(f"[cmd] v31 scope={args.scope} workers={args.workers} log={logp}", flush=True)
            print(f"[code] frozen combined={frozen_code_fingerprint()['combined_sha256']}", flush=True)
            res = run_v31(args.scope, args.workers, args.frames_file)
            write_indexes()
            write_csv(CACHE / f"run_v31_{args.scope}.csv", res["rows"])
            summary = dict(cmd="v31", scope=args.scope, workers=args.workers, frames=res["frames"], wall_s=res["wall_s"], log=str(logp), generated_at=datetime.now().isoformat(timespec="seconds"))
            write_json(CACHE / f"run_v31_{args.scope}.json", summary)
            print(f"[done] {json.dumps(summary, ensure_ascii=False)}", flush=True)
        finally:
            sys.stdout = old
            fh.close()
    elif args.cmd == "obs":
        logp = _log_path(f"obs_{args.scope}")
        old, fh = _tee_log(logp)
        try:
            print(f"[cmd] obs scope={args.scope} workers={args.workers} bg_source={args.bg_source} log={logp}", flush=True)
            ctx = lead_bg_context(args.bg_source)
            print(f"[bg] version={ctx['version']} bg_sig={ctx['bg_sig'][:16]}... signature={json.dumps(ctx['signature'], ensure_ascii=False)}", flush=True)
            res = run_obs(args.scope, args.workers, args.frames_file, args.bg_source)
            write_indexes()
            write_csv(CACHE / f"run_obs_{args.scope}.csv", res["rows"])
            summary = dict(cmd="obs", scope=args.scope, workers=args.workers, bg_source=args.bg_source, bg_version=ctx["version"], bg_sig=ctx["bg_sig"], bg_signature=ctx["signature"], frames=res["frames"], wall_s=res["wall_s"], log=str(logp), generated_at=datetime.now().isoformat(timespec="seconds"))
            write_json(CACHE / f"run_obs_{args.scope}.json", summary)
            print(f"[done] {json.dumps(summary, ensure_ascii=False)}", flush=True)
        finally:
            sys.stdout = old
            fh.close()
    elif args.cmd == "align":
        rows = alignment_rows(args.scope)
        out = Path(args.out) if args.out else (PROCESS / "logs" / f"mask_bridge_align_{args.scope}.csv")
        write_csv(out, rows)
        bad = [r for r in rows if not r["aligned"]]
        print(f"[align] scope={args.scope} rows={len(rows)} aligned={len(rows) - len(bad)} not_aligned={len(bad)} out={out}")
        if bad:
            for r in bad[:5]:
                print("  ", r)
    elif args.cmd == "index":
        print(write_indexes())
        print(CACHE / "index.json")
    elif args.cmd == "readme":
        p = write_cache_readme()
        print(p)


if __name__ == "__main__":
    main()
