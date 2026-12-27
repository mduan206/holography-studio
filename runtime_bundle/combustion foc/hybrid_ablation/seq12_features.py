"""Seq12 four-arm feature builder and cache (static/POD residual evidence, 2026-12-15).

For one target anchor of a twelve-frame clip this module builds exactly the inputs used by the
four-arm old-head comparison:

* ``raw_base`` (5,H,W) and ``raw_vol_s2`` (2,20,H/2,W/2) from the frozen
  ``spatial_features_v2_gpu`` (original-image branch);
* for each of the two residual input slots (``static`` and ``pod``):
  ``res4`` (4,H,W), ``prop_vol_s2`` (3,20,H/2,W/2) and ``prop_2d_s2`` (5,H/2,W/2), built from the
  seq12 observed-only background (``seq12_background.py``) and the frozen
  ``propagation_residual_20slab_s2_v2`` (80 planes / 20 slabs / CLEAN / half aperture).

Labels, injection-free base images and historical 24-frame references are never passed to the
feature builder; labels are loaded separately for supervision, and historical v3.1 negative
weights are a training-loss-only variable (see ``v31_neg_weight``).
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
DEPTH = ROOT / "depth reconstruction"
for _p in (str(DEPTH), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import seq12_background as BG  # noqa: E402
from overlap3d_v2.features import (  # noqa: E402
    propagation_residual_20slab_s2_v2,
    spatial_features_v2_gpu,
)

FEATURE_VERSION = "seq12_feat_v1_20261215"


@dataclass(frozen=True)
class FeatureConfig:
    bg: BG.BGConfig = field(default_factory=BG.BGConfig)
    version: str = FEATURE_VERSION

    def as_dict(self):
        return dict(version=self.version, bg=self.bg.as_dict())

    def sha(self) -> str:
        return hashlib.sha256(json.dumps(self.as_dict(), sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def feature_key(clip_rows: list[dict], target_offset: int, cfg: FeatureConfig | None = None) -> str:
    cfg = cfg or FeatureConfig()
    payload = dict(
        feature_version=cfg.version,
        observed=[r["observed_sha256"] for r in clip_rows],
        target_offset=int(target_offset),
        pitch=round(float(clip_rows[0]["pitch"]), 6),
        group=clip_rows[0]["optical_group"],
        magnification=round(float(clip_rows[0]["magnification"]), 4),
        wavelength=float(clip_rows[0]["wavelength_nm"]),
        bg_sha=cfg.bg.sha(),
        bg_version=cfg.bg.version,
        protect_version=BG.PROTECT_VERSION,
        propagate="propagation_residual_20slab_s2_v2+spatial_features_v2_gpu",
    )
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:24]


def feature_path(cache_dir: Path, key: str) -> Path:
    return Path(cache_dir) / f"feat_{key}.pt"


@torch.no_grad()
def build_features(
    clip_rows: list[dict],
    target_offset: int,
    *,
    cfg: FeatureConfig | None = None,
    device: torch.device | str = "cuda:0",
    protection_cache: dict | None = None,
) -> dict:
    """Build raw + two-arm residual evidence for one target anchor.  Returns CPU tensors."""
    cfg = cfg or FeatureConfig()
    device = torch.device(device)
    rows = sorted(clip_rows, key=lambda r: int(r["offset"]))
    by_off = {int(r["offset"]): r for r in rows}
    if target_offset not in by_off:
        raise KeyError(target_offset)
    trow = by_off[target_offset]
    pitch = float(trow["pitch"])
    group = trow["optical_group"]
    target_img = BG._read_gray(trow["observed_path"])

    t0 = time.perf_counter()
    bg = BG.background_for_clip_rows(rows, target_offset, cfg=cfg.bg, device=device, protection_cache=protection_cache)
    t_bg = time.perf_counter() - t0

    raw_base, raw_vol_s2 = spatial_features_v2_gpu(target_img, group, pitch, device)
    arms = {}
    t_arms = {}
    for arm in ("static", "pod"):
        ta = time.perf_counter()
        bg_t = torch.as_tensor(bg[arm]["bg"], dtype=torch.float32, device=device)
        rel_t = torch.as_tensor(bg[arm]["reliability"], dtype=torch.float32, device=device)
        pv, p2d = propagation_residual_20slab_s2_v2(target_img, bg_t, rel_t, group, pitch, device)
        arms[arm] = dict(
            res4=bg[arm]["res4"].to(torch.float16).contiguous(),
            prop_vol_s2=pv.to(torch.float16).cpu().contiguous(),
            prop_2d_s2=p2d.to(torch.float16).cpu().contiguous(),
            reliability_fp16=torch.as_tensor(bg[arm]["reliability"], dtype=torch.float16).contiguous(),
            status=bg[arm]["status"],
            bg_diag=bg["diagnostics"][f"{arm}_status"],
        )
        t_arms[arm] = time.perf_counter() - ta
    diag = dict(bg["diagnostics"])
    diag.update(dict(t_bg_s=round(t_bg, 4), t_arm_s={k: round(v, 4) for k, v in t_arms.items()},
                     t_total_s=round(time.perf_counter() - t0, 4)))
    return dict(
        version=FEATURE_VERSION,
        feature_sha=cfg.sha(),
        key=feature_key(rows, target_offset, cfg),
        clip_id=trow["clip_id"], split=trow["split"], target_offset=int(target_offset),
        pitch=pitch, group=group, magnification=float(trow["magnification"]),
        wavelength_nm=float(trow["wavelength_nm"]),
        raw_base=raw_base.to(torch.float16).cpu().contiguous(),
        raw_vol_s2=raw_vol_s2.to(torch.float16).cpu().contiguous(),
        static=arms["static"],
        pod=arms["pod"],
        diagnostics=diag,
    )


def build_or_load(
    clip_rows: list[dict],
    target_offset: int,
    *,
    cfg: FeatureConfig | None = None,
    device: torch.device | str = "cuda:0",
    cache_dir: Path | None = None,
    protection_cache: dict | None = None,
    rebuild: bool = False,
) -> dict:
    """Return cached feature payload (rebuilding if missing/stale)."""
    cfg = cfg or FeatureConfig()
    rows = sorted(clip_rows, key=lambda r: int(r["offset"]))
    key = feature_key(rows, target_offset, cfg)
    if cache_dir is not None and not rebuild:
        path = feature_path(cache_dir, key)
        if path.is_file():
            payload = torch.load(path, map_location="cpu", weights_only=False)
            if payload.get("key") == key and payload.get("version") == cfg.version:
                return payload
    payload = build_features(rows, target_offset, cfg=cfg, device=device, protection_cache=protection_cache)
    if cache_dir is not None:
        path = feature_path(cache_dir, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.pt")
        torch.save(payload, tmp)
        tmp.replace(path)
    return payload


# ----------------------------------------------------------------------------- label / main index
def label_points(row: dict, pitch_um: float | None = None):
    """Six-column particle array `[x_px, y_px, abs_z_mm, d_um, d_px, nn_xy_px]` from the label JSON."""
    from scipy.spatial import cKDTree

    pitch = float(pitch_um if pitch_um is not None else row["pitch"])
    label = json.loads(Path(row["label_path"]).read_text(encoding="utf-8-sig"))
    pts = np.array([[p["x_px"], p["y_px"], abs(p["z_mm"]), p["diameter_um"], p["diameter_um"] / pitch]
                    for p in label["particles"]], dtype=np.float32).reshape(-1, 5)
    if len(pts) > 1:
        nn = cKDTree(pts[:, :2]).query(pts[:, :2], k=2)[0][:, 1].astype(np.float32)
    elif len(pts) == 1:
        nn = np.array([999.0], dtype=np.float32)
    else:
        nn = np.zeros((0,), np.float32)
    return np.column_stack((pts, nn)).astype(np.float32) if len(pts) else np.zeros((0, 6), np.float32)


def main_index(frames12_csv: Path) -> dict[tuple[str, int], dict]:
    """Map (clip_id, anchor offset) -> frozen main-library row (raw source, 24 refs, frame_id)."""
    data = Path("E:/Proc_data/合成全息图/unified_cf23_residual_training_20261209")
    rows = [r for r in csv.DictReader(open(data / "frames.csv", encoding="utf-8-sig")) if r["variant"] == "main"]
    index = {}
    for r in rows:
        clip, _, frame = r["frame_id"].rsplit("/", 2)
        index[(clip, int(frame))] = r
    return index


# ----------------------------------------------------------------------------- historical v3.1 negative weights
def v31_neg_weight(
    row: dict,
    *,
    cache_dir: Path | None = None,
    compute: bool = True,
    device: torch.device | str = "cuda:0",
    main: dict | None = None,
) -> np.ndarray | None:
    """Historical v3.1 negative-supervision weights (uint8 {0,51,255}) for one target anchor.

    Training-loss-only variable: it is never used by the forward feature builder or by
    validation/test inference.  Uses the cache/recipe of ``seq12_masks`` (frozen
    ``fit_clean_residual_gpu`` + ``physics_v3_native_mask`` on the injection-free base image
    and the 24 historical references).
    """
    import seq12_masks as SM

    main = main if main is not None else main_index(Path(row.get("frames12_csv", "")) if row.get("frames12_csv") else Path("."))
    key_pair = (row["clip_id"], int(row["offset"]))
    mr = main.get(key_pair)
    if mr is None:
        raise KeyError(f"main row missing for {key_pair}")
    refs = list(json.loads(mr["reference_frames"] or "[]"))
    raw_source = mr["raw_source"]
    raw = BG._read_gray(raw_source)
    shape = (int(raw.shape[0]), int(raw.shape[1]))
    refs_sha = SM.refs_content_sha(refs)
    fp = SM.frozen_code_fingerprint()
    key = SM.v31_key(mr["raw_sha256"], refs_sha, row["optical_group"], float(row["pitch"]), shape, fp["combined_sha256"])
    cached = SM._v31_read_cached(key, shape)
    if cached is not None:
        return np.asarray(cached)
    if not compute:
        return None
    spec = dict(frame_id=mr["frame_id"], clip_id=row["clip_id"], split=row["split"], group=row["optical_group"],
                pitch=float(row["pitch"]), raw_source=raw_source, raw_sha256=mr["raw_sha256"], refs=refs)
    arr, _ = SM._v31_compute(spec, torch.device(device))
    return np.asarray(arr)


# ----------------------------------------------------------------------------- clip iteration
def anchor_rows(frames12_csv: Path, split: str | None = None, clip_id: str | None = None) -> list[dict]:
    """All target-anchor rows (old six frames) from a frames12 table."""
    rows = list(csv.DictReader(open(frames12_csv, encoding="utf-8-sig")))
    out = [r for r in rows if r["role"] == "target_anchor"]
    if split is not None:
        out = [r for r in out if r["split"] == split]
    if clip_id is not None:
        out = [r for r in out if r["clip_id"] == clip_id]
    out.sort(key=lambda r: (r["clip_id"], int(r["offset"])))
    return out


def clips_for_split(frames12_csv: Path, split: str) -> list[str]:
    rows = list(csv.DictReader(open(frames12_csv, encoding="utf-8-sig")))
    return sorted({r["clip_id"] for r in rows if r["split"] == split})


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Build seq12 four-arm feature cache")
    ap.add_argument("--frames12", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--clips", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    rows = anchor_rows(a.frames12, a.split)
    clips = sorted({r["clip_id"] for r in rows})
    if a.clips:
        clips = [c for c in clips if c in set(a.clips)]
    targets = [r for r in rows if r["clip_id"] in set(clips)]
    if a.limit:
        targets = targets[: a.limit]
    by_clip = BG.load_clip_rows(a.frames12)
    cfg = FeatureConfig()
    pc: dict = {}
    t0 = time.perf_counter()
    for i, r in enumerate(targets, 1):
        p = build_or_load(by_clip[r["clip_id"]], int(r["offset"]), cfg=cfg, device=a.device, cache_dir=a.cache_dir,
                          protection_cache=pc)
        d = p["diagnostics"]
        print(f"{i}/{len(targets)} {r['clip_id']} off {r['offset']} {d['t_total_s']:.2f}s "
              f"sup4={d['support_ge4_frac']:.2f} probes={d['probes']} {d['static_status']}/{d['pod_status']} "
              f"key={p['key']}", flush=True)
    print(f"done {len(targets)} anchors in {time.perf_counter()-t0:.1f}s -> {a.cache_dir}")
