"""Masked SVD6 + residual ICA1 background estimation for flame holograms.

Method id: masked_svd6_residual_ica1

The estimator fits, for one target frame, a background

    B(t) = mean + a0 + sum_{k<=6} a_k phi_k + alpha * c(t) * phi_ica

from a continuous reference window of the same recording / optical group /
combustion stage.  Particle- and substrate-protected pixels carry zero weight
and are reconstructed by an iterative low-rank fill; they are never treated as
observations.  The single ICA component is chosen from the protected residual
space by physical criteria (flame-region energy, protection-zone leakage,
spatial broadness, temporal smoothness), never by raw energy or kurtosis.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(2)

WAVELENGTH_NM = 532.0
SENSOR_PITCH_UM = 20.0
METHOD = "masked_svd6_residual_ica1"

# ---------------------------------------------------------------- basic io


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path: Path):
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(columns))
        w.writeheader()
        w.writerows(rows)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def gray(path: Path) -> np.ndarray:
    if not Path(path).exists():
        raise FileNotFoundError(path)
    buf = np.fromfile(str(path), dtype=np.uint8)
    a = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if a is None:
        raise FileNotFoundError(path)
    if a.ndim == 3:
        a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    if a.dtype != np.uint8:
        if a.dtype == np.uint16:
            a = (a / 257.0).round().astype(np.uint8)
        else:
            a = np.clip(a, 0, 255).round().astype(np.uint8)
    return a


# ------------------------------------------------------------ raw index

LAB = Path(r"E:\Lab_data")
FRAME_RE = re.compile(r"(\d+)$")


class RawIndex:
    """Resolve a (case, frame_number) request to one BMP on disk."""

    def __init__(self, roots: dict[str, Path]):
        self.roots = roots
        self.cache: dict[str, dict] = {}

    def _scan(self, case: str):
        if case in self.cache:
            return self.cache[case]
        root = self.roots[case]
        table: dict[int, list[Path]] = {}
        if root.exists():
            for path in root.rglob("*.bmp"):
                m = FRAME_RE.search(path.stem)
                if m:
                    table.setdefault(int(m.group(1)), []).append(path)
        self.cache[case] = table
        return table

    def first(self, case: str) -> int:
        return min(self._scan(case))

    def last(self, case: str) -> int:
        return max(self._scan(case))

    def path(self, case: str, frame: int, prefer_folder: Path | None = None) -> Path:
        cands = self._scan(case).get(frame)
        if not cands:
            raise FileNotFoundError(f"{case} frame {frame}")
        if len(cands) == 1:
            return cands[0]
        if prefer_folder is not None:
            for path in cands:
                if path.parent == prefer_folder:
                    return path
        best, score = None, -1
        for path in cands:
            table = self._scan(case)
            s = sum(1 for d in (-2, -1, 1, 2) if frame + d in table and path in table[frame + d])
            if s > score:
                best, score = path, s
        return best

    def window(self, case: str, frame: int, count: int, prefer_folder: Path | None = None):
        """Nearest `count` existing frames by frame number (consecutive stage)."""
        table = self._scan(case)
        frames = sorted(table)
        pos = min(range(len(frames)), key=lambda i: abs(frames[i] - frame))
        # expand around the requested position, biased to the requested frame
        lo = hi = pos
        out = [frames[pos]]
        while len(out) < count and (lo > 0 or hi < len(frames) - 1):
            left = frames[lo - 1] if lo > 0 else None
            right = frames[hi + 1] if hi < len(frames) - 1 else None
            if right is None or (left is not None and frame - left <= right - frame):
                lo -= 1
                out.append(frames[lo])
            else:
                hi += 1
                out.append(frames[hi])
        return sorted(out)


def build_raw_index(cases, roots):
    return RawIndex({c: Path(roots[c]) for c in cases})


# --------------------------------------------------------------- masking


@dataclass
class MaskConfig:
    protect_dilate_px: int = 12          # 1.0 fringe-support radii
    static_dilate_px: int = 14
    moving_sigma: float = 7.0
    static_sigma: float = 4.5
    static_floor_dn: float = 5.0
    moving_floor_dn: float = 6.0
    border_px: int = 8
    saturation_dn: int = 250
    dark_floor_dn: int = 3
    highfreq_frac: float = 0.35
    min_valid_fraction: float = 0.45


def _disk(radius: int):
    r = int(max(1, radius))
    yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
    return (xx * xx + yy * yy <= r * r).astype(np.uint8)


def robust_sigma(stack: np.ndarray, sample: int = 200_000) -> float:
    """Noise scale from consecutive-frame differences (static structure removed)."""
    t = stack.shape[0]
    if t < 2:
        return 2.0
    flat = stack.reshape(t, -1)
    rng = np.random.default_rng(12345)
    idx = rng.choice(flat.shape[1], size=min(sample, flat.shape[1]), replace=False)
    d = np.abs(np.diff(flat[:, idx], axis=0))
    return float(max(1.0, 1.4826 * np.median(d) / math.sqrt(2.0)))


def build_masks(stack: np.ndarray, substrate: np.ndarray, cfg: MaskConfig, frame_protect=None):
    """Per-frame protection masks plus the window-level static particle core."""
    t, h, w = stack.shape
    sigma = robust_sigma(stack)
    flat = stack.reshape(t, -1)
    # common median over the window, substrate excluded
    work = flat.astype(np.float32).copy()
    work[:, substrate.reshape(-1)] = np.nan
    with np.errstate(all="ignore"):
        common = np.nanmedian(work, axis=0).reshape(h, w)
    finite = common[np.isfinite(common)]
    fill = float(np.median(finite)) if len(finite) else 128.0
    bad = ~np.isfinite(common)
    if bad.any():
        # nearest valid value fill keeps the substrate boundary from creating
        # artificial "dark cores" in the blur difference
        idx = np.array(np.nonzero(~bad)).T
        if len(idx):
            from scipy.ndimage import distance_transform_edt

            _, (iy, ix) = distance_transform_edt(bad, return_indices=True)
            common = common[iy, ix]
        common = np.where(np.isfinite(common), common, fill).astype(np.float32)

    blur = cv2.GaussianBlur(common, (0, 0), 12.0)
    static_core = ((blur - common) > max(cfg.static_floor_dn, cfg.static_sigma * sigma)) & ~substrate
    static_core = cv2.dilate(static_core.astype(np.uint8), _disk(cfg.static_dilate_px)) > 0

    protect = np.zeros((t, h, w), dtype=bool)
    moving_frac = []
    for i in range(t):
        if frame_protect is not None:
            base_cand = frame_protect[i]
        else:
            d = stack[i].astype(np.float32) - common
            ad = np.abs(d)
            hp = ad - cv2.GaussianBlur(ad, (0, 0), 6.0)
            thr = max(cfg.moving_floor_dn, cfg.moving_sigma * sigma)
            base_cand = (ad > thr) & (hp > cfg.highfreq_frac * thr)
        protect[i] = cv2.dilate(base_cand.astype(np.uint8), _disk(cfg.protect_dilate_px)) > 0
        moving_frac.append(float(protect[i].mean()))
    if frame_protect is None:
        protect |= static_core[None]

    yy, xx = np.mgrid[0:h, 0:w]
    border = (yy < cfg.border_px) | (yy >= h - cfg.border_px) | (xx < cfg.border_px) | (xx >= w - cfg.border_px)
    base = substrate | border
    valid = ~(protect | base[None])
    valid &= stack > cfg.dark_floor_dn
    valid &= stack < cfg.saturation_dn
    return dict(valid=valid, protect=protect, base=base, sigma=sigma, common=common,
                static_core=static_core, moving_fraction=moving_frac,
                valid_fraction=valid.mean(axis=(1, 2)).tolist())


# --------------------------------------------------------- background fit


@dataclass
class FitConfig:
    rank: int = 6
    residual_rank: int = 3
    iterations: int = 3
    ica_seed: int = 0
    alpha: float = 1.0
    robust_rounds: int = 4
    residual_clip: float = 6.0
    min_flame_fraction: float = 0.45
    min_enrichment: float = 1.12
    max_protect_fraction: float = 0.35
    min_broadness: float = 0.22
    min_score: float = 0.02
    use_teacher: bool = True
    ic_threshold: float = 0.0
    windows: int = 40
    guard: int = 2
    mask: MaskConfig = field(default_factory=MaskConfig)


def _torch():
    import torch

    return torch


def _gram_svd(x, rank: int):
    """Leading temporal modes of a (T,N) matrix through its T x T Gram matrix."""
    import torch

    g = x @ x.T
    vals, vecs = torch.linalg.eigh(g)
    order = torch.argsort(vals, descending=True)
    vals = vals[order].clamp_min(0)
    vecs = vecs[:, order]
    k = int(min(rank, x.shape[0]))
    modes = (vecs[:, :k].T @ x)
    modes = modes / modes.norm(dim=1, keepdim=True).clamp_min(1e-12)
    # deterministic sign: largest-magnitude pixel positive
    idx = modes.abs().argmax(dim=1, keepdim=True)
    sign = torch.sign(modes.gather(1, idx))
    sign[sign == 0] = 1
    modes = modes * sign
    coeff = x @ modes.T
    return modes, coeff, dict(values=vals, vectors=vecs)


def _fastica(x: np.ndarray, seed: int):
    from sklearn.decomposition import FastICA

    ica = FastICA(n_components=x.shape[1], whiten="unit-variance", random_state=seed,
                  max_iter=800, tol=1e-4, algorithm="parallel")
    sources = ica.fit_transform(x)
    return sources, ica


