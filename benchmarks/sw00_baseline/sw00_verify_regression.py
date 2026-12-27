"""Phase 0 (SW-00) reusable numerical parity verification gate for Phase 1-4 modules.

Usage:
    python sw00_verify_regression.py --mode gate2 --candidate-npz <path>
    python sw00_verify_regression.py --mode csv --suite mgcf4_12f_learned --candidate-csv <path>
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np


REF_DIR = Path(__file__).resolve().parent / "frozen_reference"


def verify_gate2(candidate_npz: Path, tol: float = 1e-4) -> int:
    ref_npz = REF_DIR / "gate2_full200_reference.npz"
    if not ref_npz.is_file():
        print(f"FAIL: Missing reference file {ref_npz}")
        return 2
    ref = np.load(ref_npz)
    cand = np.load(candidate_npz)

    failed = False
    for group in ("CF2", "CF3", "CF4", "M8X"):
        k_c = f"{group}_candidates"
        k_a = f"{group}_focus_attn_map"
        if k_c not in cand:
            print(f"FAIL [{group}]: missing key {k_c}")
            failed = True
            continue
        rc, cc = ref[k_c], cand[k_c]
        if rc.shape != cc.shape:
            print(f"FAIL [{group}]: candidates shape mismatch ref={rc.shape} vs cand={cc.shape}")
            failed = True
            continue
        diff_c = float(np.max(np.abs(rc.astype(np.float64) - cc.astype(np.float64))))
        status_c = "PASS" if diff_c <= tol else "FAIL"
        if status_c == "FAIL":
            failed = True

        msg = f"{status_c} [{group}] candidates max_abs_diff={diff_c:.3e} (tol={tol:.1e})"
        if k_a in cand and k_a in ref:
            diff_a = float(np.max(np.abs(ref[k_a].astype(np.float64) - cand[k_a].astype(np.float64))))
            status_a = "PASS" if diff_a <= tol else "FAIL"
            if status_a == "FAIL":
                failed = True
            msg += f" | focus_attn max_abs_diff={diff_a:.3e} [{status_a}]"
        print(msg)
    return 1 if failed else 0


def _load_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def verify_csv(suite: str, candidate_csv: Path, z_tol_mm: float = 1e-4, d_tol_um: float = 1e-3) -> int:
    ref_csv = REF_DIR / f"{suite}_particles_ref.csv"
    if not ref_csv.is_file():
        print(f"FAIL: Missing reference CSV {ref_csv}")
        return 2

    ref_rows = _load_csv(ref_csv)
    cand_rows = _load_csv(candidate_csv)
    print(f"Rows: ref={len(ref_rows)}, cand={len(cand_rows)}")
    if len(ref_rows) != len(cand_rows):
        print("FAIL: Row count mismatch")
        return 1

    max_z = 0.0
    max_d = 0.0
    valid_mismatch = 0
    for r, c in zip(ref_rows, cand_rows):
        rv = r.get("measurement_valid", "")
        cv = c.get("measurement_valid", "")
        if rv != cv:
            valid_mismatch += 1
        rz, cz = r.get("reconstruction_z_mm", ""), c.get("reconstruction_z_mm", "")
        if rz != "" and cz != "":
            max_z = max(max_z, abs(float(rz) - float(cz)))
        rd, cd = r.get("apparent_equivalent_diameter_um", ""), c.get("apparent_equivalent_diameter_um", "")
        if rd != "" and cd != "":
            max_d = max(max_d, abs(float(rd) - float(cd)))

    ok = (valid_mismatch == 0) and (max_z <= z_tol_mm) and (max_d <= d_tol_um)
    print(
        f"{'PASS' if ok else 'FAIL'} [{suite}] valid_mismatch={valid_mismatch}, "
        f"max_z_diff_mm={max_z:.3e} (tol={z_tol_mm:.1e}), "
        f"max_diam_diff_um={max_d:.3e} (tol={d_tol_um:.1e})"
    )
    return 0 if ok else 1


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("gate2", "csv"), required=True)
    p.add_argument("--suite", default="mgcf4_12f_learned")
    p.add_argument("--candidate-npz", type=Path)
    p.add_argument("--candidate-csv", type=Path)
    p.add_argument("--tol", type=float, default=1e-4)
    args = p.parse_args()

    if args.mode == "gate2":
        if not args.candidate_npz:
            p.error("--candidate-npz required for gate2")
        return verify_gate2(args.candidate_npz, tol=args.tol)
    if not args.candidate_csv:
        p.error("--candidate-csv required for csv")
    return verify_csv(args.suite, args.candidate_csv, z_tol_mm=args.tol)


if __name__ == "__main__":
    raise SystemExit(main())
