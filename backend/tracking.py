"""3D temporal particle association & trajectory kinematics engine (Hungarian matching)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from backend.batch_suite import parse_frame_number


def source_frame_ticks(images: list[str]) -> dict[int, int]:
    """Use camera frame numbers for a single, ordered recording when its naming supports them."""
    ticks: dict[int, int] = {}
    identity = None
    previous = None
    for index, image in enumerate(images, 1):
        path = Path(image)
        series, tick = parse_frame_number(path)
        current = (path.parent, series)
        if tick is None or (identity is not None and current != identity) or (previous is not None and tick <= previous):
            return {}
        ticks[index] = tick
        previous, identity = tick, current
    return ticks


def compute_3d_tracks(
    particles: list[dict[str, Any]],
    *,
    fps_hz: float = 2000.0,
    max_disp_xy_um: float = 450.0,
    max_disp_z_mm: float = 4.5,
    max_diam_ratio: float = 2.4,
    max_frame_gap: int = 1,
    min_track_len: int = 2,
    frame_ticks: dict[int, int] | None = None,
) -> tuple[list[dict[str, Any]], dict[tuple[int, int], int]]:
    """Associate 3D particles across consecutive frames and compute velocity & diameter evolution.

    Returns:
        tracks: list of track summary dicts (including per-frame trajectory points)
        assignment: mapping `(frame_index, particle_id) -> track_id`
    """
    by_frame: dict[int, list[dict[str, Any]]] = {}
    for p in particles:
        if p.get("reconstruction_z_mm") is None:
            continue
        fidx = int(p["frame_index"])
        by_frame.setdefault(fidx, []).append(p)

    frame_indices = sorted(by_frame.keys())
    if len(frame_indices) < 2:
        return [], {}

    dt_s = 1.0 / max(1e-3, float(fps_hz))
    dt_ms = dt_s * 1000.0
    ticks = frame_ticks or {idx: idx for idx in frame_indices}
    if not all(idx in ticks for idx in frame_indices):
        raise ValueError("追踪帧缺少时间索引")

    # Active tracks: dict[track_id, list[point_dict]]
    next_tid = 1
    active: dict[int, list[dict[str, Any]]] = {}
    finished: dict[int, list[dict[str, Any]]] = {}

    def _to_pt(p: dict[str, Any]) -> dict[str, Any]:
        x_um = p.get("centroid_x_um")
        if x_um is None:
            x_um = float(p.get("detection_x_px", 0.0)) * 5.0
        y_um = p.get("centroid_y_um")
        if y_um is None:
            y_um = float(p.get("detection_row_px_from_top", 0.0)) * 5.0
        d_um = p.get("apparent_equivalent_diameter_um")
        return {
            "frame_index": int(p["frame_index"]),
            "particle_id": int(p["particle_id"]),
            "x_um": float(x_um),
            "y_um": float(y_um),
            "z_mm": float(p["reconstruction_z_mm"]),
            "diameter_um": float(d_um) if (d_um is not None and math.isfinite(float(d_um))) else None,
            "confidence": float(p.get("confidence", 0.0)),
        }

    # Initialize active tracks with first frame
    for p in by_frame[frame_indices[0]]:
        active[next_tid] = [_to_pt(p)]
        next_tid += 1

    # Frame-by-frame Hungarian matching with constant-velocity 1st-order prediction
    for fidx in frame_indices[1:]:
        # Retire tracks that exceeded max_frame_gap
        stale_ids = [tid for tid, pts in active.items() if (fidx - pts[-1]["frame_index"]) > (max_frame_gap + 1)]
        for tid in stale_ids:
            finished[tid] = active.pop(tid)

        dets = [_to_pt(p) for p in by_frame[fidx]]
        if not dets:
            continue
        if not active:
            for d in dets:
                active[next_tid] = [d]
                next_tid += 1
            continue

        act_ids = list(active.keys())
        n_tr = len(act_ids)
        n_det = len(dets)
        BIG = 1e6
        cost = np.full((n_tr, n_det), BIG, dtype=np.float64)

        for i, tid in enumerate(act_ids):
            pts = active[tid]
            last = pts[-1]
            df = ticks[fidx] - ticks[last["frame_index"]]
            if df <= 0:
                continue

            # Linear velocity prediction if >= 2 points exist
            pred_x = last["x_um"]
            pred_y = last["y_um"]
            pred_z = last["z_mm"]
            if len(pts) >= 2:
                prev = pts[-2]
                prev_df = ticks[last["frame_index"]] - ticks[prev["frame_index"]]
                pred_x += (last["x_um"] - prev["x_um"]) / prev_df * df
                pred_y += (last["y_um"] - prev["y_um"]) / prev_df * df
                pred_z += (last["z_mm"] - prev["z_mm"]) / prev_df * df

            gate_xy = max_disp_xy_um * df
            gate_z = max_disp_z_mm * df
            d_last = last["diameter_um"]

            for j, det in enumerate(dets):
                dx = det["x_um"] - pred_x
                dy = det["y_um"] - pred_y
                dxy = math.hypot(dx, dy)
                dz = abs(det["z_mm"] - pred_z)
                if dxy > gate_xy or dz > gate_z:
                    continue

                diam_pen = 0.0
                d_cur = det["diameter_um"]
                if d_last is not None and d_cur is not None and d_last > 0 and d_cur > 0:
                    ratio = max(d_last, d_cur) / max(1e-6, min(d_last, d_cur))
                    if ratio > max_diam_ratio:
                        continue
                    diam_pen = 0.35 * abs(math.log(ratio))

                # Normalized combined metric (spatial + axial + size continuity)
                cost[i, j] = (dxy / max(1.0, gate_xy)) + 1.15 * (dz / max(0.1, gate_z)) + diam_pen

        row_ind, col_ind = linear_sum_assignment(cost)
        matched_dets: set[int] = set()
        for r, c in zip(row_ind, col_ind):
            if cost[r, c] < BIG * 0.5:
                active[act_ids[r]].append(dets[c])
                matched_dets.add(int(c))

        for j, det in enumerate(dets):
            if j not in matched_dets:
                active[next_tid] = [det]
                next_tid += 1

    # Flush remaining active tracks
    finished.update(active)

    # Filter by min_track_len, re-index cleanly 1..K sorted by length & start frame, compute kinematics
    kept_raw = [pts for pts in finished.values() if len(pts) >= int(min_track_len)]
    kept_raw.sort(key=lambda pts: (-len(pts), pts[0]["frame_index"], pts[0]["particle_id"]))

    tracks: list[dict[str, Any]] = []
    assignment: dict[tuple[int, int], int] = {}

    for new_tid, pts in enumerate(kept_raw, 1):
        speeds: list[float] = []
        vxs: list[float] = []
        vys: list[float] = []
        vzs: list[float] = []
        total_disp_mm = 0.0

        enriched_pts: list[dict[str, Any]] = []
        valid_diams = []
        for k, pt in enumerate(pts):
            assignment[(pt["frame_index"], pt["particle_id"])] = new_tid
            vx = vy = vz = spd = None
            if k > 0:
                prev = pts[k - 1]
                df = ticks[pt["frame_index"]] - ticks[prev["frame_index"]]
                dt = df * dt_s
                dx_mm = (pt["x_um"] - prev["x_um"]) / 1000.0
                dy_mm = (pt["y_um"] - prev["y_um"]) / 1000.0
                dz_mm = pt["z_mm"] - prev["z_mm"]
                step_mm = math.sqrt(dx_mm * dx_mm + dy_mm * dy_mm + dz_mm * dz_mm)
                total_disp_mm += step_mm
                vx = dx_mm / dt
                vy = dy_mm / dt
                vz = dz_mm / dt
                spd = step_mm / dt
                vxs.append(vx)
                vys.append(vy)
                vzs.append(vz)
                speeds.append(spd)

            t_ms = (ticks[pt["frame_index"]] - ticks[pts[0]["frame_index"]]) * dt_ms
            if pt["diameter_um"] is not None:
                valid_diams.append((t_ms, pt["diameter_um"]))
            enriched_pts.append(
                {
                    **pt,
                    "t_ms": round(t_ms, 6),
                    "vx_mm_s": round(vx, 3) if vx is not None else None,
                    "vy_mm_s": round(vy, 3) if vy is not None else None,
                    "vz_mm_s": round(vz, 3) if vz is not None else None,
                    "speed_mm_s": round(spd, 3) if spd is not None else None,
                }
            )

        start_d = valid_diams[0][1] if valid_diams else None
        end_d = valid_diams[-1][1] if valid_diams else None
        mean_d = float(np.mean([v[1] for v in valid_diams])) if valid_diams else None
        delta_d = (end_d - start_d) if (start_d is not None and end_d is not None) else None
        diam_rate = None
        if len(valid_diams) >= 2:
            span_ms = valid_diams[-1][0] - valid_diams[0][0]
            if span_ms > 1e-6 and delta_d is not None:
                diam_rate = delta_d / span_ms

        tracks.append(
            {
                "track_id": new_tid,
                "frame_start": pts[0]["frame_index"],
                "frame_end": pts[-1]["frame_index"],
                "frame_count": len(pts),
                "mean_speed_mm_s": round(float(np.mean(speeds)), 3) if speeds else 0.0,
                "max_speed_mm_s": round(float(np.max(speeds)), 3) if speeds else 0.0,
                "mean_vx_mm_s": round(float(np.mean(vxs)), 3) if vxs else 0.0,
                "mean_vy_mm_s": round(float(np.mean(vys)), 3) if vys else 0.0,
                "mean_vz_mm_s": round(float(np.mean(vzs)), 3) if vzs else 0.0,
                "start_diam_um": round(start_d, 2) if start_d is not None else None,
                "end_diam_um": round(end_d, 2) if end_d is not None else None,
                "mean_diam_um": round(mean_d, 2) if mean_d is not None else None,
                "delta_diam_um": round(delta_d, 2) if delta_d is not None else None,
                "diam_rate_um_per_ms": round(diam_rate, 4) if diam_rate is not None else None,
                "total_disp_mm": round(total_disp_mm, 4),
                "points": enriched_pts,
            }
        )

    return tracks, assignment
