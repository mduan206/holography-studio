"""Hybrid focus search in the actual object-plane propagation grid."""

from collections import defaultdict
from dataclasses import dataclass
from math import ceil, isfinite

import numpy as np

from holography_core import AngularSpectrumReconstructor, ReconstructionConfig, load_grayscale
from holography_core.images import correct_background


FOCUS_MODES = {"颗粒物理扫焦": "particles", "标定板统一焦面": "board", "旧版模型选峰": "learned"}
DEFAULT_SCAN = dict(mode="particles", start_mm=0., stop_mm=80., coarse_step_mm=1., fine_step_mm=.1,
                    detector_confidence=.05)
FOCUS_FIELDS = ("focus_status", "focus_score", "focus_prominence", "focus_alternative_z_mm")
POINT_SPANS_UM = (24., 46., 82., 145.)
POINT_SPANS_PX = (4.5, 8., 14., 24., 42., 72., 120., 185.)
POINT_PRIOR_RADIUS_MM = 12.
POINT_OVERLAP_PX = 2.8
POINT_AXIAL_SPLIT_MM = 7.5


def focus_options(options=None):
    values = dict(DEFAULT_SCAN, **(options or {}))
    mode = values["mode"]
    if mode not in FOCUS_MODES.values():
        raise ValueError("请选择有效的物理扫焦模式。")
    start, stop, coarse, fine, confidence = (float(values[key]) for key in tuple(DEFAULT_SCAN)[1:])
    if (not all(map(isfinite, (start, stop, coarse, fine, confidence)))
            or not 0 <= start < stop or not 0 < fine <= coarse <= (stop - start) / 2
            or not 0 < confidence <= 1):
        raise ValueError("扫焦须满足 0 ≤ 起点 < 终点，且 0 < 细扫步长 ≤ 粗扫步长 ≤ 深度跨度的一半。检测置信度须在 (0, 1]。")
    if (stop - start) / coarse > 1000 or coarse / fine > 50:
        raise ValueError("粗扫最多 1001 层，局部精扫最多约 101 层。请检查深度范围与步长。")
    return dict(zip(DEFAULT_SCAN, (mode, start, stop, coarse, fine, confidence), strict=True))


def make_reconstructor(source, magnification, gpu):
    config = ReconstructionConfig(camera_pixel_size_um=20., wavelength_nm=532., optical_magnification=magnification,
                                  correction_mode="none", background_strength=0, compute_backend="auto",
                                  gpu_device=gpu, fft_workers=4, padding_factor=2, output_quantity="intensity",
                                  png_fixed_max=2., scale_bar_enabled=False)
    raw = load_grayscale(source)
    reconstructor = AngularSpectrumReconstructor(raw.shape, config)
    reconstructor.prepare(correct_background(raw, None, mode="none", strength=0))
    return reconstructor


@dataclass(frozen=True)
class FocusResult:
    coarse: float | None
    depth: float | None
    status: str
    score: float | None = None
    prominence: float | None = None
    alternative: float | None = None


class FocusScorer:
    """Sample candidate ROIs on shared propagated planes and return compact scores."""

    def __init__(self, reconstructor, boxes, board, *, attention_map=None, attn_threshold=0.20):
        if reconstructor.use_gpu:
            import cupy as xp
            from cupyx.scipy.ndimage import map_coordinates
        else:
            import numpy as xp
            from scipy.ndimage import map_coordinates
        self.xp, self.sample, self.board = xp, map_coordinates, board
        self.w_core = None
        self.w_edge = None
        center = (boxes[:, :2] + boxes[:, 2:]) / 2
        width, height = ((boxes[:, 2:] - boxes[:, :2]) / 2).T
        if board:
            angle = np.linspace(0, 2*np.pi, 72, endpoint=False)
            radius = np.minimum(width, height)[:, None, None] * np.linspace(.60, 1.35, 31)[None, :, None]
            col = center[:, 0, None, None] + radius * np.cos(angle)
            row = center[:, 1, None, None] + radius * np.sin(angle)
        else:
            grid = np.linspace(-1.5, 1.5, 25)
            xx, yy = np.meshgrid(grid, grid)
            radius = np.hypot(xx, yy)
            self.core = xp.asarray(radius <= .85)
            self.background = xp.asarray(radius >= 1.1)
            self.inside_edge = xp.asarray((radius >= .60) & (radius <= .94))
            self.outside_edge = xp.asarray((radius > 1.03) & (radius <= 1.30))
            edge_radius = np.hypot(xx[:-1, :-1] + .0625, yy[:-1, :-1] + .0625)
            self.edge_band = xp.asarray((edge_radius >= .72) & (edge_radius <= 1.18))
            self.outer_edge = xp.asarray(edge_radius > 1.23)
            col = center[:, 0, None, None] + width[:, None, None] * xx
            row = center[:, 1, None, None] + height[:, None, None] * yy
        self.coords = xp.asarray(np.stack((row, col)).astype(np.float32))
        if attention_map is not None and not board:
            attn_xp = xp.asarray(np.asarray(attention_map, dtype=np.float32))
            raw_w = xp.maximum(0., self.sample(attn_xp, self.coords, order=1, mode="nearest"))
            focus_zone = xp.asarray(radius <= 1.18)
            z_max = xp.maximum(raw_w[:, focus_zone].max(axis=1), 1e-6)
            norm_w = raw_w / z_max[:, None, None]
            pruned_w = xp.where(norm_w >= float(attn_threshold), norm_w, 0.).astype(xp.float32)

            core_w = pruned_w[:, self.core]
            core_cnt = (core_w > 0).sum(axis=1)
            core_sum = core_w.sum(axis=1)
            n_core = core_w.shape[1]
            core_ok = (core_cnt >= 4) & (core_sum >= 1e-6)
            self.w_core = xp.where(
                core_ok[:, None],
                core_w / xp.maximum(core_sum, 1e-6)[:, None],
                xp.full_like(core_w, 1.0 / max(n_core, 1)),
            ).astype(xp.float32)

            stagger = 0.25 * (pruned_w[:, :-1, :-1] + pruned_w[:, 1:, :-1] +
                              pruned_w[:, :-1, 1:] + pruned_w[:, 1:, 1:])
            edge_w = stagger[:, self.edge_band]
            edge_cnt = (edge_w > 0).sum(axis=1)
            edge_sum = edge_w.sum(axis=1)
            n_edge = edge_w.shape[1]
            edge_ok = (edge_cnt >= 4) & (edge_sum >= 1e-6)
            self.w_edge = xp.where(
                edge_ok[:, None],
                edge_w / xp.maximum(edge_sum, 1e-6)[:, None],
                xp.full_like(edge_w, 1.0 / max(n_edge, 1)),
            ).astype(xp.float32)

    def score(self, plane, members):
        xp = self.xp
        pixels = self.sample(plane, self.coords[:, members], order=1, mode="nearest")
        if self.board:
            radial = xp.median(pixels, axis=2)
            return xp.maximum(0., (radial[:, 3:] - radial[:, :-3]).max(axis=1))
        edge = xp.hypot(pixels[:, 1:, :-1] - pixels[:, :-1, :-1],
                        pixels[:, :-1, 1:] - pixels[:, :-1, :-1])
        background = xp.median(pixels[:, self.background], axis=1)
        if self.w_core is None:
            core_mean = pixels[:, self.core].mean(axis=1)
            edge_in = edge[:, self.edge_band].mean(axis=1)
        else:
            core_mean = (pixels[:, self.core] * self.w_core[members]).sum(axis=1)
            edge_in = (edge[:, self.edge_band] * self.w_edge[members]).sum(axis=1)
        contrast = xp.maximum(0., background - core_mean)
        signed_edge = xp.maximum(0., pixels[:, self.outside_edge].mean(axis=1) -
                                pixels[:, self.inside_edge].mean(axis=1))
        structure = xp.maximum(0., edge_in - edge[:, self.outer_edge].mean(axis=1))
        return contrast * signed_edge * xp.sqrt(structure) / xp.maximum(background, .2)


def scan_curves(recon, scorer, requests, direction, check_stop, flow_recon=None):
    """Reconstruct each requested depth once and score only the nominated ROIs."""
    depths = sorted(requests)
    if not depths:
        return
    data = recon.propagate_layers_device((direction * z for z in depths), batch_size=4)
    flow = (flow_recon.propagate_layers_device((direction * z for z in depths), batch_size=2)
            if flow_recon is not None else None)
    for z, plane in zip(depths, data, strict=True):
        check_stop()
        members = np.asarray(requests[z], dtype=np.intp)
        values = scorer.score(plane, members)
        if flow is not None:
            values = scorer.xp.maximum(0., values - .5 * scorer.score(next(flow), members))
        yield z, members, values.get() if recon.use_gpu else values


def local_peaks(values):
    interior = np.flatnonzero((values[1:-1] >= values[:-2]) & (values[1:-1] >= values[2:]) &
                              ((values[1:-1] > values[:-2]) | (values[1:-1] > values[2:]))) + 1
    return sorted(interior, key=lambda index: -values[index])


def refine_targets(recon, scorer, direction, seeds, options, check_stop, flow_recon, depth_windows=None):
    windows = defaultdict(list)
    start, stop = options["start_mm"], options["stop_mm"]
    fine, radius = options["fine_step_mm"], options["coarse_step_mm"]
    for member, center in seeds:
        low, high = depth_windows[member] if depth_windows is not None else (start, stop)
        left = max(0, ceil((max(low, center - radius) - start) / fine - 1e-8))
        right = int(np.floor((min(stop, high, center + radius) - start) / fine + 1e-8))
        for index in range(left, right + 1):
            windows[round(start + index * fine, 9)].append(member)
    curves = defaultdict(list)
    requests = {z: sorted(set(members)) for z, members in windows.items()}
    for z, members, scores in scan_curves(recon, scorer, requests, direction, check_stop, flow_recon):
        for member, score in zip(members, scores, strict=True):
            curves[member].append((z, float(score)))
    return curves


def search_focus(recon, boxes, confidence, options, direction, check_stop, *, flow_background=None,
                 reconstructed_board_candidates=False, depth_windows=None, attention_map=None, attn_threshold=0.20):
    start, stop, step = (options[key] for key in ("start_mm", "stop_mm", "coarse_step_mm"))
    board = options["mode"] == "board"
    height, width = recon.original_shape
    sizes = boxes[:, 2:] - boxes[:, :2]
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    margin = (1.35 if board else 1.5) * sizes / 2
    inside = ((centers - margin >= 0) & (centers + margin < (width - 1, height - 1))).all(axis=1)
    minimum_span = (10 if reconstructed_board_candidates else 20) if board else 3
    eligible = inside & (sizes.min(axis=1) >= minimum_span)
    if board and not reconstructed_board_candidates:
        eligible &= confidence >= max(.25, options["detector_confidence"])
    members = np.flatnonzero(eligible)
    results = [FocusResult(None, None, "board_candidate_excluded" if board else "roi_outside_or_too_small")
               for _ in boxes]
    attn_active = attention_map is not None and not board
    summary = dict(mode=options["mode"], eligible_candidates=len(members), coarse_layers=0, fine_layers=0,
                   board_z_mm=None, board_status="insufficient_targets" if board else None,
                   flow_damping=0., attention_guided_focus=attn_active)
    if attn_active:
        summary["attention_threshold"] = float(attn_threshold)
    if len(members) < (3 if board else 1):
        return results, summary
    scorer = FocusScorer(recon, boxes, board, attention_map=attention_map, attn_threshold=attn_threshold)
    flow_recon = None
    if flow_background is not None and not board:
        flow_recon = AngularSpectrumReconstructor(recon.original_shape, recon.config)
        flow_recon.prepare(correct_background(flow_background, None, mode="none", strength=0))
        summary["flow_damping"] = .5
    depths = np.unique(np.append(start + step * np.arange(ceil((stop - start) / step)), stop))
    if depth_windows is None:
        stack = np.asarray([scores for _, _, scores in scan_curves(
            recon, scorer, dict.fromkeys(depths, members), direction, check_stop, flow_recon)])
        summary["coarse_layers"] = len(depths)
    else:
        low, high = depth_windows[members].T
        eligible_layers = ((depths[:, None] >= low - 1e-9) & (depths[:, None] <= high + 1e-9))
        usable = eligible_layers.sum(axis=0) >= 3
        eligible_layers &= usable
        requests = {z: members[mask] for z, mask in zip(depths, eligible_layers, strict=True) if mask.any()}
        stack = np.full((len(depths), len(members)), np.nan)
        depth_columns = {z: column for column, z in enumerate(depths)}
        for z, subset, scores in scan_curves(recon, scorer, requests, direction, check_stop, flow_recon):
            stack[depth_columns[z], np.searchsorted(members, subset)] = scores
        summary["coarse_layers"] = len(requests)
    if board:
        scales = np.maximum(np.quantile(stack, .90, axis=0), 1e-6)
        aggregate = np.median(stack / scales, axis=1)
        winner = int(aggregate.argmax())
        if winner in (0, len(depths) - 1):
            summary["board_status"] = "range_boundary"
            return results, summary
        for member in members:
            results[member] = FocusResult(float(depths[winner]), None, "board_no_consensus")
        center = float(depths[winner])
        curves = refine_targets(recon, scorer, direction, [(member, center) for member in members],
                                options, check_stop, None)
        scores = np.array([[score for _, score in curves[member]] for member in members])
        fine_levels = np.array([z for z, _ in curves[members[0]]])
        summary["fine_layers"] = len(fine_levels)
        agreed = np.abs(depths[stack.argmax(axis=0)] - center) <= 2 * step
        if agreed.sum() < max(3, ceil(len(members) / 2)):
            summary["board_status"] = "no_plane_consensus"
            return results, summary
        fine_peak = int(np.median(scores[agreed] / scales[agreed, None], axis=0).argmax())
        if fine_peak in (0, len(fine_levels) - 1):
            summary["board_status"] = "fine_window_boundary"
            return results, summary
        depth = float(fine_levels[fine_peak])
        for j, member in enumerate(members):
            if agreed[j]:
                results[member] = FocusResult(center, depth, "board_consensus", float(scores[j, fine_peak]))
        summary.update(board_z_mm=depth, board_status="accepted", board_support=int(agreed.sum()))
        return results, summary

    seeds, candidates = [], {}
    for j, member in enumerate(members):
        curve = stack[:, j]
        levels = depths
        if depth_windows is not None:
            valid = np.isfinite(curve)
            if not valid.any():
                results[member] = FocusResult(None, None, "model_prior_outside_scan")
                continue
            levels, curve = depths[valid], curve[valid]
        winner = int(curve.argmax())
        if winner in (0, len(levels) - 1):
            status = "weak_peak" if curve[winner] <= 1e-6 else "range_boundary"
            results[member] = FocusResult(float(levels[winner]), None, status, float(curve[winner]))
            continue
        peaks = local_peaks(curve)
        strongest = peaks[0]
        selected = [strongest, *[i for i in peaks[1:] if abs(i - strongest) >= 2][:1]]
        candidates[member] = (float(levels[strongest]), float(np.median(curve)), [float(levels[i]) for i in selected])
        seeds.extend((member, float(levels[i])) for i in selected)
    curves = refine_targets(recon, scorer, direction, seeds, options, check_stop, flow_recon, depth_windows)
    summary["fine_layers"] = len({z for values in curves.values() for z, _ in values})
    for member, (coarse, baseline, centers) in candidates.items():
        samples = curves[member]
        peaks = []
        for center in centers:
            local = [(z, score) for z, score in samples if abs(z - center) <= step + 1e-8]
            best = max(range(len(local)), key=lambda i: local[i][1])
            z, score = local[best]
            peaks.append((score, z, best in (0, len(local) - 1)))
        peaks.sort(reverse=True)
        score, depth, boundary = peaks[0]
        prominence = (score - baseline) / max(score, 1e-6)
        alt = next(((s, z) for s, z, _ in peaks[1:] if abs(z - depth) >= step), None)
        if score <= 1e-6 or prominence < .20:
            status = "weak_peak"
        elif boundary or depth <= start or depth >= stop:
            status = "fine_window_boundary"
        elif alt is not None and alt[0] >= .90 * score:
            status = "ambiguous_peak"
        else:
            status = "accepted"
        results[member] = FocusResult(coarse, depth if status == "accepted" else None, status, score,
                                      prominence, alt[1] if alt is not None else None)
    return results, summary


def find_reconstructed_board(recon, options, direction, check_stop, *, excluded, cap):
    """Recover a coplanar board from dark circular bodies on propagated planes."""
    from holography_core.particle_bodies import propose_bodies

    start, stop = options["start_mm"], options["stop_mm"]
    step = max(options["coarse_step_mm"], min(3., (stop - start) / 8))
    depths = np.unique(np.append(start + step * np.arange(ceil((stop - start) / step)), stop))
    height, width = recon.original_shape
    region = (slice(2, height - 2), slice(2, width - 2))
    trials = []
    for depth, plane in zip(depths, recon.propagate_layers_device(direction * depths, batch_size=4), strict=True):
        check_stop()
        data = plane.get() if recon.use_gpu else plane
        bodies = propose_bodies(data, region, min(64, max(20, cap)), exclusion_mask=excluded)
        boxes, contrasts = [], []
        for (left, top, right, bottom), area, contrast, _, _, polarity in bodies:
            w, h = right - left, bottom - top
            diameter = 2 * np.sqrt(area / np.pi)
            if (polarity >= 0 or not 10 <= diameter <= min(height, width) / 8 or min(w, h) < .72 * max(w, h)
                    or not .60 <= area / (w * h) <= .93 or contrast < .08):
                continue
            x, y = (left + right) / 2, (top + bottom) / 2
            radius = diameter / 2
            margin = 1.35 * radius
            if x - margin >= 0 and y - margin >= 0 and x + margin < width - 1 and y + margin < height - 1:
                boxes.append((x - radius, y - radius, x + radius, y + radius))
                contrasts.append(contrast)
        if len(boxes) < 3:
            continue
        boxes = np.asarray(boxes, dtype=np.float32)
        contrasts = np.asarray(contrasts)
        edges = FocusScorer(recon, boxes, True).score(plane, np.arange(len(boxes)))
        edges = edges.get() if recon.use_gpu else edges
        ranked = np.argsort(-(edges * contrasts), kind="stable")[:cap]
        ranked = ranked[edges[ranked] > .04]
        if len(ranked) >= 3:
            quality = float(np.sum((edges * contrasts)[ranked[:12]]))
            trials.append((quality, float(depth), boxes[ranked], contrasts[ranked]))

    details = dict(discovery_planes=len(depths), seed_spacing_mm=step, viable_planes=len(trials), attempted=[])
    for _, seed, boxes, contrasts in sorted(trials, key=lambda trial: -trial[0])[:3]:
        local = dict(options, start_mm=max(start, seed - 1.5 * step), stop_mm=min(stop, seed + 1.5 * step),
                     coarse_step_mm=max(options["fine_step_mm"], min(.5, options["coarse_step_mm"])))
        results, summary = search_focus(recon, boxes, contrasts, local, direction, check_stop,
                                        reconstructed_board_candidates=True)
        details["attempted"].append(dict(seed_z_mm=seed, board_status=summary["board_status"]))
        if summary["board_z_mm"] is not None:
            return (np.column_stack((boxes, contrasts)).astype(np.float32), results, summary), details
    return None, details


def point_depth_windows(centers, priors):
    """Keep separated axial proposals on their own side of each overlap midpoint."""
    priors = np.asarray(priors, dtype=float)
    windows = np.column_stack((priors - POINT_PRIOR_RADIUS_MM, priors + POINT_PRIOR_RADIUS_MM))
    distances = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=-1)
    lower, upper = np.where((distances <= POINT_OVERLAP_PX) &
                            (priors[None, :] - priors[:, None] >= POINT_AXIAL_SPLIT_MM))
    mid = (priors[lower] + priors[upper]) / 2
    np.minimum.at(windows[:, 1], lower, mid - .05)
    np.maximum.at(windows[:, 0], upper, mid + .05)
    return windows


def search_point_focus(recon, centers, confidence, pitch, options, direction, check_stop, *, flow_background=None,
                       depth_priors=None, attention_map=None, attn_threshold=0.20):
    """Give center-only detectors a pixel-anchored multi-scale ROI ladder on the actual grid."""
    spans = np.asarray(POINT_SPANS_PX, dtype=np.float64)
    half = spans[None, :, None] / 2
    grids = np.concatenate((centers[:, None, :] - half, centers[:, None, :] + half), axis=2)
    select = np.empty(len(centers), dtype=np.intp)
    windows = (np.repeat(point_depth_windows(centers, depth_priors), len(spans), axis=0)
               if depth_priors is not None else None)
    hypotheses, summary = search_focus(
        recon, grids.reshape(-1, 4), np.repeat(confidence, len(spans)), options, direction, check_stop,
        flow_background=flow_background, depth_windows=windows,
        attention_map=attention_map, attn_threshold=attn_threshold)
    results = []
    for i in range(len(centers)):
        trials = hypotheses[i * len(spans):(i + 1) * len(spans)]
        ranked = sorted(enumerate(trials), key=lambda item: (item[1].depth is not None, item[1].score or 0.),
                        reverse=True)
        scale, result = ranked[0]
        if result.depth is not None:
            alternative = next((other for _, other in ranked[1:] if other.depth is not None and
                                abs(other.depth - result.depth) >= options["coarse_step_mm"] and
                                other.score >= .90 * result.score), None)
            if alternative is not None:
                result = FocusResult(result.coarse, None, "ambiguous_roi_scale", result.score,
                                     result.prominence, alternative.depth)
        select[i] = scale
        results.append(result)
    summary["eligible_roi_scales"] = summary.pop("eligible_candidates")
    summary["eligible_candidates"] = sum(result.status != "roi_outside_or_too_small" for result in results)
    summary["point_roi_span_um"] = (spans * float(pitch)).tolist()
    summary["point_roi_span_px"] = spans.tolist()
    if depth_priors is not None:
        summary["model_prior_half_width_mm"] = POINT_PRIOR_RADIUS_MM
    return grids[np.arange(len(centers)), select].astype(np.float32), results, summary


def measure_at_focus(recon, boxes, results, pitch, direction, check_stop):
    """Segment raw full-frame intensity at the exact selected propagation depth."""
    from pod_attention_inference import contour_metrics

    contours = [None] * len(boxes)
    by_depth = defaultdict(list)
    for index, result in enumerate(results):
        if result.depth is not None:
            by_depth[direction * result.depth].append(index)
    depths = sorted(by_depth)
    height, width = recon.original_shape
    for z, plane in zip(depths, recon.propagate_layers_device(depths, batch_size=4), strict=True):
        check_stop()
        plane_host = plane.get() if recon.use_gpu else plane
        for i in by_depth[z]:
            x0, y0, x1, y1 = boxes[i]
            x, y = np.rint(((x0 + x1) / 2, (y0 + y1) / 2)).astype(int)
            span = max(x1 - x0, y1 - y0)
            radius = max(24, ceil(1.6 * span))
            left, top = max(0, x - radius), max(0, y - radius)
            patch = plane_host[top:min(height, y + radius), left:min(width, x + radius)]
            res = contour_metrics(patch, (x - left, y - top), (left, top), (height, width), span, pitch,
                                  adaptive=True, include_bbox=True)
            if (res is None or res["longest_diameter_um"] / pitch > 0.38 * (2 * radius)) and radius < 256:
                r2 = min(256, max(radius * 2, 160))
                left2, top2 = max(0, x - r2), max(0, y - r2)
                patch2 = plane_host[top2:min(height, y + r2), left2:min(width, x + r2)]
                res2 = contour_metrics(patch2, (x - left2, y - top2), (left2, top2), (height, width),
                                       max(span, r2 * 0.5), pitch, adaptive=True, include_bbox=True)
                if res2 is not None:
                    res = res2
            contours[i] = res
    return contours
