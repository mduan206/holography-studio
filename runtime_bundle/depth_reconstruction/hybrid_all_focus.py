"""Particle deduplication and full-frame intensity composition for Hybrid."""

from collections import defaultdict
from math import isfinite
from pathlib import Path
from shutil import copyfile

import numpy as np
from PIL import Image, ImageDraw


ALL_FOCUS_NAME = "ALL_FOCUS.png"
ALL_FOCUS_CLEAN_NAME = "ALL_FOCUS_clean.png"
INTENSITY_DISPLAY_MAX = 2.0
INTENSITY_HIGHLIGHT_PERCENTILE = 99.9
INTENSITY_DISPLAY_MAPPING = "median_anchored_highlight_compression"
FOCUS_BOX_MARGIN_PX = 2
DEFAULT_OVERLAP = .50
DEFAULT_AREA_SIMILARITY = .80
BOX_SIZED_COLOR = "#32ebbc"
BOX_DIFFERENCE_COLOR = "#71aaff"
BOX_UNSIZED_COLOR = "#ffb66c"
BOX_COLORS = {"sized": BOX_SIZED_COLOR, "difference": BOX_DIFFERENCE_COLOR, "unsized": BOX_UNSIZED_COLOR}
BOX_FIELDS = ("box_left_px", "box_top_px", "box_right_px", "box_bottom_px")
_OBJECT_DEPTH_TOLERANCE_MM = .3


def all_focus_options(options=None):
    options = {} if options is None else options
    direction = int(options.get("direction", 1))
    if direction not in (-1, 1):
        raise ValueError("ALL FOCUS 传播方向须为 +1 或 −1。")
    destination = str(options.get("copy_folder") or "").strip()
    return dict(direction=direction, copy_folder=str(Path(destination).expanduser().resolve()) if destination else None)


def merge_options(options=None):
    options = {} if options is None else options
    overlap = float(options.get("box_iou", DEFAULT_OVERLAP))
    similar = float(options.get("area_similarity", DEFAULT_AREA_SIMILARITY))
    if not (0 <= overlap <= 1 and 0 <= similar <= 1):
        raise ValueError("重叠率和面积相似度应在 0–100% 之间。")
    return dict(box_iou=overlap, area_similarity=similar)


def particle_box(record):
    return tuple(float(record[field]) for field in BOX_FIELDS)


def merge_particles(records, magnification, options, *, preserve_model_depth=False):
    """Keep the top-confidence record in each group of mutually matching boxes."""
    if not records:
        return [], 0
    boxes = np.asarray([particle_box(row) for row in records], dtype=np.float64)
    areas = np.prod((boxes[:, 2:] - boxes[:, :2]).clip(0), axis=1)
    depth = np.asarray([row["reconstruction_z_mm"] for row in records], dtype=np.float64)
    measured = np.asarray([row.get("apparent_equivalent_diameter_um") or 0 for row in records], dtype=np.float64)
    measured = np.where(np.isfinite(measured) & (measured > 0), measured**2, 0)
    leading = np.maximum(boxes[:, None, :2], boxes[None, :, :2])
    trailing = np.minimum(boxes[:, None, 2:], boxes[None, :, 2:])
    intersection = np.prod((trailing - leading).clip(0), axis=2)
    union = areas[:, None] + areas[None, :] - intersection
    overlap = intersection / np.maximum(union, 1e-12)
    both_measured = (measured[:, None] > 0) & (measured[None, :] > 0)
    a = np.where(both_measured, measured[:, None], areas[:, None])
    b = np.where(both_measured, measured[None, :], areas[None, :])
    area_ratio = np.minimum(a, b) / np.maximum(np.maximum(a, b), 1e-12)
    depth_tolerance = _OBJECT_DEPTH_TOLERANCE_MM / magnification
    close = ((intersection > 0) & (overlap > options["box_iou"]) & (area_ratio > options["area_similarity"])
             & (np.abs(depth[:, None] - depth[None, :]) <= depth_tolerance + 1e-9))
    if preserve_model_depth:
        from hybrid_physical_focus import POINT_AXIAL_SPLIT_MM

        candidate_depth = np.asarray([row["candidate_z_mm"] for row in records], dtype=float)
        close &= np.abs(candidate_depth[:, None] - candidate_depth[None, :]) < POINT_AXIAL_SPLIT_MM

    assignment = np.zeros(len(records), dtype=bool)
    grouped = {}
    order = np.asarray(sorted(range(len(records)), key=lambda i: (
        "focus_status" in records[i] and not records[i]["measurement_valid"], -records[i]["confidence"], i)))
    for i in order:
        if assignment[i]:
            continue
        assignment[i] = True
        group = [i]
        for j in order[close[i, order] & ~assignment[order]]:
            if close[j, group].all():
                group.append(j)
                assignment[j] = True
        grouped[i] = group
    out = []
    for leader, group in sorted(grouped.items()):
        row = records[leader].copy()
        row.update(merged_box_count=len(group),
                   merged_source_particle_ids=" ".join(str(records[i]["particle_id"]) for i in sorted(group)))
        out.append(row)
    return out, len(records) - len(out)


def clipped_box(record, shape):
    height, width = shape
    x0, y0, x1, y1 = particle_box(record)
    left, top = np.floor((x0, y0)).astype(int)
    right, bottom = np.ceil((x1, y1)).astype(int)
    return max(0, left), max(0, top), min(width, right), min(height, bottom)


def physical_overlay_record(record):
    return (record["reconstruction_z_mm"] not in (None, "") and
            (record["focus_status"] == "board_consensus" or record["measurement_valid"]))


def particle_box_category(row):
    if row["candidate_source"].startswith(("temporal", "difference")):
        return "difference"
    return "sized" if row["measurement_valid"] else "unsized"


def draw_particle_boxes(image, records, *, margin=0, visible=BOX_COLORS):
    draw = ImageDraw.Draw(image)
    for row in records:
        category = particle_box_category(row)
        if category not in visible:
            continue
        left, top, right, bottom = clipped_box(row, (image.height, image.width))
        if left < right and top < bottom:
            draw.rectangle((left - margin, top - margin, right - 1 + margin, bottom - 1 + margin),
                           outline=BOX_COLORS[category], width=1)


def draw_events(image, events):
    from hybrid_release import MICROBURST_COLOR

    draw = ImageDraw.Draw(image)
    for event in events:
        x, y = event["x_px"], event["row_px_from_top"]
        draw.ellipse((x - 12, y - 12, x + 12, y + 12), outline=MICROBURST_COLOR, width=3)
        draw.text((x + 14, y - 10), f"E{event['event_id']:03}", fill=MICROBURST_COLOR, stroke_width=1,
                  stroke_fill="#24262c")


def compose_focus(reconstructor, records, direction, check_stop, *, unified_depth=None, feather=False):
    finite = [i for i, row in enumerate(records) if row["reconstruction_z_mm"] is not None
              and isfinite(row["reconstruction_z_mm"])]
    depths = [direction * float(records[i]["reconstruction_z_mm"]) for i in finite]
    median = float(np.median(depths)) if depths else None
    if unified_depth is not None:
        check_stop()
        z = direction * unified_depth
        return reconstructor.propagate(z), z, 1
    base = median if median is not None else 0.
    check_stop()
    median_plane = reconstructor.propagate(base)
    canvas = median_plane.copy()
    height, width = canvas.shape
    owner = np.full((height, width), len(records), dtype=np.int32)
    priority = {i: order for order, i in enumerate(sorted(finite, key=lambda i: (-records[i]["confidence"], i)))}
    per_depth = defaultdict(list)
    for i, depth in zip(finite, depths, strict=True):
        per_depth[depth].append(i)
    for i in per_depth.get(base, ()):
        left, top, right, bottom = clipped_box(records[i], (height, width))
        if left < right and top < bottom:
            roi = np.s_[top:bottom, left:right]
            np.minimum(owner[roi], priority[i], out=owner[roi])
    # Copy only each ROI back from CUDA. The median plane is the only full-frame transfer.
    layers = sorted(per_depth.keys() - {base})
    for depth, plane in zip(layers, reconstructor.propagate_layers_device(layers, batch_size=8), strict=True):
        check_stop()
        for i in per_depth[depth]:
            left, top, right, bottom = clipped_box(records[i], (height, width))
            if left >= right or top >= bottom:
                continue
            roi = np.s_[top:bottom, left:right]
            pixels = plane[roi].get() if reconstructor.use_gpu else plane[roi]
            chosen = owner[roi] > priority[i]
            if feather:
                height_px, width_px = pixels.shape
                rows, cols = np.ogrid[:height_px, :width_px]
                ramp = max(1., min(5., min(height_px, width_px) / 4))
                alpha = np.minimum(1., np.minimum(np.minimum(rows + 1, height_px - rows),
                                                 np.minimum(cols + 1, width_px - cols)) / ramp)
                pixels = alpha * pixels + (1 - alpha) * median_plane[roi]
            np.copyto(canvas[roi], pixels, where=chosen)
            np.copyto(owner[roi], priority[i], where=chosen)
    return canvas, median, len(per_depth)


def map_all_focus_display(intensity):
    finite = intensity[np.isfinite(intensity)]
    if not finite.size:
        raise ValueError("ALL FOCUS 重建没有有限强度值。")
    white = max(INTENSITY_DISPLAY_MAX, float(np.percentile(finite, INTENSITY_HIGHLIGHT_PERCENTILE)))
    # Below the input median (1.0), retain the original display contrast.
    linear = np.where(np.isfinite(intensity), np.clip(intensity, 0, white), 0).astype(np.float64)
    highlight = linear > 1.0
    linear[highlight] = 1.0 + (linear[highlight] - 1.0) / (white - 1.0)
    pixels = np.rint(linear * (255.0 / 2.0)).astype(np.uint8)
    return pixels, dict(
        display_mapping=INTENSITY_DISPLAY_MAPPING, display_range=[0., white],
        highlight_percentile=INTENSITY_HIGHLIGHT_PERCENTILE,
        over_old_display_max_fraction=float(np.mean(finite > INTENSITY_DISPLAY_MAX)),
        display_white_fraction=float(np.mean(pixels == 255)),
    )


def export_all_focus(folder, source, records, magnification, device, direction, check_stop, *,
                     reconstructor=None, unified_depth=None, storage_profile="full"):
    from hybrid_physical_focus import make_reconstructor
    import cv2

    physical = reconstructor is not None
    if reconstructor is None:
        # Reuse already-prepared full-frame GPU reconstructor if available (zero redundant FFT!)
        try:
            from core_cpp.accelerated_pipeline import FULLFRAME_SIZING_CTX
            if FULLFRAME_SIZING_CTX.current_image_path and Path(FULLFRAME_SIZING_CTX.current_image_path).resolve() == Path(source).resolve():
                reconstructor = FULLFRAME_SIZING_CTX.get_reconstructor()
        except Exception:
            reconstructor = None
        if reconstructor is None:
            reconstructor = make_reconstructor(source, magnification, device)
    selected = [row for row in records if physical_overlay_record(row)] if physical else records
    intensity, median, levels = compose_focus(reconstructor, selected, direction, check_stop,
                                              unified_depth=unified_depth, feather=physical)
    pixels, display = map_all_focus_display(intensity)
    if storage_profile in ("balanced", "compact"):
        # Direct JPEG export: skips 3x redundant PNG encode -> decode -> JPEG encode -> delete (~250 ms/frame saved!)
        jpg_q = 90 if storage_profile == "balanced" else 84
        jpg_name = "ALL_FOCUS_clean.jpg"
        ok, enc = cv2.imencode(".jpg", pixels, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpg_q)])
        if ok:
            (folder / jpg_name).write_bytes(enc.tobytes())
            file_out = jpg_name
            clean_out = jpg_name
        else:
            Image.fromarray(pixels).save(folder / ALL_FOCUS_CLEAN_NAME)
            file_out = ALL_FOCUS_CLEAN_NAME
            clean_out = ALL_FOCUS_CLEAN_NAME
    else:
        clean = Image.fromarray(pixels)
        clean.save(folder / ALL_FOCUS_CLEAN_NAME)
        preview = clean.convert("RGB")
        draw_particle_boxes(preview, selected, margin=FOCUS_BOX_MARGIN_PX)
        preview.save(folder / ALL_FOCUS_NAME)
        file_out = ALL_FOCUS_NAME
        clean_out = ALL_FOCUS_CLEAN_NAME
    return dict(file=file_out, clean_file=clean_out, background_z_mm=median,
                empty_frame_z_mm=0. if median is None else None,
                particle_depth_layers=levels,
                background_source=("board_consensus" if unified_depth is not None else
                                   "median_particle_depth" if median is not None else "sensor_plane"),
                composited_candidates=len(selected), feathered_boxes=physical and unified_depth is None,
                overlapping_box_priority="highest_confidence", backend=reconstructor.backend_description(),
                quantity="intensity", input_scaling="raw_median_normalized", **display,
                box_margin_px=FOCUS_BOX_MARGIN_PX)


def copy_all_focus(source, destination):
    pending = destination.with_suffix(".png.tmp")
    try:
        copyfile(source, pending)
        pending.replace(destination)
    finally:
        pending.unlink(missing_ok=True)
