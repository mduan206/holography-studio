"""Signed, scale-aware particle body proposals and local contour evidence."""

from __future__ import annotations

from .backend import np, scipy_ndimage
from .cancellation import check_cancelled
from .focus import sobel_tenengrad_variance
from .images import gaussian_lowpass_series


BODY_SOURCE = "all_focus_multiscale_body"


def segment_seeded_body(image, center, diameter, polarity, *, contrast_scale=1.0):
    """Return a tight bounding box and mask for a compact signed component."""
    x, y = center
    extent = max(4, int(np.ceil(0.90 * diameter)))
    height, width = image.shape
    left, top = max(0, x - extent), max(0, y - extent)
    right, bottom = min(width, x + extent + 1), min(height, y + extent + 1)
    data = np.asarray(image[top:bottom, left:right], dtype=np.float32)
    if min(data.shape) < 5:
        return None
    yy, xx = np.ogrid[top - y:bottom - y, left - x:right - x]
    distance2 = xx * xx + yy * yy
    exterior = (distance2 >= (0.62 * diameter) ** 2) & (distance2 <= (0.86 * diameter) ** 2)
    if np.count_nonzero(exterior) < 8:
        return None
    smooth = scipy_ndimage.gaussian_filter(data, min(2.5, max(0.45, diameter * 0.045)))
    background = float(np.median(smooth[exterior]))
    core = float(np.median(smooth[distance2 <= max(1.0, 0.18 * diameter) ** 2]))
    contrast = polarity * (core - background)
    if contrast < 0.045 * contrast_scale * max(abs(background), 1e-6):
        return None
    foreground = polarity * (smooth - background) >= 0.45 * contrast
    labels, _ = scipy_ndimage.label(foreground)
    label = labels[y - top, x - left]
    if not label:
        return None
    mask = scipy_ndimage.binary_fill_holes(labels == label)
    # An edge extending out of this search window cannot establish a separate body.
    if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
        return None
    rows, cols = np.nonzero(mask)
    x0, x1, y0, y1 = int(cols.min()), int(cols.max()) + 1, int(rows.min()), int(rows.max()) + 1
    box_width, box_height = x1 - x0, y1 - y0
    span = max(box_width, box_height)
    if (span < max(2, 0.48 * diameter) or span > 1.58 * diameter
            or min(box_width, box_height) < 0.30 * span
            or len(rows) < max(3, 0.48 * box_width * box_height)):
        return None
    if np.hypot(float(cols.mean()) - (x - left), float(rows.mean()) - (y - top)) > 0.28 * span:
        return None
    return (left + x0, top + y0, left + x1, top + y1), mask[y0:y1, x0:x1].copy()


def box_overlap(first, second):
    ax, ay, bx, by = first
    cx, cy, dx, dy = second
    intersection = max(0, min(bx, dx) - max(ax, cx)) * max(0, min(by, dy) - max(ay, cy))
    return intersection / ((bx - ax) * (by - ay) + (dx - cx) * (dy - cy) - intersection)


def _small_focus_has_separate_minimum(patch, silhouette, box, background, contrast_scale):
    """Resolve dark cores at native pixel scale and check the saddle between them."""
    smooth = scipy_ndimage.gaussian_filter(patch, 0.5)
    main = np.unravel_index(np.argmin(np.where(silhouette, smooth, np.inf)), smooth.shape)
    neighborhood = np.ones((3, 3), dtype=bool)
    minima = smooth == scipy_ndimage.minimum_filter(smooth, footprint=neighborhood)
    x0, y0, x1, y1 = box
    for row, col in zip(*np.nonzero(minima[y0:y1, x0:x1])):
        row, col = row + y0, col + x0
        weaker_core = max(float(smooth[main]), float(smooth[row, col]))
        depth = background - weaker_core
        if (row, col) == main or depth < 0.07 * contrast_scale * background:
            continue
        # A second core must stay separate after raising the contour level by
        # a material amount. This ignores shallow ripples on the same particle.
        saddle_level = weaker_core + max(0.035 * contrast_scale * background, 0.20 * depth)
        labels, _ = scipy_ndimage.label(smooth <= saddle_level, structure=neighborhood)
        secondary = labels[row, col]
        primary = labels[main]
        if secondary == primary:
            continue
        if any(np.any(edge == secondary) for edge in (labels[0], labels[-1], labels[:, 0], labels[:, -1])):
            continue
        # A subpixel dark core can have only one central pixel. Require at
        # least one other supporting raw pixel so isolated spikes do not count.
        local = np.s_[max(0, row-1):row+2, max(0, col-1):col+2]
        support_level = background - 0.30 * (background - float(smooth[row, col]))
        support = (patch[local] <= support_level) & (labels[local] != primary)
        if np.count_nonzero(support) >= 2:
            return True
    return False


def small_particle_boundary_review(plane, body, background, shortest, longest, contrast_scale):
    """Require an outward dark-to-light edge in each sector of a small silhouette."""
    (x0, y0, x1, y1), mask = body
    if mask.sum() > 25 and shortest > 5.0:
        return {}
    ratio = float(longest / shortest)
    result = {"small_particle_feret_ratio": ratio}
    if ratio > 3.0:
        result["focus_boundary_rejection"] = "small_particle_excessive_aspect_ratio"
        return result
    if (background is None or x0 < 2 or y0 < 2 or x1+2 > plane.shape[1] or y1+2 > plane.shape[0]):
        result["focus_boundary_rejection"] = "small_particle_boundary_unverified"
        return result

    # Starting inside the segmented body keeps angular sectors meaningful even
    # for a two-pixel-wide candidate. Distances are in native image pixels.
    yy, xx = np.nonzero(mask)
    nearest = np.argmin((xx - xx.mean())**2 + (yy - yy.mean())**2)
    cx, cy = xx[nearest] + 2, yy[nearest] + 2
    angles = (np.arange(24) - 1) * (np.pi / 12)
    dx, dy = np.cos(angles), np.sin(angles)
    radii = np.arange(0, longest + 1, .25)
    silhouette = np.pad(mask, 2)
    inside = scipy_ndimage.map_coordinates(
        silhouette, [cy + dy[:, None]*radii, cx + dx[:, None]*radii], order=0
    )
    boundary = radii[np.argmax(~inside, axis=1)] - .125
    image = plane[y0-2:y1+2, x0-2:x1+2]
    inner_radius = np.maximum(0, boundary - .45)
    outer_radius = boundary + .90
    inner = scipy_ndimage.map_coordinates(image, [cy + dy*inner_radius, cx + dx*inner_radius],
                                          order=1, mode="nearest")
    outer = scipy_ndimage.map_coordinates(image, [cy + dy*outer_radius, cx + dx*outer_radius],
                                          order=1, mode="nearest")
    contrast = (outer - inner) / background
    sectors = np.median(contrast.reshape(8, 3), axis=1)
    passed = sectors >= .025 * contrast_scale
    result.update(small_particle_boundary_supported_sectors=int(passed.sum()),
                  small_particle_boundary_min_contrast=float(sectors.min()),
                  focus_boundary_rejection=None if passed.all() else "small_particle_open_boundary")
    return result


def focused_morphology_rejection(plane, body, focused_bbox, background, *, contrast_scale=1.0):
    """Check for separated lobes or another dark body in the final focus box."""
    (left, top, right, bottom), mask = body
    distance = scipy_ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    min_core_radius = max(2.0, 0.25 * float(distance.max()))
    peaks = ((distance >= min_core_radius)
             & (distance == scipy_ndimage.maximum_filter(distance, size=3)))
    # Test each supported radius. A narrow neck disconnects the cores before
    # erosion reaches the smaller center. A thick shared area stays connected.
    radii = distance[peaks]
    for radius in np.unique(radii):
        cores, _ = scipy_ndimage.label(distance >= 0.72 * radius)
        if np.unique(cores[peaks & (distance >= radius)]).size > 1:
            return "focus_morphology_multiple_cores"

    if background is None:
        return None
    x0, y0, x1, y1 = focused_bbox
    height, width = plane.shape
    x, y = max(0, x0 - 4), max(0, y0 - 4)
    patch = plane[y:min(height, y1 + 4), x:min(width, x1 + 4)]
    silhouette = np.zeros(patch.shape, dtype=bool)
    silhouette[top-y:bottom-y, left-x:right-x] = mask
    if (mask.sum() <= 25 or max(right - left, bottom - top) <= 7) and _small_focus_has_separate_minimum(
        patch, silhouette, (x0-x, y0-y, x1-x, y1-y), background, contrast_scale
    ):
        return "focus_morphology_small_separated_minima"
    contrast = max(0.045 * contrast_scale * background, 0.5 * (background - float(np.median(patch[silhouette]))))
    dark, _ = scipy_ndimage.label(patch <= background - contrast)
    associated = np.unique(dark[scipy_ndimage.binary_dilation(silhouette)])
    for label, bounds in enumerate(scipy_ndimage.find_objects(dark), 1):
        if label in associated:
            continue
        rows, cols = bounds
        if (rows.start == 0 or cols.start == 0 or rows.stop == patch.shape[0]
                or cols.stop == patch.shape[1]):
            continue
        box_height, box_width = rows.stop - rows.start, cols.stop - cols.start
        if min(box_height, box_width) < max(2, 0.3 * max(box_height, box_width)):
            continue
        component = dark[bounds] == label
        rr, cc = np.nonzero(component)
        if rr.size < max(4, 0.5 * box_height * box_width):
            continue
        center_x = x + cols.start + float(cc.mean())
        center_y = y + rows.start + float(rr.mean())
        if x0 <= center_x < x1 and y0 <= center_y < y1:
            return "focus_morphology_disjoint_body"
    return None


def propose_bodies(image, valid_region, max_candidates, exclusion_mask=None, *, contrast_scale=1.0):
    """Find signed spatial and scale maxima, then recover the full-size component."""
    limit = min(image.shape) / 7
    scales = [1.8]
    while scales[-1] < limit:
        scales.append(scales[-1] * 1.42)
    if len(scales) < 3:
        return []
    # The largest candidate response needs an adjacent scale for comparison.
    scales.append(scales[-1] * 1.42)
    floor = max(1e-6, 0.35 * float(np.median(np.abs(image))))
    filtered = gaussian_lowpass_series(image, scales)
    near = next(filtered)
    previous, current = None, None
    seeds = []
    ys, xs = valid_region
    for index, far in enumerate(filtered, 1):
        check_cancelled()
        signed = (near - far) / np.maximum(np.abs(far), floor)
        strength = np.abs(signed)
        if previous is not None:
            response, sign, sigma = current
            size = 2 * max(1, int(sigma / 2)) + 1
            maxima = (response >= 0.045 * contrast_scale) & (response > previous) & (response >= strength)
            maxima &= response == scipy_ndimage.maximum_filter(response, size=size, mode="nearest")
            for y, x in zip(*np.nonzero(maxima)):
                cy, cx = int(y), int(x)
                if ys.start <= cy < ys.stop and xs.start <= cx < xs.stop:
                    if exclusion_mask is not None and exclusion_mask[cy, cx]:
                        continue
                    seeds.append((float(response[y, x]), cx, cy, 3.9 * sigma,
                                  1 if sign[y, x] > 0 else -1))
        previous = current[0] if current is not None else None
        current = strength, signed, scales[index - 1]
        near = far

    bodies = []
    for score, x, y, diameter, polarity in sorted(seeds, reverse=True)[:4 * max_candidates]:
        check_cancelled()
        body = segment_seeded_body(image, (x, y), diameter, polarity, contrast_scale=contrast_scale)
        if body is None:
            continue
        bbox, mask = body
        x0, y0, x1, y1 = bbox
        if x0 < xs.start or x1 > xs.stop or y0 < ys.start or y1 > ys.stop:
            continue
        if any(box_overlap(bbox, prior[0]) > 0.65 for prior in bodies):
            continue
        bodies.append((bbox, int(mask.sum()), score, (x, y), diameter, polarity))
    return bodies


def _touches_body(body, distance, cx, cy):
    (ax, ay, bx, by), mask = body
    dx, dy = cx + distance.shape[1], cy + distance.shape[0]
    x0, y0, x1, y1 = max(ax, cx), max(ay, cy), min(bx, dx), min(by, dy)
    if x0 >= x1 or y0 >= y1:
        return False
    support = mask[y0-ay:y1-ay, x0-ax:x1-ax]
    # A one-pixel sliver between silhouettes is weak evidence of two bodies.
    return bool(np.any(distance[y0-cy:y1-cy, x0-cx:x1-cx][support] <= 2.0))


def body_boundary_tenengrad(plane, window, body):
    """Evaluate the same Sobel statistic on the confirmed contour band."""
    x0, y0, x1, y1 = window
    (left, top, right, bottom), mask = body
    # Keep the usual ROI normalization and enough pixels on either side of the edge.
    band_width = max(2, min(6, round(0.04 * max(right - left, bottom - top))))
    pad = band_width + 1
    x0, y0 = max(0, min(x0, left - pad)), max(0, min(y0, top - pad))
    x1, y1 = min(plane.shape[1], max(x1, right + pad)), min(plane.shape[0], max(y1, bottom + pad))
    support = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    support[top-y0:bottom-y0, left-x0:right-x0] = mask
    band = (scipy_ndimage.binary_dilation(support, iterations=band_width)
            ^ scipy_ndimage.binary_erosion(support, iterations=band_width))
    return sobel_tenengrad_variance(plane[y0:y1, x0:x1], support=band)


def review_particle_instances(candidates, particles, plane_at, scan_step_mm, *,
                              axial_resolution_mm=0.0, contrast_scale=1.0):
    """Check projected conflicts on propagated focus images before counting particles."""
    contours = {}
    owners = []
    order = sorted(range(len(candidates)), key=lambda i: (
        candidates[i].get("source") == BODY_SOURCE, candidates[i]["apparent_size_px"]
    ), reverse=True)
    for index in order:
        check_cancelled()
        candidate, particle = candidates[index], particles[index]
        particle["instance_status"] = "uncontested"
        x0, y0, x1, y1 = candidate["bbox_xyxy_px"]
        cx, cy = candidate.get("body_seed_xy_px", ((x0 + x1) // 2, (y0 + y1) // 2))
        span = candidate["apparent_size_px"]
        scale = candidate.get("body_scale_px", span)
        polarities = (candidate["body_polarity"],) if "body_polarity" in candidate else (-1, 1)
        depth = float(particle["depth_mm"])
        conflicts = []
        for owner, owner_body, distance, left, top, margin, owner_span in owners:
            row, col = cy - top, cx - left
            if 0 <= row < distance.shape[0] and 0 <= col < distance.shape[1]:
                # Also compare a larger ROI that encloses the same confirmed core.
                if distance[row, col] == 0 or (owner_span >= 1.5 * span and distance[row, col] <= margin):
                    conflicts.append((float(distance[row, col]), owner, owner_body, distance, left, top))
        if candidate["source"] != BODY_SOURCE and not conflicts:
            continue

        plane = plane_at(depth)
        body = None
        for polarity in polarities:
            body = segment_seeded_body(plane, (cx, cy), scale, polarity, contrast_scale=contrast_scale)
            if body is not None:
                break
        del plane
        if candidate["source"] == BODY_SOURCE and body is not None:
            # A scale-space proposal must still describe the same body after refocusing.
            if box_overlap(body[0], candidate["bbox_xyxy_px"]) < 0.40:
                body = None

        status = None
        for _, owner, owner_body, distance, left, top in sorted(conflicts, key=lambda conflict: conflict[0]):
            if body is None:
                status = "body_edge_fragment"
            elif _touches_body(body, distance, left, top):
                # A displacement larger than the two coarse half-peak widths is a
                # conservative gate, not a calibrated axial resolution estimate.
                separation = max(axial_resolution_mm, abs(scan_step_mm), 0.5 * (
                    float(owner["coarse_peak_width_mm"]) + float(particle["coarse_peak_width_mm"])
                ))
                separate_depth = (axial_resolution_mm > 0 and particle["accepted"] and owner["accepted"]
                                  and abs(depth - float(owner["depth_mm"])) > separation)
                if not separate_depth or segment_seeded_body(
                    plane_at(float(owner["depth_mm"])), (cx, cy), scale, polarity, contrast_scale=contrast_scale
                ) is not None:
                    status = "duplicate_body" if box_overlap(body[0], owner_body[0]) > 0.60 else "overlap_unresolved"
            if status is not None:
                particle["instance_status"] = status
                particle["overlap_owner_particle_id"] = owner["particle_id"]
                particle["rejection_reasons"].append(status)
                particle["accepted"] = False
                break
        if status is not None:
            continue
        if body is None:
            particle["instance_status"] = "body_not_resolved"
            particle["rejection_reasons"].append("body_not_resolved")
            particle["accepted"] = False
            continue
        contours[index] = body
        particle["resolved_body_bbox_xyxy_px"] = list(body[0])
        particle["instance_status"] = "independent"
        if candidate["source"] == BODY_SOURCE:
            (left, top, right, bottom), mask = body
            owner_span = max(right - left, bottom - top)
            margin = max(3, int(np.ceil(0.22 * owner_span)))
            distance = scipy_ndimage.distance_transform_edt(~np.pad(mask, margin))
            owners.append((particle, body, distance, left - margin, top - margin, margin, owner_span))
            particle["instance_status"] = "resolved_body"
    return contours
