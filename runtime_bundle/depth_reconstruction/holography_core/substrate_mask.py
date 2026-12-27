"""Segment a substrate within the lowest quarter of an unmasked image."""

from .backend import np, scipy_ndimage


def _frame_threshold(gray):
    counts = np.bincount(gray.ravel(), minlength=256).astype(float)
    levels = np.arange(256)
    below = np.cumsum(counts)
    above = below[-1] - below
    moment = np.cumsum(counts * levels)
    valid = (below > 0) & (above > 0)
    score = np.zeros(256)
    score[valid] = (moment[-1] * below[valid] - below[-1] * moment[valid])**2 / (
        below[valid] * above[valid]
    )
    return int(np.clip(np.argmax(score), 100, 150))


def _remove_isolated_pixels(dark):
    return scipy_ndimage.maximum_filter(
        scipy_ndimage.minimum_filter(dark, size=3, mode="nearest"), size=3, mode="nearest"
    )


def _band_component(gray):
    """Select a compact dark base, tightening contrast when it joins the plume."""
    height, width = gray.shape
    lower = slice(2 * height // 5, None)
    density = scipy_ndimage.uniform_filter((gray < 115).astype(np.float32), size=21, mode="nearest")
    dense_base = density[lower] > 0.48
    fallback = None
    for threshold in (115, 100, 85, 65, 45, 30, 20):
        labels, count = scipy_ndimage.label(_remove_isolated_pixels(gray < threshold))
        support = np.bincount(labels[lower][dense_base], minlength=count+1)
        support[0] = 0
        if not support.any():
            break
        boxes = scipy_ndimage.find_objects(labels)
        seeds = np.flatnonzero(support >= 20)
        seeds = sorted(seeds, key=lambda index: support[index], reverse=True)
        for index in seeds:
            rows, cols = boxes[index-1]
            span, thickness = cols.stop-cols.start, rows.stop-rows.start
            # A suspended substrate needs a horizontally extended bottom
            # footprint. Round calibration marks and tall connected plumes
            # fail this check before any holes in the selected base are filled.
            if span >= max(10, 0.08*width) and 8 <= thickness <= 0.45*span:
                if rows.start > 0:
                    return labels == index, threshold
                if fallback is None:
                    fallback = labels == index, threshold
    return fallback if fallback is not None else (np.zeros_like(gray, dtype=bool), 115)


def _frame_component(gray, threshold):
    dark = scipy_ndimage.binary_fill_holes(_remove_isolated_pixels(gray < threshold))
    # Measure each column upward from the bottom. A horizontal bridge through
    # the substrate must not let a flood fill climb into a side wall or plume.
    depths = np.logical_and.accumulate(dark[::-1], axis=0).sum(axis=0).astype(np.int32)
    window = max(3, 2 * (gray.shape[1] // 40) + 1)
    depths = scipy_ndimage.grey_opening(depths, size=window, mode="nearest")
    labels, count = scipy_ndimage.label(depths >= 3)
    support = np.bincount(labels, minlength=count + 1)
    allowed = support >= max(10, 0.08 * gray.shape[1])
    allowed[0] = False
    depths[~allowed[labels]] = 0
    return (gray.shape[0] - np.arange(gray.shape[0]))[:, None] <= depths


def _limit_side_spread(body):
    """Require nearby interior support for the mask height at each side."""
    height, width = body.shape
    margin = max(1, width // 12)
    if width <= 4 * margin:
        return body
    top = np.where(body.any(axis=0), body.argmax(axis=0), height)
    left_top = int(np.median(top[margin:2 * margin]))
    right_top = int(np.median(top[-2 * margin:-margin]))
    body[:left_top, :margin] = False
    body[:right_top, -margin:] = False
    return body


def segment_bottom_substrate(gray, mode="auto"):
    """Return the automatic substrate mask on the full sensor pixel grid.

    Gray is a uint8 display mapping of the physical amplitude, before any
    scale-bar footer is appended. True pixels are excluded only in detection.
    """
    gray = np.asarray(gray)
    if gray.ndim != 2 or gray.dtype != np.uint8 or gray.size == 0:
        raise ValueError("基底分割需要同尺寸的非空二维 8 位振幅图。")
    if mode not in {"auto", "frame", "band"}:
        raise ValueError("基底掩膜模式必须为 auto、frame 或 band。")
    if mode == "auto":
        mode = "frame" if (gray[-3:] < 120).mean() > 0.25 else "band"
    threshold = _frame_threshold(gray) if mode == "frame" else 115
    band_height = gray.shape[0] // 4
    if band_height < 3 or gray.min() == gray.max():
        return np.zeros_like(gray, dtype=bool), mode, threshold

    lower = gray[-band_height:]
    if mode == "frame":
        bottom = lower[-min(6, band_height):]
        dark = bottom[bottom < threshold]
        if dark.size:
            base_level = float(np.percentile(dark, 35))
            threshold = min(threshold, int(max(40, base_level + 24, 1.65 * base_level)))
        body = _frame_component(lower, threshold)
    else:
        body, threshold = _band_component(lower)
    mask = np.zeros_like(gray, dtype=bool)
    mask[-band_height:] = _limit_side_spread(scipy_ndimage.binary_fill_holes(body))
    return mask, mode, threshold


def contour_overlaps_substrate(contour, mask):
    """Check the measured silhouette on the same grid as the substrate."""
    (x0, y0, x1, y1), pixels = contour
    return bool(np.any(pixels & mask[y0:y1, x0:x1]))
