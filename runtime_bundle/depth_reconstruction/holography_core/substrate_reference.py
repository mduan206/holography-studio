"""Find the substrate focus plane on the first frame of a recording."""

from dataclasses import dataclass, replace
from pathlib import Path
import re

from .backend import np, scipy_ndimage
from .cancellation import check_cancelled
from .config import ReconstructionConfig
from .images import correct_background, find_images, load_grayscale
from .output import normalize_for_save
from .substrate_mask import _limit_side_spread, _remove_isolated_pixels, segment_bottom_substrate

FRAME_NUMBER = re.compile(r"(.*?)(\d+)(\D*)$")


@dataclass(frozen=True)
class SubstrateReference:
    source: Path
    mask: np.ndarray
    image: np.ndarray
    mode: str
    threshold: int
    best_z_mm: float
    depths_mm: tuple[float, ...]
    edge_scores: tuple[float, ...]
    propagation_config: ReconstructionConfig | None = None

    def metadata(self):
        return dict(reference_source=str(self.source), reference_quantity="first_frame_best_reconstructed_intensity",
                    reference_z_mm=self.best_z_mm, mode=self.mode, threshold_uint8=self.threshold,
                    coarse_depths_mm=self.depths_mm, edge_scores=self.edge_scores,
                    max_height_px=int(self.mask.shape[0] // 4),
                    tracking="reference_depth_and_gray")


def sequence_key(source):
    source = Path(source)
    token = FRAME_NUMBER.fullmatch(source.stem)
    name = (token[1].casefold(), token[3].casefold()) if token is not None else (source.stem.casefold(),)
    return source.parent, source.suffix.casefold(), name


def first_sequence_frame(source):
    """Choose the earliest numbered sibling in the same filename series."""
    source = Path(source).resolve()
    key = sequence_key(source)
    for sibling in find_images(source.parent):
        if sequence_key(sibling) == key:
            return sibling
    return source


def _surface(mask):
    height, width = mask.shape
    top = np.argmax(mask, axis=0)
    columns = np.arange(width)
    margin = max(1,width//12)
    select = mask.any(axis=0) & (top <= height-10) & (columns >= margin) & (columns < width-margin)
    return top[select],columns[select]


def _edge_contrast(image, rows, columns):
    if not len(rows):
        return 0.
    offsets = np.arange(-9, 10)[:, None]
    look = np.clip(rows[None,:]+offsets, 0, image.shape[0]-1)
    profiles = image[look,columns[None,:]].astype(np.float32)
    contrast = (profiles[:-6]+profiles[1:-5]+profiles[2:-4] - profiles[4:-2]-profiles[5:-1]-profiles[6:])/3
    return float(np.mean(np.maximum(contrast.max(axis=0), 0.)))


def choose_substrate_reference(source, raw, mode, layers):
    """Locate the best physical edge within the first frame's substrate band."""
    gray = normalize_for_save(raw, .5, 99.5, 8)
    guide, guide_mode, _ = segment_bottom_substrate(gray, mode)
    guide_rows, guide_columns = _surface(guide)
    depths, scores = [], []
    best = -1.
    best_image = gray
    best_z = 0.
    for z, intensity in layers:
        check_cancelled()
        mapped = normalize_for_save(intensity, .5, 99.5, 8)
        if len(guide_rows):
            score = _edge_contrast(mapped,guide_rows,guide_columns)
        else:
            layer_mask, _, _ = segment_bottom_substrate(mapped,mode)
            rows,columns = _surface(layer_mask)
            score = _edge_contrast(mapped,rows,columns) * len(columns) / mapped.shape[1]
        depths.append(float(z))
        scores.append(score)
        if score > best or (score == best and abs(z) < abs(best_z)):
            best,best_image,best_z = score,mapped,float(z)
    mask, used_mode, threshold = segment_bottom_substrate(best_image,guide_mode if guide.any() else mode)
    if len(guide_rows):
        # Limit diffraction halos to the vicinity of the physical first-frame surface.
        nearby = scipy_ndimage.maximum_filter(guide, size=(17, 13), mode="nearest")
        mask &= nearby
        if used_mode == "frame" and mask.sum() < .7 * guide.sum():
            band, _, band_threshold = segment_bottom_substrate(best_image, "band")
            band &= nearby
            if band.sum() > mask.sum():
                mask, used_mode, threshold = band, "band", band_threshold
    return SubstrateReference(Path(source).resolve(),mask,best_image,used_mode,threshold,best_z,tuple(depths),tuple(scores))


def _substrate_reconstructor(raw, config, background, dark):
    from .off_axis import demodulate_off_axis
    from .propagation import AngularSpectrumReconstructor

    reconstructor = AngularSpectrumReconstructor(
        raw.shape, replace(config, output_quantity="intensity", padding_factor=max(2, config.padding_factor))
    )
    if config.hologram_mode == "off_axis":
        field, _ = demodulate_off_axis(raw,config,background=background,dark=dark,workers=reconstructor.fft_workers)
        reconstructor.prepare_field(field)
    else:
        # Preserve the stationary substrate contrast on the original shot.
        reconstructor.prepare(correct_background(raw,None,mode="none",dark=dark))
    return reconstructor


def build_substrate_reference(source, config, *, background=None, dark=None):
    raw = load_grayscale(source)
    reconstructor = _substrate_reconstructor(raw, config, background, dark)
    direction = 1 if config.z_step_mm > 0 else -1
    step = max(2.,abs(config.z_step_mm))
    depths = np.arange(config.z_start_mm,config.z_end_mm,direction*step)
    depths = np.append(depths,config.z_end_mm)
    valid = np.abs(depths) >= config.auto_select_min_abs_z_mm
    if config.autofocus_half_space == "positive":
        valid &= depths > 0
    elif config.autofocus_half_space == "negative":
        valid &= depths < 0
    if np.any(valid):
        depths = depths[valid]
    reference = choose_substrate_reference(source,raw,config.substrate_mask_mode,
                                           zip(depths,reconstructor.propagate_layers(depths),strict=True))
    return replace(reference, propagation_config=config)


def follow_substrate_gray(reference, gray):
    """Update the footprint using comparable grayscale at the reference BEST plane."""
    if gray.shape != reference.mask.shape:
        raise ValueError("首帧基底参考与待处理全息图尺寸不一致")
    if not reference.mask.any():
        return reference.mask
    height,width = gray.shape
    top = height-height//4
    prior = reference.mask[top:]
    ref_gray = reference.image[top:]
    now = gray[top:]
    reach = scipy_ndimage.maximum_filter(prior,size=(2*max(3,height//32)+1,2*max(3,width//50)+1))
    core = scipy_ndimage.binary_erosion(prior,iterations=3,border_value=1)
    exterior = ~reach
    if core.sum()<30 or exterior.sum()<30:
        return reference.mask
    ref_light = np.percentile(ref_gray[exterior],70)
    now_light = np.percentile(now[exterior],70)
    # Normalize modest exposure changes against the nearby bright background.
    gain = float(np.clip(ref_light / max(now_light, 1.), .72, 1.30))
    x = np.arange(width)
    slopes, footprint = _surface(reference.mask)
    if len(footprint):
        edge = np.interp(x,footprint,slopes).astype(int)
        band = np.clip(edge[None,:] - np.arange(18,54)[:,None],0,height-1)
        local_ref = np.percentile(reference.image[band,x[None,:]],65,axis=0)
        local_now = np.percentile(gray[band,x[None,:]],65,axis=0)
        local_gain = np.clip(local_ref/np.maximum(local_now,1.),.55,1.42)
        local_gain[local_ref < .45*ref_light] = gain
        local_gain = scipy_ndimage.gaussian_filter1d(local_gain,max(2,width/100))
        gain = .35*gain + .65*local_gain
    comparable = now.astype(np.float32)*gain
    dark_upper = float(np.percentile(ref_gray[core], 90))
    tolerance = max(10., min(24., .20*(ref_light-dark_upper)))
    limit = min(reference.threshold+8., dark_upper+tolerance)
    allowed = np.where(prior,limit,min(limit,dark_upper+.75*tolerance))
    dark = _remove_isolated_pixels((comparable<=allowed) & reach)
    labels,count = scipy_ndimage.label(dark)
    anchor = np.bincount(labels[core],minlength=count+1)
    anchor[0] = 0
    chosen = anchor>=max(8,.015*core.sum())
    if anchor[chosen].sum() < .23 * core.sum():
        return reference.mask
    body = scipy_ndimage.binary_fill_holes(chosen[labels]) & reach
    mask = np.zeros_like(reference.mask)
    mask[top:] = _limit_side_spread(body)
    return mask


def tracked_substrate_mask(reference, source, raw=None, *, background=None, dark=None):
    """Read the current frame at the same propagation depth as the first-frame mask."""
    if Path(source).resolve()==reference.source or not reference.mask.any():
        return reference.mask
    if reference.propagation_config is None:
        return reference.mask
    raw = load_grayscale(source) if raw is None else raw
    reconstructor = _substrate_reconstructor(raw, reference.propagation_config, background, dark)
    intensity = np.square(np.abs(reconstructor.propagate_field(reference.best_z_mm)))
    return follow_substrate_gray(reference, normalize_for_save(intensity,.5,99.5,8))


def build_substrate_references(sources, config, *, background=None, dark=None):
    references = {}
    if config.substrate_mask_mode != "off":
        for source in sources:
            path = Path(source).resolve()
            key = sequence_key(path)
            if key not in references:
                references[key] = build_substrate_reference(first_sequence_frame(path), config,
                                                           background=background, dark=dark)
    return references

