"""Review temporal event candidates against an independent pre-event hologram."""

from itertools import product

import numpy as np
import torch

from hybrid_event_modes import MAX_DISTANCE_MM, MIN_PARENT_UM, NEAR_EVENTS
from large_particle_depth import DIAMETERS, RADII, comparison_vectors, profile_samples, templates


MODEL_DEPTHS = np.arange(121, dtype=np.float32)
SEARCH_OFFSETS = np.array(list(product(range(-24, 25, 12), repeat=2)), dtype=np.float32)
SHAPE_MIN, DETAIL_MIN, SCORE_TOLERANCE = .45, .25, .04
MIN_RESIDUAL_RMS_DN = .65

REVIEW_FIELDS = (
    "physics_status", "parent_frame_index", "parent_x_px", "parent_row_px_from_top",
    "parent_depth_abs_mm", "parent_template_diameter_um", "shape_correlation", "detail_correlation",
    "support_depth_min_mm", "support_depth_max_mm", "support_diameter_min_um", "support_diameter_max_um",
)


def review_status(depth_min, depth_max, diameter_min, diameter_max, minimum_um):
    if depth_min > MAX_DISTANCE_MM:
        return "outside_depth"
    if diameter_max < minimum_um:
        return "below_diameter"
    if depth_max > MAX_DISTANCE_MM:
        return "ambiguous_depth"
    if diameter_min < minimum_um:
        return "ambiguous_diameter"
    return "eligible"


class NearEventReview:
    def __init__(self, group, pitch_um, device):
        self.group = group
        self.pitch_um = pitch_um
        self.device = device
        self.minimum_um = MIN_PARENT_UM[group]
        self.libraries = None

    def metadata(self):
        return dict(module=NEAR_EVENTS, distance_limit_mm=MAX_DISTANCE_MM, minimum_parent_um=self.minimum_um,
                    template_distance_mm=[0, 120], template_diameter_um=[float(DIAMETERS[0]), float(DIAMETERS[-1])],
                    wavelength_nm=532, depth_step_mm=1, diameter_step_um=5, position_search_extent_px=26,
                    amplitude_shape_min=SHAPE_MIN, fringe_detail_min=DETAIL_MIN, score_tolerance=SCORE_TOLERANCE,
                    minimum_weighted_residual_rms_dn=MIN_RESIDUAL_RMS_DN,
                    support_type="template score tolerance, not a statistical interval",
                    depth_coordinate="unsigned pre-event object-space template distance relative to nominal reference",
                    diameter_coordinate="pre-event circular opaque-disk template, not a calibrated contour diameter",
                    input="single preceding original hologram of each temporal candidate",
                    rule="only all-supported-in-scope fits enter the event overlay")

    @torch.inference_mode()
    def inspect(self, gray, point, mask, parent_frame):
        h, w = gray.shape
        centers = np.asarray([point["x"], point["y"]], dtype=np.float32) + SEARCH_OFFSETS
        radius_px = float(RADII[-1]) * 1000 / self.pitch_um + 3
        usable = ((centers >= radius_px) & (centers <= [w - 1 - radius_px, h - 1 - radius_px])).all(1)
        centers = centers[usable]
        result = dict(parent_frame_index=parent_frame, physics_status="no_visible_roi")
        if not len(centers):
            return result

        if self.libraries is None:
            profiles = templates(self.group, self.device, pitch_um=self.pitch_um, depths_mm=MODEL_DEPTHS)
            profiles = profiles.flatten(0, 1)
            self.libraries = tuple(comparison_vectors(profiles, mode, self.device).T.contiguous()
                                   for mode in ("shape", "detail"))
        profiles, offsets = profile_samples(gray, centers, self.group, self.device, pitch_um=self.pitch_um)
        locations = (torch.as_tensor(centers, device=self.device)[:, None] + offsets).flatten(0, 1)
        if mask is not None:
            pixels = locations.round().long().cpu().numpy()
            inside = torch.as_tensor(~mask[pixels[:, 1], pixels[:, 0]], device=self.device)
            if not inside.any():
                return result
            locations = locations[inside]
            profiles = profiles.flatten(0, 1)[inside]
        else:
            profiles = profiles.flatten(0, 1)

        radii = torch.as_tensor(RADII, device=self.device)
        weight = (radii + .04).sqrt() * torch.exp(-(radii / .61).pow(4))
        design = torch.stack((torch.ones_like(radii), radii.square()), dim=1)
        basis = torch.linalg.qr(design * weight[:, None], mode="reduced").Q
        residual = profiles * weight
        residual = residual - (residual @ basis) @ basis.T
        signal = residual.norm(dim=-1) / weight.norm()
        shape, detail = (comparison_vectors(profiles, mode, self.device) @ library
                         for mode, library in zip(("shape", "detail"), self.libraries, strict=True))
        scores = .5 * (shape + detail)
        valid = (shape >= SHAPE_MIN) & (detail >= DETAIL_MIN) & (signal[:, None] >= MIN_RESIDUAL_RMS_DN)
        if not valid.any():
            return dict(result, physics_status="insufficient_pattern")
        scores.masked_fill_(~valid, -torch.inf)
        center, template = divmod(int(scores.argmax()), scores.shape[1])
        support = (scores.amax(dim=0) >= scores[center, template] - SCORE_TOLERANCE).nonzero().flatten()
        support_z, support_d = (part.cpu().numpy() for part in (support // len(DIAMETERS), support % len(DIAMETERS)))
        z_min, z_max = float(MODEL_DEPTHS[support_z.min()]), float(MODEL_DEPTHS[support_z.max()])
        d_min, d_max = float(DIAMETERS[support_d.min()]), float(DIAMETERS[support_d.max()])
        z, diameter = divmod(template, len(DIAMETERS))
        x, y = locations[center].tolist()
        return dict(result, physics_status=review_status(z_min, z_max, d_min, d_max, self.minimum_um),
                    parent_x_px=x, parent_row_px_from_top=y, parent_depth_abs_mm=float(MODEL_DEPTHS[z]),
                    parent_template_diameter_um=float(DIAMETERS[diameter]),
                    shape_correlation=float(shape[center, template]), detail_correlation=float(detail[center, template]),
                    support_depth_min_mm=z_min, support_depth_max_mm=z_max,
                    support_diameter_min_um=d_min, support_diameter_max_um=d_max)
