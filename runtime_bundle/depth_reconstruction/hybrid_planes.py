"""Save same-depth amplitude and phase using the common complex propagator."""

from dataclasses import replace
from math import isfinite

import numpy as np

from holography_core import AngularSpectrumReconstructor, ReconstructionConfig, load_grayscale
from holography_core.images import correct_background
from holography_core.output import map_png, save_image
from holography_core.phase_data import save_phase_bundle, unwrap_phase_bundle
from pod_attention_worker import write_json


def plane_options(options):
    if options is None:
        return None
    direction = options.get("direction", 1)
    depths = tuple(dict.fromkeys(float(z) for z in options.get("depths_mm", ())))
    unwrap = bool(options.get("unwrap", False))
    if direction not in (-1, 1) or any(not isfinite(z) for z in depths):
        raise ValueError("传播方向须为 +1 或 −1，固定深度须为有限数。")
    return dict(direction=direction, depths_mm=depths, unwrap=unwrap,
                particle_reference=bool(options.get("particle_reference", True)))


def export_planes(folder, image, records, options, check_stop, *, magnification, reconstructor=None, board_z_mm=None):
    all_depths = sorted(row["reconstruction_z_mm"] for row in records
                        if row.get("contour_valid", row["measurement_valid"]) and row["refinement_applied"])
    # Prefer the measured particle depth supported by the most sized neighbors.
    # The nearest depth to the median breaks ties.
    representative = None
    if board_z_mm is not None and options["particle_reference"]:
        representative = board_z_mm * options["direction"]
    elif all_depths and options["particle_reference"]:
        values = np.asarray(all_depths)
        support = np.searchsorted(values, values + .05, side="right") - np.searchsorted(values, values - .05)
        candidates = values[support == support.max()]
        representative = float(candidates[np.abs(candidates - np.median(values)).argmin()]) * options["direction"]
    plans = []
    if representative is not None:
        plans.append(("particle_reference", representative))
    plans.extend((f"fixed_{i:03d}", depth) for i, depth in enumerate(options["depths_mm"], 1))
    if not plans:
        return {"files": [], "reference_z_mm": None}

    config = ReconstructionConfig(
        camera_pixel_size_um=20, optical_magnification=magnification,
        correction_mode="none",
        background_strength=0, compute_backend="cpu", padding_factor=2,
        output_quantity="phase", phase_unwrap_scope="off", scale_bar_enabled=False,
    )
    if reconstructor is None:
        raw = load_grayscale(image)
        data = correct_background(raw, None, mode="none", strength=0)
        reconstructor = AngularSpectrumReconstructor(data.shape, config)
        reconstructor.prepare(data)
    root = folder / "scientific_phase"
    files = []
    for name, depth in plans:
        check_stop()
        plane = reconstructor.propagate_field(depth)
        directory = root / name
        save_phase_bundle(directory, plane, depth, config, source_path=str(image),
                          preview_path=directory / "phase.png")
        save_image(directory / "amplitude.png", map_png(np.abs(plane), config))
        if options["unwrap"]:
            unwrap_phase_bundle(directory, replace(config, phase_unwrap_scope="all"), backend="cpu",
                                progress=lambda *_: check_stop())
        files.append(dict(z_mm=depth, role=name, directory=f"scientific_phase/{name}",
                          amplitude=f"{name}/amplitude.npy", wrapped_phase=f"{name}/wrapped_phase_rad.npy",
                          mask=f"{name}/valid_mask.npy"))
    definition = ("planar board consensus" if board_z_mm is not None else
                  "accepted measured particle depth with most accepted sized neighbors within 0.05 mm; tie closest to median")
    write_json(root / "manifest.json", dict(layers=files, particle_reference_definition=definition,
               particle_reference_z_mm=representative))
    return {"files": files, "reference_z_mm": representative}
