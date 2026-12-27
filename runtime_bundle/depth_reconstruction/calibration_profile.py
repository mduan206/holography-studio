"""Select the Hybrid optical geometry and apply board calibration fits."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
from statistics import median

import numpy as np
from workbench_paths import PROC_DATA


CALIBRATION_COLUMNS = (
    "calibration_requested", "calibration_status", "calibrated_z_mm", "calibrated_x_um", "calibrated_y_um",
    "calibrated_equivalent_diameter_um", "calibration_magnification",
)
CALIBRATION_ROOT = PROC_DATA / "标定结果文件夹"
OPTICAL_GROUPS = ("CF2", "CF3", "CF4", "CF5")
CAMERA_PIXEL_UM = 20.
WAVELENGTH_NM = 532.


@dataclass(frozen=True)
class HybridOptics:
    magnification: float
    magnification_source: str
    profile_path: Path | None
    profile: dict | None

    @property
    def pitch_um(self):
        return CAMERA_PIXEL_UM / self.magnification


def calibration_covers_magnification(optics):
    if optics.profile is None or optics.magnification_source != "manual":
        return True
    scales = [optics.profile["geometry"]["nominal_magnification"],
              *(row["magnification"] for row in optics.profile["magnification_knots"])]
    return min(scales) * .995 <= optics.magnification <= max(scales) * 1.005


def resolve_hybrid_optics(group, magnification=None, calibration=None, *, direction=1):
    if group not in OPTICAL_GROUPS:
        raise ValueError("请选择 CF2、CF3、CF4 或 CF5 光学组。")
    if magnification not in (None, ""):
        magnification = float(magnification)
        if not math.isfinite(magnification) or magnification <= 0:
            raise ValueError("放大倍率须为有限正数。")
    else:
        magnification = None
    constraints = dict(optics=group, direction=direction, camera_pixel_um=CAMERA_PIXEL_UM,
                       wavelength_nm=WAVELENGTH_NM)
    profile_path, profile = None, None
    if calibration:
        profile_path = Path(calibration).expanduser().resolve()
        profile = load_profile(profile_path, **constraints)
    else:
        def run_index(path):
            number = path.parent.name.removeprefix("run_")
            return int(number) if number.isdecimal() else -1

        paths = sorted((CALIBRATION_ROOT / group).glob("run_*/lens_calibration.json"),
                       key=run_index, reverse=True)
        for path in paths:
            try:
                profile = load_profile(path, **constraints)
            except (OSError, ValueError, KeyError, TypeError):
                continue
            profile_path = path.resolve()
            break
    if magnification is not None:
        return HybridOptics(magnification, "manual", profile_path, profile)
    if profile is None:
        raise ValueError(f"未找到 {group} 当前传播方向的标定。请填写放大倍率或选择标定文件。")
    measured = median(row["magnification"] for row in profile["magnification_knots"])
    return HybridOptics(measured, "calibration_median", profile_path, profile)


def load_profile(path, *, optics=None, magnification=None, direction=None, camera_pixel_um=None, wavelength_nm=None):
    profile = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if profile.get("schema") != "hybrid_board_calibration_v1" or not profile.get("depth_fits") or not profile.get("size_fit"):
        raise ValueError("标定文件缺少可用的深度或粒径回归。")
    geometry = profile["geometry"]
    knots = profile["magnification_knots"]
    depths = profile["depth_fits"]
    size = profile["size_fit"]
    if (not math.isfinite(geometry["nominal_magnification"]) or geometry["nominal_magnification"] <= 0
            or len(knots) < 3 or len({row["stage_z_mm"] for row in knots}) != len(knots)
            or any(not math.isfinite(row["stage_z_mm"]) or not math.isfinite(row["magnification"])
                   or row["magnification"] <= 0 for row in knots)
            or any(not all(math.isfinite(row[key]) for key in ("nominal_um", "x_min", "x_max", "slope", "intercept"))
                   or row["x_min"] >= row["x_max"] for row in depths)
            or not all(math.isfinite(size[key]) for key in ("slope", "intercept", "support_min", "support_max"))
            or size["slope"] <= 0 or not 0 < size["support_min"] < size["support_max"]):
        raise ValueError("标定文件中的倍率、深度或粒径系数无效。")
    profile["magnification_knots"] = sorted(knots, key=lambda row: row["stage_z_mm"])
    profile["depth_fits"] = sorted(depths, key=lambda row: row["nominal_um"])
    conflicts = (
        optics is not None and profile["lens"].casefold() != optics.casefold(),
        magnification is not None and not math.isclose(geometry["nominal_magnification"], magnification),
        direction is not None and geometry["propagation_side"] != direction,
        camera_pixel_um is not None and not math.isclose(geometry["camera_pixel_um"], camera_pixel_um),
        wavelength_nm is not None and not math.isclose(geometry["wavelength_nm"], wavelength_nm),
    )
    if any(conflicts):
        raise ValueError("镜头标定与本次光学组、名义倍率、波长、相机像元或参考面侧别不一致。")
    if optics is not None and profile.get("depth_source") != "hybrid_inline_board_propagation":
        raise ValueError("请使用原图重新生成的 Hybrid 标定。旧重建表回算可供论文对照或 MATLAB 离线使用。")
    return profile


def calibrated_particle(profile, raw_z, diameter_px, x_px, y_px, *, reconstruction_magnification=None):
    """Return calibrated fields, with no Z or size extrapolation beyond measured supports."""
    if not all(math.isfinite(value) for value in (raw_z, diameter_px, x_px, y_px)) or diameter_px <= 0:
        return {"calibration_status": "missing_measurement"}
    geometry = profile["geometry"]
    size_fit = profile["size_fit"]
    knots = profile["magnification_knots"]
    z_nodes = [row["stage_z_mm"] for row in knots]
    magnifications = [row["magnification"] for row in knots]
    camera_pitch = geometry["camera_pixel_um"]
    raw_z = abs(raw_z)
    if reconstruction_magnification is not None:
        # Equal sampled diffraction phase in the paraxial limit has z / pitch**2 constant.
        raw_z *= (reconstruction_magnification / geometry["nominal_magnification"]) ** 2
    fits = [fit for fit in profile["depth_fits"] if fit["x_min"] <= raw_z <= fit["x_max"]]
    if not fits:
        return {"calibration_status": "outside_depth_range"}
    sizes = [fit["nominal_um"] for fit in fits]
    depth_predictions = [fit["intercept"] + fit["slope"] * raw_z for fit in fits]
    diameter = diameter_px * camera_pitch / np.median(magnifications)
    for _ in range(5):
        z = float(np.interp(diameter, sizes, depth_predictions))
        mag = float(np.interp(z, z_nodes, magnifications))
        corrected = diameter_px * camera_pitch / mag
        diameter = size_fit["intercept"] + size_fit["slope"] * corrected
    if not z_nodes[0] <= z <= z_nodes[-1]:
        return {"calibration_status": "outside_stage_range"}
    low, high = size_fit["support_min"], size_fit["support_max"]
    if diameter <= 0 or not low <= corrected <= high:
        return {"calibration_status": "outside_size_range"}
    return dict(calibration_status="calibrated" if sizes[0] <= diameter <= sizes[-1] else "calibrated_nearest_depth_size",
                calibrated_z_mm=z, calibrated_x_um=x_px * camera_pitch / mag, calibrated_y_um=y_px * camera_pitch / mag,
                calibrated_equivalent_diameter_um=float(diameter), calibration_magnification=mag)
