"""Compute focus evidence from independently propagated sample and reference fields."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from pathlib import Path
from shutil import disk_usage
from tempfile import TemporaryDirectory

from .backend import _array_module, _as_host, cp, np
from .cancellation import check_cancelled
from .config import ReconstructionConfig
from .focus import _focus_image
from .images import build_background, correct_background, find_images, load_grayscale
from .off_axis import demodulate_off_axis
from .vibration import VibrationModel, load_vibration_model


@dataclass
class CombustionMean:
    """Reuse the exact mean of reconstructed magnitudes/intensities at each sampled z."""

    paths: tuple[Path, ...]
    cache: TemporaryDirectory | None = field(default=None, init=False)
    spectra: Path | None = field(default=None, init=False)
    geometry: tuple | None = field(default=None, init=False)

    def prepare(self, reconstructor, background, dark, off_axis_metadata):
        cfg = reconstructor.config
        geometry = (reconstructor.original_shape, reconstructor.padded_shape, cfg.wavelength_m,
                    cfg.pixel_size_m, cfg.angular_spectrum_bandlimit, cfg.apodization_alpha,
                    cfg.hologram_mode, cfg.off_axis_sideband, cfg.off_axis_carrier_xy,
                    cfg.off_axis_radius_cpp, cfg.off_axis_edge_pad_px, cfg.focus_quantity,
                    cfg.correction_mode, cfg.background_strength, cfg.background_blur_px,
                    id(background), id(dark))
        if self.spectra is not None:
            if self.geometry != geometry:
                raise ValueError("同一次燃烧序列平均必须使用相同的光学参数及相机预处理。")
            return
        xp = cp if reconstructor.use_gpu else np
        self.cache = TemporaryDirectory(prefix="depth_combustion_mean_")
        path = Path(self.cache.name) / "spectra.npy"
        required = len(self.paths) * int(np.prod(reconstructor.padded_shape)) * np.dtype(np.complex64).itemsize
        if required > disk_usage(path.parent).free:
            raise OSError(f"燃烧序列频谱临时缓存需要约 {required / 1024**3:.2f} GiB。"
                          f"请检查临时目录所在磁盘的可用空间：{path.parent.parent}")
        spectra = np.lib.format.open_memmap(path, mode="w+", dtype=np.complex64,
                                             shape=(len(self.paths), *reconstructor.padded_shape))
        try:
            for index, name in enumerate(self.paths):
                check_cancelled()
                frame = load_grayscale(name)
                if frame.shape != reconstructor.original_shape:
                    raise ValueError(f"燃烧参考帧 {name.name} 的尺寸与目标图不一致。")
                spectra[index] = _as_host(_reference_spectrum(reconstructor, xp.asarray(frame), background,
                                                             dark, off_axis_metadata))
            spectra.flush()
        finally:
            del spectra
        self.spectra = path
        self.geometry = geometry

    def at_depth(self, reconstructor, depth, quantity, transfer):
        xp = cp if reconstructor.use_gpu else np
        path = Path(self.cache.name) / f"mean_{depth:.12f}.npy"
        if not path.is_file():
            if transfer is None:
                transfer = reconstructor._transfer(depth)
            total = xp.zeros(reconstructor.original_shape, dtype=xp.float64)
            spectra = np.lib.format.open_memmap(self.spectra, mode="r")
            for index in range(len(self.paths)):
                check_cancelled()
                wave = reconstructor.propagate_field_device(depth, input_spectrum=xp.asarray(spectra[index]),
                                                           transfer=transfer)
                total += _focus_image(wave, quantity)
                del wave
            del spectra
            plane = (total / len(self.paths)).astype(xp.float32)
            np.save(path, _as_host(plane), allow_pickle=False)
            return plane
        return xp.asarray(np.load(path, allow_pickle=False))


def _reference_spectrum(reconstructor, frame, background, dark, off_axis_metadata):
    cfg = reconstructor.config
    if cfg.hologram_mode == "off_axis":
        field, reference = demodulate_off_axis(frame, cfg, background=background, dark=dark,
                                              workers=reconstructor.fft_workers)
        delta = ((np.asarray(reference["carrier_xy_cpp"]) - off_axis_metadata["carrier_xy_cpp"])
                 * np.asarray(frame.shape[::-1]))
        if np.linalg.norm(delta) > 2:
            raise ValueError("燃烧参考帧与目标的载波相差超过两个 FFT 频谱像素。")
        return reconstructor.field_spectrum(field)
    intensity = correct_background(frame, background, mode=cfg.correction_mode,
                                   strength=cfg.background_strength, background_blur_px=cfg.background_blur_px,
                                   dark=dark)
    return reconstructor.intensity_spectrum(intensity)


@dataclass
class ResidualReferences:
    """Shared combustion frames and optional synchronized model predictions."""

    config: ReconstructionConfig
    temporal: CombustionMean | None
    static: np.ndarray | None
    source_sha256: str | None
    models: tuple[tuple[VibrationModel, Path, float], ...]

    def backgrounds_for(self, source, shape):
        if self.static is not None and self.static.shape != shape:
            raise ValueError(f"燃烧参考帧尺寸 {self.static.shape} 与输入图尺寸 {shape} 不一致。")
        max_weight = max([self.config.residual_static_weight, *(weight for _, _, weight in self.models)])
        denominator = sum(weight / max_weight for _, _, weight in self.models)
        mean_weight = self.config.residual_static_weight / max_weight
        denominator += mean_weight
        for model, path, raw_weight in self.models:
            check_cancelled()
            if model.shape != shape:
                raise ValueError(f"残差模型 {path.name} 尺寸 {model.shape} 与输入图尺寸 {shape} 不一致。")
            weight = (raw_weight / max_weight) / denominator
            index = model.index_for(source, self.config.residual_target_first_frame)
            x, y, w, h = model.roi
            roi = np.s_[y:y+h, x:x+w]
            estimate = model.background(index)
            if self.static is not None and (estimate.shape != shape or model.powder_excluded is not None):
                filled = self.static.copy()
                filled[roi] += model.taper * (estimate - filled[roi])
                estimate = filled
            yield estimate, {"method": model.method, "path": str(path), "sha256": model.sha256,
                             "weight": weight, "frame_index": index, "roi_xywh": list(model.roi),
                             "band_hz": model.metadata["band_hz"],
                             "active_components": list(model.active_components)}

    @property
    def temporal_weight(self):
        if self.temporal is None:
            return 0.0
        weight = self.config.residual_static_weight
        largest = max([weight, *(w for _, _, w in self.models)])
        return (weight / largest) / (weight / largest + sum(w / largest for _, _, w in self.models))

    @property
    def identity(self):
        return {"combustion_sources_sha256": self.source_sha256,
                "models_sha256": [model.sha256 for model, _, _ in self.models]}


def load_residual_references(config, sources=()):
    if not config.residual_focus:
        return None
    config.validate()
    paths = tuple(dict.fromkeys(Path(p).resolve() for p in
                  (find_images(config.residual_static_path) if config.residual_static_path else sources)))
    if (config.residual_static_weight > 0 or config.residual_static_path) and len(paths) < 2:
        raise ValueError("燃烧序列平均需要至少两张燃烧时原图。请选燃烧序列目录，或批量输入同一燃烧段。")
    models = []
    static = None
    for method, filename, weight in (
        ("pod", config.residual_pod_path, config.residual_pod_weight),
        ("fastica", config.residual_fastica_path, config.residual_fastica_weight),
    ):
        if not filename or not weight:
            continue
        if config.hologram_mode == "off_axis":
            raise ValueError("离轴残差使用燃烧序列的逐层时间平均。相机灰度模态模型适用于同轴模式。")
        path = Path(filename).resolve()
        model = load_vibration_model(path, allow_reconstruction=True)
        if model.reconstruction:
            raise ValueError(f"{path.name} 只对应已导出的一个重建深度。逐层残差需要原始相机灰度训练的模型。")
        if model.method != method:
            raise ValueError(f"{path.name} 的方法是 {model.method}，请选择 {method} 模型。")
        full_frame = model.roi == (0, 0, model.shape[1], model.shape[0])
        if static is None and (not full_frame or model.powder_excluded is not None):
            if len(paths) < 2:
                raise ValueError(f"{path.name} 仅覆盖局部 ROI 或有掩膜。请选择燃烧序列补足未覆盖区域。")
            static = build_background(paths, method="mean")
        for source in sources:
            model.index_for(source, config.residual_target_first_frame)
        models.append((model, path, weight))
    identity = hashlib.sha256()
    for path in paths:
        info = path.stat()
        identity.update(f"{path}\0{info.st_size}\0{info.st_mtime_ns}\n".encode())
    digest = identity.hexdigest() if config.residual_static_weight > 0 or static is not None else None
    temporal = CombustionMean(paths) if config.residual_static_weight > 0 else None
    return ResidualReferences(config, temporal, static, digest, tuple(models))


class ResidualFocus:
    def __init__(self, reconstructor, references, source, background, dark, off_axis_metadata):
        self.reconstructor = reconstructor
        self.config = reconstructor.config
        xp = cp if reconstructor.use_gpu else np
        self.temporal = references.temporal
        self.mean_weight = references.temporal_weight
        self.spectra = []
        contributions = []
        if self.temporal is not None:
            self.temporal.prepare(reconstructor, background, dark, off_axis_metadata)
            contributions.append({"method": "combustion_temporal_mean_after_propagation",
                                  "weight": self.mean_weight, "frame_count": len(self.temporal.paths)})
        for frame, info in references.backgrounds_for(source, reconstructor.original_shape):
            spectrum = _reference_spectrum(reconstructor, xp.asarray(frame), background, dark, off_axis_metadata)
            self.spectra.append((spectrum, info["weight"]))
            contributions.append(info)
        self.metadata = {
            "quantity": self.config.focus_quantity,
            "background_domain": "reconstructed_combustion_sequence_at_each_depth",
            "subtraction": "target_minus_weighted_same_depth_reference",
            "combustion_sequence_path": self.config.residual_static_path or None,
            "combustion_reference_frame_count": len(self.temporal.paths) if self.temporal else 0,
            "combustion_reference_first_frame": str(self.temporal.paths[0]) if self.temporal else None,
            "combustion_reference_last_frame": str(self.temporal.paths[-1]) if self.temporal else None,
            "reference_identity": references.identity,
            "contributions": contributions,
            "noise_floor": self.config.residual_floor,
            "detection_polarity": self.config.residual_polarity,
            "detection_scale": self.config.residual_scale,
            "tenengrad_threshold": self.config.residual_tenengrad_threshold,
        }

    def signed(self, plane, depth):
        signed = plane.copy()
        transfer = self.reconstructor._transfer(depth) if self.spectra else None
        if self.temporal is not None:
            mean = self.temporal.at_depth(self.reconstructor, float(depth), self.config.focus_quantity, transfer)
            signed -= mean if self.mean_weight == 1.0 else mean * self.mean_weight
            del mean
        for spectrum, weight in self.spectra:
            check_cancelled()
            field = self.reconstructor.propagate_field_device(float(depth), input_spectrum=spectrum, transfer=transfer)
            background = _focus_image(field, self.config.focus_quantity)
            del field
            if weight != 1.0:
                background *= weight
            signed -= background
        return signed

    def detection_image(self, signed):
        xp = _array_module(signed)
        if self.config.residual_polarity == "dark":
            signed = -signed
        elif self.config.residual_polarity == "both":
            signed = xp.abs(signed)
        contrast = xp.maximum(signed - self.config.residual_floor, 0)
        # Encode the chosen polarity as dark contrast on a consistent scale at every z.
        return 1.0 / (1.0 + contrast / self.config.residual_scale)

    def focus_planes(self, planes, depths):
        out = _array_module(planes).empty_like(planes)
        for i, depth in enumerate(depths):
            check_cancelled()
            out[i] = self.detection_image(self.signed(planes[i], depth))
        return out

