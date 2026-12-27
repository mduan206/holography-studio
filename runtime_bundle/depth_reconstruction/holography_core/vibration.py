"""Phase-preserving, synchronized background vibration model in camera counts."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.optimize import least_squares, lsq_linear
from scipy.signal import find_peaks


CAMERA_VIBRATION_SCHEMA = "holography.vibration_background.v1"
RECONSTRUCTION_VIBRATION_SCHEMA = "holography.reconstruction_vibration.v1"


def frame_number(path, *, reconstruction=False):
    path = Path(path)
    frame_name = path.parent.name if reconstruction else path.stem
    match = re.search(r"(\d+)$", frame_name)
    if match is None:
        label = "重建帧子文件夹名" if reconstruction else "文件名"
        raise ValueError(f"{label}须以实际帧号结尾：{path}")
    return int(match.group(1))


def _capture_key(path):
    return path.parent, re.sub(r"\d+$","",path.stem).casefold(), path.suffix.casefold()


def _source_index(sources, first, source, target_first, forecast_end=None):
    source = Path(source).resolve()
    start = first if target_first is None else target_first
    index = frame_number(source) - start
    last_index = len(sources)-1 if forecast_end is None else forecast_end-first
    if not 0 <= index <= last_index:
        raise ValueError(
            f"目标帧 {source.name} 超出振动模型覆盖范围。\n"
            f"模型源帧：{sources[0].name} 至 {sources[-1].name}。\n"
            f"当前允许的目标帧号：{start}–{start+last_index}。\n"
            "请选择范围内的图像，或以含目标帧的连续背景序列重新建模。"
        )
    if target_first is None:
        matches = (source == sources[index] if index < len(sources)
                   else _capture_key(source) == _capture_key(sources[0]))
        if not matches:
            raise ValueError(f"目标不是模型源序列：{source.name}。另一个同步序列需要显式设置模型首帧对应的目标帧号。")
    return index


def _model_metadata(data, *, allow_reconstruction=False):
    if "metadata" not in data:
        raise ValueError("该 NPZ 缺少振动背景模型元数据。")
    metadata = json.loads(data["metadata"].item())
    schema = metadata.get("schema")
    if schema == RECONSTRUCTION_VIBRATION_SCHEMA and not allow_reconstruction:
        raise ValueError("这是重建图振动模型，请在 FFT/POD 分析器中使用。深度重建需要原始相机灰度模型。")
    if schema not in (CAMERA_VIBRATION_SCHEMA, RECONSTRUCTION_VIBRATION_SCHEMA) or not metadata.get("sources"):
        raise ValueError("无法识别振动背景模型格式。")
    return metadata


def validate_vibration_coverage(path, targets=(), target_first=None, *, details=False):
    """Check alignment without loading the modal arrays."""
    with np.load(path, allow_pickle=False) as data:
        metadata = _model_metadata(data)
    sources = tuple(Path(name) for name in metadata["sources"])
    first = frame_number(sources[0])
    for source in targets:
        _source_index(sources,first,source,target_first,metadata.get("forecast_end_frame"))
    if details:
        return sources[0].name, sources[-1].name, len(sources), metadata.get("forecast_end_frame")
    return sources[0].name, sources[-1].name, len(sources)


def _harmonic_design(frequencies, times):
    phase = 2*np.pi*np.asarray(times)[:,None]*frequencies
    return np.concatenate((np.cos(phase),np.sin(phase)),axis=1)


def _fit_harmonics(coefficients, frequencies, fps, count, low, high):
    """Find dominant peaks by FFT, then fit stationary harmonics off the FFT grid."""
    times = np.arange(coefficients.shape[1])/fps
    data = coefficients.T.astype(np.float64)
    windowed = np.fft.rfft(data*np.hanning(len(times))[:,None],axis=0)
    power = np.sum(abs(windowed)**2,axis=1)
    power[0] = 0
    bins = np.flatnonzero((frequencies > 0) & (frequencies >= low-fps*1e-12)
                          & (frequencies <= high+fps*1e-12))
    candidates = np.intersect1d(bins,find_peaks(power)[0])
    candidates = np.unique(np.r_[candidates,bins[np.argmax(power[bins])]])
    strongest = np.max(power[candidates])
    candidates = candidates[power[candidates] >= .03*strongest]
    selected = np.sort(candidates[np.argsort(power[candidates])[::-1]][:count])
    spacing = fps/len(times)
    initial = frequencies[selected]
    lower = np.maximum(initial-.49*spacing,max(low,fps*1e-10))
    upper = np.minimum(initial+.49*spacing,min(high,fps/2-fps*1e-10))
    initial = np.clip(initial,lower,upper)

    def solve(hz):
        design = _harmonic_design(hz,times)
        offset = design.mean(axis=0)
        centered = design-offset
        weights = np.linalg.lstsq(centered,data,rcond=None)[0]
        return offset,weights,centered@weights

    fitted = least_squares(lambda hz: (solve(hz)[2]-data).ravel(),initial,
                           bounds=(lower,upper),max_nfev=35).x
    offset,weights,_ = solve(fitted)
    return fitted,offset,weights


@dataclass
class VibrationModel:
    metadata: dict
    modes: np.ndarray
    coefficients: np.ndarray
    mean: np.ndarray
    energy: np.ndarray
    sha256: str | None = None
    harmonic_fit: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    powder_excluded: np.ndarray | None = None

    def __post_init__(self):
        self.metadata = dict(self.metadata)
        self.reconstruction = self.metadata.get("schema") == RECONSTRUCTION_VIBRATION_SCHEMA
        self.reconstructed_frames = {
            int(number): Path(path) for number, path in self.metadata["reconstruction"]["files_by_frame"].items()
        } if self.reconstruction else {}
        self.sources = tuple(Path(path) for path in self.metadata["sources"])
        self.fps = float(self.metadata["fps"])
        self.roi = tuple(self.metadata["roi_xywh"])
        self.shape = tuple(self.metadata["shape_yx"])
        count = len(self.sources)
        if count < 4:
            raise ValueError("振动模型至少需要 4 帧。")
        source_numbers = tuple(frame_number(path, reconstruction=self.reconstruction) for path in self.sources)
        self.first = source_numbers[0]
        self.forecast_end = self.metadata.get("forecast_end_frame")
        x, y, w, h = self.roi
        if (not np.isfinite(self.fps) or self.fps <= 0
                or source_numbers != tuple(range(self.first,self.first+count))
                or min(x,y) < 0 or min(w,h) < 1 or y+h > self.shape[0] or x+w > self.shape[1]
                or self.modes.ndim != 3 or self.modes.shape[1:] != (h,w)
                or self.mean.shape != (h,w) or self.coefficients.shape != (len(self.modes),count)
                or self.energy.shape != (count,) or not len(self.modes)
                or not all(np.isfinite(a).all() for a in (self.modes,self.coefficients,self.mean,self.energy))):
            raise ValueError("振动模型的帧号、坐标或数组尺寸无效。")
        if self.forecast_end is not None and (
                type(self.forecast_end) is not int or self.forecast_end < self.first+count-1
                or not 1 <= self.metadata.get("harmonic_count",0) <= min(10,(count-1)//3)):
            raise ValueError("预测末帧或主振动频率数量无效。")
        self.method = self.metadata.get("method", "pod")
        components = self.metadata.get("active_components", list(range(1, len(self.modes) + 1)))
        self.active_components = self._validate_components(components)
        flat_modes = self.modes.reshape(len(self.modes), -1)
        # ICA maps are unit-normalized but can overlap spatially.
        self._mode_gram = flat_modes @ flat_modes.T if self.method == "fastica" else None
        self.frequencies = np.fft.rfftfreq(count, 1/self.fps)
        self.spectrum = np.fft.rfft(self.coefficients, axis=1)
        self.set_band(*self.metadata["band_hz"])
        self.taper = np.ones((h,w), dtype=np.float32)
        # Fade only on boundaries inside the camera field.
        for size, start, end, extent, axis in ((w,x,x+w,self.shape[1],1),(h,y,y+h,self.shape[0],0)):
            width = min(12, size//3)
            if width:
                profile = np.ones(size, dtype=np.float32)
                ramp = np.sin(np.pi * np.arange(width)/(2*width))**2
                if start:
                    profile[:width] = ramp
                if end < extent:
                    profile[-width:] = ramp[::-1]
                self.taper *= profile[None,:] if axis == 1 else profile[:,None]
        if self.powder_excluded is not None:
            self.powder_excluded = np.asarray(self.powder_excluded, dtype=bool)
            if self.powder_excluded.shape != (h, w) or self.powder_excluded.all():
                raise ValueError("振动模型的粉床掩膜尺寸或有效像素无效。")
            self.taper[self.powder_excluded] = 0

    def _validate_components(self, components):
        if (not isinstance(components, (tuple, list)) or not components
                or any(type(number) is not int or not 1 <= number <= len(self.modes) for number in components)
                or len(set(components)) != len(components)):
            raise ValueError(f"分量编号须在 1–{len(self.modes)} 内，至少选一个，编号不能重复。")
        return tuple(sorted(components))

    def set_components(self, components):
        if self.method != "fastica":
            raise ValueError("分量选择适用于 FastICA 模型。")
        components = self._validate_components(components)
        if components != self.active_components:
            self.set_band(*self.metadata["band_hz"], components=components)

    def set_band(self, low, high, *, components=None):
        if not 0 <= low < high <= self.fps/2:
            raise ValueError(f"频带须满足 0 ≤ 下限 < 上限 ≤ {self.fps/2:g} Hz。")
        tolerance = self.fps*1e-12
        selected = (self.frequencies > 0) & (self.frequencies >= low-tolerance) & (self.frequencies <= high+tolerance)
        if not np.any(selected):
            raise ValueError(f"所选频带内没有非零 FFT 频点，频率间隔为 {self.fps/len(self.sources):g} Hz。")
        band = [float(low),float(high)]
        active = np.asarray(self.active_components if components is None else components) - 1
        updated = self.metadata["band_hz"] != band or components is not None
        if self.forecast_end is not None:
            if self.harmonic_fit is None or updated:
                frequencies, offset, fitted = _fit_harmonics(
                    self.coefficients[active],self.frequencies,self.fps,self.metadata["harmonic_count"],low,high)
                weights = np.zeros((len(offset), len(self.modes)), dtype=fitted.dtype)
                weights[:, active] = fitted
                self.harmonic_fit = frequencies, offset, weights
            self.harmonic_frequencies,self.harmonic_offset,self.harmonic_weights = self.harmonic_fit
            design = _harmonic_design(self.harmonic_frequencies,np.arange(len(self.sources))/self.fps)
            self.filtered = ((design-self.harmonic_offset)@self.harmonic_weights).T.astype(np.float32)
            self.metadata["harmonic_frequencies_hz"] = self.harmonic_frequencies.tolist()
        else:
            filtered = np.zeros_like(self.coefficients, dtype=np.float32)
            filtered[active] = np.fft.irfft(self.spectrum[active]*selected, n=len(self.sources), axis=1)
            self.filtered = filtered
        if updated:
            self.metadata.pop("modal_calibration",None)
        if components is not None:
            self.active_components = components
            self.metadata["active_components"] = list(components)
        self.active_bins = self.frequencies[selected]
        self.metadata["band_hz"] = band

    def modeled_rms(self):
        pixels = self.mean.size if self.powder_excluded is None else np.count_nonzero(~self.powder_excluded)
        if self._mode_gram is None:
            sum_squares = np.linalg.norm(self.filtered)**2
        else:
            coefficients = self.filtered.astype(np.float64)
            sum_squares = np.sum((coefficients @ coefficients.T)*self._mode_gram)
        return float(np.sqrt(max(sum_squares, 0.)/(pixels*len(self.sources))))

    def modal_coefficients(self, indices, *, calibrated=True):
        indices = np.asarray(indices,dtype=int)
        if self.forecast_end is None:
            coefficients = np.moveaxis(self.filtered[:,indices],0,-1).copy()
        else:
            design = _harmonic_design(self.harmonic_frequencies,np.atleast_1d(indices)/self.fps)
            coefficients = ((design-self.harmonic_offset)@self.harmonic_weights).astype(np.float32)
            if indices.ndim == 0:
                coefficients = coefficients[0]
        calibration = self.metadata.get("modal_calibration")
        if calibrated and calibration:
            coefficients *= np.asarray(calibration["weights"],dtype=np.float32)
        return coefficients

    def vibration(self, index):
        coefficients = self.modal_coefficients(index)
        return (coefficients @ self.modes.reshape(len(self.modes),-1)).reshape(self.mean.shape)

    def fit_modal_weights(self, frame, index, roi=None):
        """Fit one measured static-only residual using fixed predicted modes."""
        if self.forecast_end is None or frame.shape != self.shape:
            raise ValueError("校准需要预测模型及与模型同尺寸的同帧原图。")
        mx,my,mw,mh = self.roi
        x,y,w,h = self.roi if roi is None else roi
        if w < 1 or h < 1 or x < mx or y < my or x+w > mx+mw or y+h > my+mh:
            raise ValueError("拟合 ROI 必须位于模型 ROI 内，坐标使用原图像素。")
        region = np.s_[y-my:y-my+h,x-mx:x-mx+w]
        target = frame[y:y+h,x:x+w]-self.mean[region]
        mask = (self.taper[region] > .99) & np.isfinite(target)
        coefficients = self.modal_coefficients(index,calibrated=False)
        modal_rms = np.sqrt(np.mean(self.filtered**2,axis=1))
        active = np.abs(coefficients) > np.maximum(.15*modal_rms,1e-6)
        if not active.any() or mask.sum() <= active.sum():
            raise ValueError("当前帧可辨振动分量或有效像素不足，请选择另一背景帧或更大的 ROI。")
        basis = self.modes[(slice(None),)+region][:,mask].astype(np.float64)
        target = target[mask].astype(np.float64)
        design = (basis[active]*coefficients[active,None]).T
        gram = design.T@design
        eigenvalues,vectors = np.linalg.eigh(gram)
        if eigenvalues[-1] <= 0 or eigenvalues[0] < 1e-8*eigenvalues[-1]:
            raise ValueError("这些模态在所选帧或 ROI 内难以区分，请换一帧或扩大 ROI。")
        weights = np.ones(len(coefficients))
        before = coefficients@basis
        inactive = coefficients[~active]@basis[~active]
        singular = np.sqrt(eigenvalues)
        reduced = singular[:,None]*vectors.T
        observations = (vectors.T@(design.T@(target-inactive)))/singular
        result = lsq_linear(reduced,observations,bounds=(0.,3.),method="bvls")
        if not result.success:
            raise ValueError(f"模态权重拟合失败：{result.message}")
        weights[active] = result.x
        after = (coefficients*weights)@basis
        calibration = {
            "frame":self.first+index,"roi_xywh":[x,y,w,h],"weights":weights.tolist(),
            "identifiable_modes":(np.flatnonzero(active)+1).tolist(),"weight_bounds":[0.,3.],
            "static_rms":float(np.sqrt(np.mean(target**2))),
            "forecast_rms":float(np.sqrt(np.mean((target-before)**2))),
            "calibrated_rms":float(np.sqrt(np.mean((target-after)**2))),
        }
        self.metadata["modal_calibration"] = calibration
        return calibration

    def background(self,index):
        return self.mean+self.vibration(index)

    def index_for(self, source, target_first=None):
        if self.reconstruction:
            source = Path(source).resolve()
            number = frame_number(source, reconstruction=True)
            last = self.forecast_end if self.forecast_end is not None else self.first + len(self.sources) - 1
            if (target_first is not None or self.reconstructed_frames.get(number) != source
                    or not self.first <= number <= last):
                raise ValueError(f"该帧未纳入重建图振动模型的对照范围：{source}")
            return number - self.first
        return _source_index(self.sources,self.first,source,target_first,self.forecast_end)

    def subtract(self, frame, index):
        if frame.shape != self.shape:
            raise ValueError(f"目标图片尺寸 {frame.shape} 与振动模型 {self.shape} 不一致。")
        x,y,w,h = self.roi
        result = frame.astype(np.float32, copy=True)
        background = self.vibration(index) if self.forecast_end is None else self.background(index)
        result[y:y+h,x:x+w] -= background*self.taper
        return result

    def provenance(self):
        info = {"model_sha256":self.sha256, "band_hz":self.metadata["band_hz"], "fps":self.fps,
                "roi_xywh":list(self.roi), "application":"subtract_band_limited_counts_before_normalization"}
        if self.method == "fastica":
            info.update(method=self.method, active_components=list(self.active_components))
        if self.forecast_end is not None:
            info.update(application="subtract_static_and_forecast_in_camera_counts; scale_signed_residual_around_unit_intensity",
                        fit_frame_range=[self.first,self.first+len(self.sources)-1],forecast_end_frame=self.forecast_end,
                        harmonic_frequencies_hz=self.metadata["harmonic_frequencies_hz"])
        if self.metadata.get("modal_calibration"):
            info["modal_calibration"] = self.metadata["modal_calibration"]
        if self.powder_excluded is not None:
            info["powder_excluded_pixels"] = int(self.powder_excluded.sum())
        return info


def load_vibration_model(path, sources=(), target_first=None, *, allow_reconstruction=False):
    if not path:
        return None
    path = Path(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as data:
            metadata = _model_metadata(data, allow_reconstruction=allow_reconstruction)
            keys = ("harmonic_frequencies","harmonic_offset","harmonic_weights")
            fit = tuple(data[key] for key in keys) if all(key in data for key in keys) else None
            powder = data["powder_excluded"] if "powder_excluded" in data else None
            model = VibrationModel(metadata,data["modes"],data["coefficients"],data["mean"],data["energy"],digest,fit,
                                   powder_excluded=powder)
    for source in sources:
        model.index_for(source,target_first)
    return model


def save_vibration_model(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            fit = dict(zip(("harmonic_frequencies","harmonic_offset","harmonic_weights"),
                           model.harmonic_fit)) if model.harmonic_fit is not None else {}
            if model.powder_excluded is not None:
                fit["powder_excluded"] = model.powder_excluded
            np.savez(stream, metadata=np.array(json.dumps(model.metadata,ensure_ascii=False)), modes=model.modes,
                     coefficients=model.coefficients, mean=model.mean, energy=model.energy,**fit)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return path
