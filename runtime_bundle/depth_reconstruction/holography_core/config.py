"""重建参数模型。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json
import math

from .backend import np

ALGORITHM_VERSION = "2026.11.19.particle-peak-mode.1"
OFF_AXIS_ALGORITHM_VERSION = "2026.11.26.off-axis.1"
OFF_AXIS_EDGE_ALGORITHM_VERSION = "2026.11.26.off-axis.2"

# ================================ 参数模型 ================================
# 目的：把光学参数、扫描范围、校正策略、GPU 后端及输出选项集中管理。
# validate() 在昂贵计算开始前完成边界检查，防止无效参数运行到处理中途才失败。
@dataclass(slots=True)
class ReconstructionConfig:
    """控制背景校正、角谱传播、自动对焦、GPU 后端和结果保存的完整参数集。"""

    wavelength_nm: float = 532.0
    pixel_size_um: float | None = None
    camera_pixel_size_um: float | None = None
    optical_magnification: float = 1.0
    refractive_index: float = 1.0
    z_start_mm: float = -20.0
    z_end_mm: float = 20.0
    z_step_mm: float = 1.0
    correction_mode: str = "division"
    background_method: str = "median"
    background_strength: float = 1.0
    background_blur_px: float = 0.0
    dust_correction_enabled: bool = False
    dust_depth_mm: float = 0.0
    dust_regularization: float = 1e-3
    dust_reference_blur_px: float = 20.0
    phase_retrieval_iterations: int = 12
    phase_retrieval_depths_mm: tuple[float, ...] = ()
    apodization_alpha: float = 0.08
    angular_spectrum_bandlimit: bool = True
    padding_factor: int = 1
    layer_batch_size: int = 0
    fft_workers: int = 0
    compute_backend: str = "auto"
    gpu_device: int = 0
    output_quantity: str = "amplitude"
    focus_quantity: str = "amplitude"
    intensity_tenengrad_threshold: float = 0.0012
    display_low_percentile: float = 0.5
    display_high_percentile: float = 99.5
    save_bit_depth: int = 16
    save_all_planes: bool = True
    phase_min_amplitude_ratio: float = 0.01
    phase_amplitude_floor: float = 0.0
    phase_mask_border_px: int = 16
    phase_unwrap_scope: str = "best"
    focus_exclude_top_px: int = 70
    focus_border_px: int = 16
    save_clear_particle_planes: bool = True
    save_focus_prelabel_planes: bool = False
    clear_particle_threshold: float = 0.65
    clear_selection_mode: str = "absolute_tenengrad"
    tenengrad_absolute_threshold: float = 0.0003
    clear_output_mode: str = "consolidated"
    auto_select_min_abs_z_mm: float = 0.001
    autofocus_half_space: str = "both"
    focus_object_model: str = "unspecified"
    amplitude_focus_calibrated: bool = False
    scale_bar_enabled: bool = True
    scale_bar_fraction: float = 0.1
    particle_peak_mean_ratio: float = 1.15
    particle_peak_second_ratio: float = 1.10
    particle_min_area_px: int = 6
    particle_max_count: int = 300
    small_particle_local_search: bool = False
    particle_exclusion_mask_path: str = ""
    particle_overlap_axial_resolution_mm: float = 0.0
    autofocus_fine_step_mm: float = 0.0
    autofocus_refine_half_width_mm: float = 0.0
    autofocus_fit_points: int = 5
    focus_window_scale: float = 1.5
    prefocus_morphology_enabled: bool = True
    morphology_blur_px: float = 8.0
    morphology_threshold_percentile: float = 98.0
    morphology_threshold_scale: float = 0.45
    morphology_close_radius_px: int = 1
    substrate_min_area_px: int = 5000
    substrate_min_span_px: int = 96
    substrate_edge_margin_px: int = 16
    particle_peak_mode: str = "thresholded"
    pair_depths_mm: tuple[float, ...] = ()
    vibration_model_path: str = ""
    vibration_target_first_frame: int | None = None
    png_fixed_max: float | None = None
    hologram_mode: str = "inline"
    off_axis_sideband: str = "positive"
    off_axis_carrier_xy: tuple[float, float] | None = None
    off_axis_radius_cpp: float | None = None
    off_axis_edge_pad_px: int = 0
    residual_focus: bool = False
    residual_static_path: str = ""
    residual_pod_path: str = ""
    residual_fastica_path: str = ""
    residual_static_weight: float = 1.0
    residual_pod_weight: float = 1.0
    residual_fastica_weight: float = 1.0
    residual_target_first_frame: int | None = None
    residual_polarity: str = "dark"
    residual_floor: float = 0.030
    residual_scale: float = 0.20
    residual_tenengrad_threshold: float = 0.0015
    substrate_mask_mode: str = "auto"

    def __post_init__(self) -> None:
        if not math.isfinite(self.optical_magnification) or self.optical_magnification <= 0:
            raise ValueError("光学放大率必须是正有限数")
        if self.camera_pixel_size_um is None:
            self.camera_pixel_size_um = (20.0 if self.pixel_size_um is None
                                        else self.pixel_size_um * self.optical_magnification)
        if self.pixel_size_um is None:
            self.pixel_size_um = self.camera_pixel_size_um / self.optical_magnification

    def validate(self) -> None:
        if self.residual_focus:
            sources = ((True, self.residual_static_weight),
                       (self.residual_pod_path, self.residual_pod_weight),
                       (self.residual_fastica_path, self.residual_fastica_weight))
            if any(not math.isfinite(weight) or weight < 0 for _, weight in sources):
                raise ValueError("残差背景权重必须为非负有限数。")
            if not any(path and weight > 0 for path, weight in sources):
                raise ValueError("残差对焦至少需要一个权重大于零的背景来源。")
            if self.residual_polarity not in {"dark", "bright", "both"}:
                raise ValueError("残差识别极性必须为 dark、bright 或 both。")
            if (not math.isfinite(self.residual_floor) or self.residual_floor < 0
                    or not all(math.isfinite(v) and v > 0 for v in
                               (self.residual_scale, self.residual_tenengrad_threshold))):
                raise ValueError("残差门限须为非负有限数，残差缩放和 Tenengrad 门限须为正有限数。")
            if self.residual_target_first_frame is not None and (
                    type(self.residual_target_first_frame) is not int or self.residual_target_first_frame < 0):
                raise ValueError("残差模型首帧对应目标帧号须为非负整数。")
            if self.dust_correction_enabled or self.vibration_model_path:
                raise ValueError("残差对焦使用独立传播的参考场，请关闭传播前振动模型和灰尘复场校正。")
        if self.hologram_mode not in {"inline", "off_axis"}:
            raise ValueError("全息模式必须为 inline 或 off_axis")
        if self.off_axis_sideband not in {"positive", "negative"}:
            raise ValueError("离轴旁带必须为 positive 或 negative")
        if self.off_axis_carrier_xy is not None and (
            len(self.off_axis_carrier_xy) != 2
            or not all(math.isfinite(f) and abs(f) < 0.5 for f in self.off_axis_carrier_xy)
            or not any(self.off_axis_carrier_xy)
        ):
            raise ValueError("离轴载波需填写两个有限分量 fx、fy（周期/像素），不能同时为零或到达 Nyquist")
        if self.off_axis_radius_cpp is not None and not (
            math.isfinite(self.off_axis_radius_cpp) and 0 < self.off_axis_radius_cpp < 0.5
        ):
            raise ValueError("离轴滤波半径必须在 0 到 0.5 周期/像素之间")
        if type(self.off_axis_edge_pad_px) is not int or self.off_axis_edge_pad_px < 0:
            raise ValueError("离轴边界延拓必须是非负整数像素")
        if self.hologram_mode == "off_axis" and (self.dust_correction_enabled or self.vibration_model_path):
            raise ValueError("离轴模式使用旁带复场校正，请关闭同轴灰尘校正和灰度振动模型。")
        if self.vibration_model_path and self.dust_correction_enabled:
            raise ValueError("振动模型在相机灰度域扣除，请关闭灰尘复场校正。")
        if self.vibration_target_first_frame is not None and (
                not self.vibration_model_path or type(self.vibration_target_first_frame) is not int
                or self.vibration_target_first_frame < 0):
            raise ValueError("请先选振动模型，再填写对应目标首帧的非负实际帧号。")
        if not isinstance(self.particle_exclusion_mask_path, str):
            raise ValueError("颗粒排除掩膜路径必须是字符串")
        if self.substrate_mask_mode not in ("auto", "frame", "band", "off"):
            raise ValueError("基底掩膜模式必须为 auto、frame、band 或 off")
        if not math.isfinite(self.particle_overlap_axial_resolution_mm) or self.particle_overlap_axial_resolution_mm < 0:
            raise ValueError("颗粒重叠轴向分辨距离必须是非负有限数")
        for name in ("wavelength_nm", "pixel_size_um", "camera_pixel_size_um",
                     "optical_magnification", "refractive_index", "z_start_mm",
                     "z_end_mm", "z_step_mm", "auto_select_min_abs_z_mm",
                     "autofocus_fine_step_mm", "autofocus_refine_half_width_mm"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} 必须是有限数")
        if self.wavelength_nm <= 0:
            raise ValueError("波长必须大于 0 nm")
        if self.pixel_size_um <= 0:
            raise ValueError("像元尺寸必须大于 0 um")
        if self.camera_pixel_size_um <= 0:
            raise ValueError("相机像元尺寸必须大于 0 um")
        if self.optical_magnification <= 0:
            raise ValueError("光学放大率必须大于 0")
        if self.refractive_index <= 0:
            raise ValueError("折射率必须大于 0")
        if not math.isclose(self.pixel_size_um,
                            self.camera_pixel_size_um / self.optical_magnification,
                            rel_tol=1e-6, abs_tol=1e-9):
            raise ValueError("pixel_size_um 必须等于 camera_pixel_size_um / optical_magnification")
        if self.autofocus_half_space not in {"both", "negative", "positive"}:
            raise ValueError("自动对焦半空间必须为 both、negative 或 positive")
        if self.focus_object_model not in {"unspecified", "absorbing", "transparent_phase"}:
            raise ValueError("目标模型必须为 unspecified、absorbing 或 transparent_phase")
        if not isinstance(self.amplitude_focus_calibrated, bool):
            raise ValueError("振幅对焦标定状态必须为布尔值")
        if not isinstance(self.angular_spectrum_bandlimit, bool):
            raise ValueError("角谱带限开关必须为布尔值")
        if self.z_step_mm == 0:
            raise ValueError("深度步长不能为 0")
        if (self.z_end_mm - self.z_start_mm) * self.z_step_mm < 0:
            raise ValueError("深度步长的正负方向与起止深度不一致")
        if self.correction_mode not in {"division", "subtraction", "none"}:
            raise ValueError("背景校正方式必须为 division、subtraction 或 none")
        if self.background_method not in {"median", "mean"}:
            raise ValueError("背景合成方式必须为 median 或 mean")
        if not 0 <= self.background_strength <= 1:
            raise ValueError("背景校正强度必须在 0 到 1 之间")
        if self.background_blur_px < 0:
            raise ValueError("背景平滑 sigma 不能为负数")
        if not math.isfinite(self.dust_depth_mm):
            raise ValueError("灰尘深度必须是有限数")
        if not 0 < self.dust_regularization <= 1:
            raise ValueError("灰尘复场校正的正则化系数必须在 0 到 1 之间")
        if self.dust_reference_blur_px <= 0:
            raise ValueError("灰尘参考平滑 sigma 必须大于 0")
        if not isinstance(self.phase_retrieval_iterations, int) or not 1 <= self.phase_retrieval_iterations <= 200:
            raise ValueError("多高度相位恢复迭代次数必须是 1 到 200 之间的整数")
        if not all(math.isfinite(float(value)) for value in self.phase_retrieval_depths_mm):
            raise ValueError("多高度背景距离包含无效数值")
        if not 0 <= self.apodization_alpha <= 1:
            raise ValueError("边缘渐消系数必须在 0 到 1 之间")
        if self.padding_factor not in {1, 2}:
            raise ValueError("零填充倍数只能为 1 或 2")
        if not isinstance(self.layer_batch_size, int) or not 0 <= self.layer_batch_size <= 1024:
            raise ValueError("分层角谱批量层数必须是 0 到 1024 之间的整数（0=显存自动）")
        if not isinstance(self.fft_workers, int) or self.fft_workers < 0:
            raise ValueError("FFT 工作线程数必须是非负整数（0=自动）")
        if self.compute_backend not in {"auto", "cpu", "gpu"}:
            raise ValueError("计算后端必须为 auto、cpu 或 gpu")
        if not isinstance(self.gpu_device, int) or self.gpu_device < 0:
            raise ValueError("GPU 设备编号必须是非负整数")
        if self.output_quantity not in {"amplitude", "intensity", "phase"}:
            raise ValueError("输出量必须为 amplitude、intensity 或 phase")
        if self.focus_quantity not in {"amplitude", "intensity"}:
            raise ValueError("判定量必须为 amplitude 或 intensity")
        if not isinstance(self.small_particle_local_search, bool):
            raise ValueError("局部暗小颗粒搜索必须为布尔值")
        if not math.isfinite(self.intensity_tenengrad_threshold) or self.intensity_tenengrad_threshold <= 0:
            raise ValueError("强度 Tenengrad 阈值必须为正数")
        if not 0 <= self.display_low_percentile < self.display_high_percentile <= 100:
            raise ValueError("显示百分位范围无效")
        if self.png_fixed_max is not None and (
            not math.isfinite(self.png_fixed_max) or self.png_fixed_max <= 0
        ):
            raise ValueError("PNG 固定灰度上限必须是正有限数")
        if self.save_bit_depth not in {8, 16}:
            raise ValueError("保存位深只能为 8 或 16")
        if not math.isfinite(self.phase_min_amplitude_ratio) or not 0 <= self.phase_min_amplitude_ratio < 1:
            raise ValueError("相位相对振幅下限必须在 [0,1) 内")
        if not math.isfinite(self.phase_amplitude_floor) or self.phase_amplitude_floor < 0:
            raise ValueError("相位振幅绝对下限必须为非负有限数")
        if not isinstance(self.phase_mask_border_px, int) or self.phase_mask_border_px < 0:
            raise ValueError("相位无效边界宽度必须为非负整数")
        if self.phase_unwrap_scope not in {"off", "best", "all"}:
            raise ValueError("相位解包裹范围必须为 off、best 或 all")
        if self.focus_exclude_top_px < 0 or self.focus_border_px < 0:
            raise ValueError("焦点评价排除像素不能为负数")
        if not 0 <= self.clear_particle_threshold <= 1:
            raise ValueError("清晰颗粒阈值必须在 0 到 1 之间")
        if self.clear_selection_mode not in {"absolute_tenengrad", "legacy_relative_laplacian"}:
            raise ValueError("清晰度判定方式必须为 absolute_tenengrad 或 legacy_relative_laplacian")
        if not math.isfinite(self.tenengrad_absolute_threshold) or self.tenengrad_absolute_threshold <= 0:
            raise ValueError("Tenengrad 绝对阈值必须是正有限数")
        if self.clear_output_mode not in {"per_frame", "consolidated"}:
            raise ValueError("清晰平面输出模式必须为 per_frame 或 consolidated")
        if self.auto_select_min_abs_z_mm < 0:
            raise ValueError("自动筛选最小绝对深度不能为负数")
        if not 0.05 <= self.scale_bar_fraction <= 0.5:
            raise ValueError("长度图例比例必须在 0.05 到 0.5 之间")
        if self.particle_peak_mode not in {"highest", "thresholded"}:
            raise ValueError("颗粒选峰模式必须为 highest 或 thresholded")
        lower, upper = sorted((self.z_start_mm, self.z_end_mm))
        if any(not lower <= z <= upper for z in self.pair_depths_mm):
            raise ValueError("Pair Change 固定深度必须是扫描范围内的有限数")
        if len(set(self.pair_depths_mm)) != len(self.pair_depths_mm):
            raise ValueError("Pair Change 固定深度不能重复")
        if not all(math.isfinite(ratio) and ratio >= 1 for ratio in (
            self.particle_peak_mean_ratio, self.particle_peak_second_ratio,
        )):
            raise ValueError("颗粒聚焦峰比值必须是大于或等于 1 的有限数")
        if self.particle_min_area_px < 1 or self.particle_max_count < 1:
            raise ValueError("颗粒面积和数量限制必须为正整数")
        if self.autofocus_fine_step_mm < 0:
            raise ValueError("自动对焦细扫步长不能为负数")
        if self.autofocus_refine_half_width_mm < 0:
            raise ValueError("自动对焦细扫半宽不能为负数")
        if self.autofocus_fine_step_mm and self.autofocus_fine_step_mm >= abs(self.z_step_mm):
            raise ValueError("自动对焦细扫步长必须小于粗扫步长")
        if self.autofocus_fit_points not in {3, 5}:
            raise ValueError("峰顶拟合点数只能为 3 或 5")
        if not 1.0 <= self.focus_window_scale <= 4.0:
            raise ValueError("对焦窗口缩放系数必须在 1.0 到 4.0 之间")
        if self.morphology_blur_px <= 0:
            raise ValueError("形态学分割背景平滑 sigma 必须大于 0")
        if not 50 <= self.morphology_threshold_percentile < 100:
            raise ValueError("形态学分割阈值百分位必须在 50 到 100 之间")
        if not 0 < self.morphology_threshold_scale <= 2:
            raise ValueError("形态学分割阈值系数必须在 0 到 2 之间")
        if not isinstance(self.morphology_close_radius_px, int) or not 0 <= self.morphology_close_radius_px <= 8:
            raise ValueError("形态学闭运算半径必须是 0 到 8 之间的整数")
        if self.substrate_min_area_px <= self.particle_min_area_px:
            raise ValueError("基底最小面积必须大于颗粒最小面积")
        if self.substrate_min_span_px < 3:
            raise ValueError("基底最小跨度必须不小于 3 px")
        if not isinstance(self.substrate_edge_margin_px, int) or self.substrate_edge_margin_px < 0:
            raise ValueError("基底边缘容差必须是非负整数")

    @property
    def algorithm_version(self) -> str:
        if self.residual_focus:
            version = "2026.11.27.combustion-temporal-residual.1"
        elif self.hologram_mode == "off_axis" and self.off_axis_edge_pad_px:
            version = OFF_AXIS_EDGE_ALGORITHM_VERSION
        else:
            version = OFF_AXIS_ALGORITHM_VERSION if self.hologram_mode == "off_axis" else ALGORITHM_VERSION
        return version if self.substrate_mask_mode == "off" else version + ".bottom-substrate.5"

    @property
    def wavelength_m(self) -> float:
        return self.wavelength_nm * 1e-9 / self.refractive_index

    @property
    def pixel_size_m(self) -> float:
        return self.pixel_size_um * 1e-6

    def depths_mm(self) -> np.ndarray:
        self.validate()
        count = int(math.floor(abs(self.z_end_mm - self.z_start_mm) / abs(self.z_step_mm) + 1e-9)) + 1
        values = self.z_start_mm + np.arange(count, dtype=np.float64) * self.z_step_mm
        if values.size == 0 or not np.isclose(values[-1], self.z_end_mm, rtol=0, atol=1e-9):
            values = np.append(values, self.z_end_mm)
        return values

    @property
    def effective_fine_step_mm(self) -> float:
        """返回细扫间距；未显式配置时使用粗扫步长的 1/5。"""

        return self.autofocus_fine_step_mm or abs(self.z_step_mm) / 5.0

    @property
    def effective_refine_half_width_mm(self) -> float:
        """返回局部细扫半宽；未显式配置时覆盖粗扫峰两侧各两个粗扫步长。"""

        return self.autofocus_refine_half_width_mm or 2.0 * abs(self.z_step_mm)

    def save_json(self, path: str | Path) -> None:
        self.validate()
        Path(path).write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def from_json(cls, path: str | Path) -> "ReconstructionConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict) -> "ReconstructionConfig":
        data = dict(data)
        # Keep saved configurations from before substrate masking reproducible.
        data.setdefault("substrate_mask_mode", "off")
        # 旧版本尚未区分相机像元尺寸和光学放大率，只保存了等效像元尺寸；这里补齐
        # 新字段，使旧参数文件加载后仍得到相同的物理采样间距。
        if "camera_pixel_size_um" not in data and "pixel_size_um" in data:
            data["camera_pixel_size_um"] = data["pixel_size_um"] * data.get("optical_magnification", 1.0)
        # JSON 会把元组写成列表；恢复为元组后，文件加载参数与代码直接构造参数
        # 具有完全相同的类型和行为。
        if "phase_retrieval_depths_mm" in data:
            data["phase_retrieval_depths_mm"] = tuple(data["phase_retrieval_depths_mm"])
        if "pair_depths_mm" in data:
            data["pair_depths_mm"] = tuple(data["pair_depths_mm"])
        if data.get("off_axis_carrier_xy") is not None:
            data["off_axis_carrier_xy"] = tuple(data["off_axis_carrier_xy"])
        config = cls(**data)
        config.validate()
        return config

    def png_fixed_range(self, *, wrapped_phase: bool = False) -> tuple[float, float] | None:
        if self.png_fixed_max is None:
            return None
        return (-math.pi, math.pi) if wrapped_phase else (0.0, self.png_fixed_max)

    @property
    def effective_tenengrad_threshold(self) -> float:
        if self.residual_focus:
            return self.residual_tenengrad_threshold
        return (self.intensity_tenengrad_threshold if self.focus_quantity == "intensity"
                else self.tenengrad_absolute_threshold)

    @property
    def focus_contrast_scale(self) -> float:
        return 2.0 if self.focus_quantity == "intensity" and not self.residual_focus else 1.0

    def focus_eligible(self, depths_mm) -> np.ndarray:
        """Apply an explicit optical half-space prior; never re-enable excluded depths."""
        depths = np.asarray(depths_mm, dtype=np.float64)
        mask = np.isfinite(depths) & (np.abs(depths) >= self.auto_select_min_abs_z_mm)
        if self.autofocus_half_space == "negative":
            mask &= depths < 0
        elif self.autofocus_half_space == "positive":
            mask &= depths > 0
        return mask



