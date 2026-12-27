"""角谱传播、GPU 后端管理与灰尘复场校正。"""

from __future__ import annotations

from .cancellation import check_cancelled

from dataclasses import dataclass, replace
from typing import Iterable, Iterator, Sequence
import math
import os
import warnings

from .backend import (
    GPU_ARRAY_MEMORY_LIMIT_BYTES,
    GPU_BATCH_HEADROOM_BYTES,
    GPU_FFT_PLAN_CACHE_LIMIT_BYTES,
    GPU_MEMORY_LIMIT_BYTES,
    GPU_RUNTIME_RESERVE_BYTES,
    _GPU_PROBE_CACHE,
    _array_module,
    _as_float,
    _as_host,
    cp,
    np,
    scipy_fft,
    configure_cupy,
)
from .config import ReconstructionConfig
from .images import gaussian_lowpass, tukey_window
from .off_axis import extend_off_axis_field
from workspace_gpu import available_cupy_memory_bytes, fft_call, release_cupy_work_cache, laptop_memory_policy
from workspace_image import ImageInfo, plan_image_memory


# ========================== 角谱传播与 GPU 设备驻留核心 ==========================
# 目的：为同一尺寸图像复用频率网格、传播核和输入频谱，完成单层或分层深度扫描。
# GPU 模式下中间场保持在显存，公开接口按需返回 NumPy，device 接口供内部流水线使用。
class AngularSpectrumReconstructor:
    """固定图像尺寸的可复用角谱传播器。

    深度扫描采用分层批量传播：每批首层直接计算传播核，后续等间距层递推传播核，
    再一次性执行批量逆 FFT，从而减少复指数计算和 Python 级 FFT 调度次数。
    """

    def __init__(self, image_shape: tuple[int, int], config: ReconstructionConfig):
        config.validate()
        self.original_shape = tuple(int(value) for value in image_shape)
        self.config = config
        self.off_axis_edge_pad_px = config.off_axis_edge_pad_px if config.hologram_mode == "off_axis" else 0
        self.padded_shape = tuple(max(n * config.padding_factor, n + 2 * self.off_axis_edge_pad_px)
                                  for n in self.original_shape)
        self.fft_workers = config.fft_workers or max(1, os.cpu_count() or 1)
        self.use_gpu = False
        self.gpu_device_name: str | None = None
        self.gpu_memory_limit_bytes: int | None = None
        self.gpu_array_memory_limit_bytes: int | None = None
        self.gpu_fft_plan_cache_limit_bytes: int | None = None
        self.gpu_runtime_reserve_bytes: int | None = None
        self.gpu_peak_array_bytes = 0
        self.gpu_oom_retries = 0
        self._gpu_retry_batch_limit: int | None = None
        self.transfer_cache_peak_bytes = 0
        # 非振幅输出会同时运行一条振幅对焦流水线。主流水线先只取
        # 可用工作区的一半，使另一条能在同一 22 GiB 预算内建立批次。
        self.gpu_batch_budget_fraction = 1.0
        self.gpu_fallback_reason: str | None = None
        self.input_memory_plan = None
        gpu_error: Exception | None = None
        if config.compute_backend != "cpu" and cp is not None:
            # A configured ordinal is a CUDA index, not a Windows GPU number.
            # Invalid selection is a configuration error even in auto mode.
            try:
                device_count = int(cp.cuda.runtime.getDeviceCount())
            except Exception as exc:
                gpu_error = exc
                device_count = 0
            if device_count > 0 and config.gpu_device >= device_count:
                raise ValueError(
                    f"CUDA 设备号 {config.gpu_device} 不存在；检测到 {device_count} 个 CUDA 设备，"
                    f"有效编号为 0–{device_count - 1}。CUDA 编号与 Windows 任务管理器编号不同，"
                    "AMD/Intel 核显不计入 CUDA 设备。请重新选择 CUDA 设备号。"
                )
            if gpu_error is None:
                try:
                    if device_count == 0:
                        raise RuntimeError("未检测到 CUDA 设备")
                    cp.cuda.Device(config.gpu_device).use()
                    properties = cp.cuda.runtime.getDeviceProperties(config.gpu_device)
                    name = properties.get("name", properties.get(b"name", "CUDA GPU"))
                    device_name = (
                        name.decode(errors="replace") if isinstance(name, bytes) else str(name)
                    )
                    # 单框架或混合 YOLO 流程均通过同一个预算入口限制分配。
                    array_budget = configure_cupy(cp, adaptive=True)
                    image_info = ImageInfo(*self.original_shape)
                    self.input_memory_plan = plan_image_memory(
                        image_info, available_cupy_memory_bytes(cp), stage="hologram reconstruction",
                        # Reserve one padded propagation layer, resident transfer arrays,
                        # and FFT scratch. Decoding/metrics use the original image size.
                        processing_shape=self.padded_shape, bytes_per_pixel=96,
                        fixed_bytes=24 * math.prod(self.original_shape),
                    ).require_fit().as_dict()
                    # 在建立任何重建状态前强制初始化 CUDA；若失败，auto 模式可安全
                    # 回退到 CPU，而不会留下半初始化的 GPU 数组。
                    probe = cp.zeros(8, dtype=cp.float32)
                    # 同时测试 JIT 元素核和 cuFFT。仅“看见”GPU 不代表 CuPy 运行时、
                    # 头文件和 FFT 库完整可用，实际执行自检才能可靠判断后端。
                    fft_call(cp, "fft", probe + cp.float32(1.0))
                    cp.cuda.get_current_stream().synchronize()
                    self.use_gpu = True
                    self.gpu_device_name = device_name
                    free_bytes, total_bytes = cp.cuda.runtime.memGetInfo()
                    policy = laptop_memory_policy(total_bytes, free_bytes)
                    self.gpu_memory_limit_bytes = policy["process_ceiling_bytes"]
                    self.gpu_array_memory_limit_bytes = array_budget
                    self.gpu_fft_plan_cache_limit_bytes = policy["fft_cache_bytes"]
                    self.gpu_runtime_reserve_bytes = policy["reserve_bytes"]
                    _GPU_PROBE_CACHE[config.gpu_device] = (
                        True, None, self.gpu_device_name
                    )
                except Exception as exc:  # CuPy may import even if its runtime cannot start.
                    gpu_error = exc
                    _GPU_PROBE_CACHE[config.gpu_device] = (False, str(exc), None)
        # Retry the probe on each new job: a transient error must not disable
        # GPU reconstruction for the rest of the GUI process lifetime.
        if config.compute_backend != "cpu" and not self.use_gpu:
            self.gpu_fallback_reason = "CuPy 未安装或无法导入" if cp is None else str(gpu_error)
            if config.compute_backend == "gpu":
                raise RuntimeError(f"无法启用 GPU 计算：{self.gpu_fallback_reason}") from gpu_error
            warnings.warn(f"GPU 自动选择失败，回退到 CPU：{self.gpu_fallback_reason}",
                          RuntimeWarning, stacklevel=2)
        self.fft_backend = (
            "cupy.cuda"
            if self.use_gpu else "scipy.fft" if scipy_fft is not None else "numpy.fft"
        )
        height, width = self.padded_shape
        xp = cp if self.use_gpu else np
        fy = xp.fft.fftfreq(height, d=config.pixel_size_m)
        fx = xp.fft.fftfreq(width, d=config.pixel_size_m)
        inverse_wavelength = 1.0 / config.wavelength_m
        radial_term = inverse_wavelength**2 - fy[:, None] ** 2 - fx[None, :] ** 2
        self.propagating = radial_term >= 0
        self.carrier_kz = 2.0 * np.pi * inverse_wavelength
        kz = 2.0 * np.pi * xp.sqrt(xp.maximum(radial_term, 0.0))
        # 从 kz 中减去空间均匀载波，使复指数相位保持较小，提升 complex64 精度。
        # 输出相位也保持无载波包络约定；载波不影响振幅或强度。
        self.kz_offset = (kz - self.carrier_kz).astype(xp.float32)
        del kz
        # Local transfer-phase sampling bound in both frequency directions.
        # This concerns numerical propagation; it cannot undo sensor aliasing.
        root = xp.sqrt(xp.maximum(radial_term, 1.0))
        self._sampling_rate = (2.0 * xp.maximum(
            xp.abs(fx)[None, :] / (width * config.pixel_size_m),
            xp.abs(fy)[:, None] / (height * config.pixel_size_m),
        ) / root).astype(xp.float32)
        del radial_term, root
        self._max_sampling_rate = _as_float(xp.max(self._sampling_rate[self.propagating]))
        wy = tukey_window(self.original_shape[0], config.apodization_alpha)
        wx = tukey_window(self.original_shape[1], config.apodization_alpha)
        window = wy[:, None] * wx[None, :]
        self.window = cp.asarray(window) if self.use_gpu else window
        self._spectrum: object | None = None
        self.last_layer_batch_size = 0

    def backend_description(self) -> str:
        """Describe the backend actually used by this job."""

        if self.use_gpu:
            return f"CUDA {self.config.gpu_device}: {self.gpu_device_name} (CuPy)"
        description = f"CPU ({self.fft_backend})"
        if self.gpu_fallback_reason:
            description += f"；GPU 回退原因：{self.gpu_fallback_reason}"
        return description

    def _gpu_memory_safe_batch(
        self, bytes_per_spectrum: int, workspace_factor: float = 2.0
    ) -> int:
        """按当前池占用和设备空闲量计算可安全容纳的传播层数。

        每层在批处理中最少同时存在一份 complex64 频谱和一份 complex64
        逆 FFT 结果。显示量为逐层 float32，其空间由固定 headroom 覆盖。
        CuPy 池中已缓存但未使用的块可直接复用，因此将 free_bytes() 加回
        cudaMemGetInfo 的空闲量，避免第二个批次被误判为只能跑少量层。
        """

        if not self.use_gpu:
            raise RuntimeError("只有 GPU 后端可计算 GPU 批量上限")
        memory_pool = cp.get_default_memory_pool()
        used_bytes = int(memory_pool.used_bytes())
        cached_free_bytes = int(memory_pool.free_bytes())
        device_free_bytes, _device_total_bytes = cp.cuda.runtime.memGetInfo()
        # Reserve fixed scratch separately from the batch's input/output stacks:
        # transfer/phase/mask, the last step, quantity conversion and FFT scratch.
        batch_headroom = max(GPU_BATCH_HEADROOM_BYTES, 6 * bytes_per_spectrum)
        pool_available = max(
            0,
            min(self.gpu_array_memory_limit_bytes, memory_pool.get_limit()) - used_bytes - batch_headroom,
        )
        device_available = max(
            0,
            int(device_free_bytes) + cached_free_bytes - batch_headroom,
        )
        usable_bytes = min(pool_available, device_available)
        usable_bytes = int(usable_bytes * self.gpu_batch_budget_fraction)
        per_layer_bytes = max(
            2 * bytes_per_spectrum,
            int(math.ceil(workspace_factor * bytes_per_spectrum)),
        )
        plan = plan_image_memory(ImageInfo(*self.original_shape), usable_bytes,
            stage="hologram depth batch", processing_shape=self.padded_shape,
            bytes_per_pixel=per_layer_bytes / math.prod(self.padded_shape),
            requested_batch=max(1, usable_bytes // per_layer_bytes), safety_factor=1.0)
        self.last_batch_memory_plan = plan.as_dict()
        return plan.batch_size

    def _record_gpu_memory_peak(self) -> None:
        """记录 CuPy 数组的实时峰值，便于在结果摘要中审计显存利用率。"""

        if self.use_gpu:
            self.gpu_peak_array_bytes = max(
                self.gpu_peak_array_bytes,
                int(cp.get_default_memory_pool().used_bytes()),
            )

    def prepare(self, corrected_intensity: np.ndarray) -> None:
        """把校正强度转成振幅复场，应用边缘渐消/补零后只计算一次正向 FFT。"""

        self._spectrum = self.intensity_spectrum(corrected_intensity)

    def intensity_spectrum(self, corrected_intensity):
        if corrected_intensity.shape != self.original_shape:
            raise ValueError(f"图像尺寸为 {corrected_intensity.shape}, 预期 {self.original_shape}")
        xp = cp if self.use_gpu else np
        field = xp.sqrt(xp.maximum(xp.asarray(corrected_intensity, dtype=xp.float32), 0))
        return self.field_spectrum(field)

    def prepare_field(self, field: np.ndarray, apply_window: bool = True) -> None:
        """准备已经恢复好的传感器面复场。

        相位恢复的往返投影使用 apply_window=False，防止每轮重复衰减边缘；普通重建
        则围绕未散射参考场 1 应用 Tukey 渐消，而不是把边缘直接压到黑色。
        """

        self._spectrum = self.field_spectrum(field, apply_window=apply_window)

    def field_spectrum(self, field, *, apply_window=True):
        """Build a spectrum with the current boundary rules for any co-registered field."""
        xp = cp if self.use_gpu else np
        field = xp.asarray(field, dtype=xp.complex64)
        if field.shape != self.original_shape:
            raise ValueError(f"复光场尺寸为 {field.shape}, 预期 {self.original_shape}")
        if apply_window and self.off_axis_edge_pad_px:
            field = extend_off_axis_field(field, self.window, self.padded_shape, self.config.apodization_alpha)
        else:
            if apply_window:
                field = 1.0 + (field - 1.0) * self.window
            if self.padded_shape != self.original_shape:
                padded = xp.ones(self.padded_shape, dtype=xp.complex64)
                y0 = (self.padded_shape[0] - self.original_shape[0]) // 2
                x0 = (self.padded_shape[1] - self.original_shape[1]) // 2
                padded[y0 : y0 + self.original_shape[0], x0 : x0 + self.original_shape[1]] = field
                field = padded
        if self.use_gpu:
            return fft_call(cp, "fft2", field).astype(cp.complex64, copy=False)
        if scipy_fft is not None:
            spectrum = scipy_fft.fft2(field, workers=self.fft_workers)
        else:
            spectrum = np.fft.fft2(field)
        return spectrum.astype(np.complex64, copy=False)

    def _sampling_mask(self, z_mm: float):
        return self.propagating & (self._sampling_rate * abs(float(z_mm) * 1e-3) <= 1.0)

    def sampling_diagnostics(self, z_mm: float) -> dict[str, object]:
        xp = cp if self.use_gpu else np
        distance = abs(float(z_mm))
        kept = int(_as_float(xp.count_nonzero(self._sampling_mask(distance))))
        propagating = int(_as_float(xp.count_nonzero(self.propagating)))
        return {
            "distance_mm": distance,
            "bandlimit_enabled": self.config.angular_spectrum_bandlimit,
            "max_transfer_phase_increment_over_pi": self._max_sampling_rate * distance * 1e-3,
            "propagating_frequency_count": propagating,
            "retained_frequency_count": kept if self.config.angular_spectrum_bandlimit else propagating,
            "sampling_rejected_fraction": 1.0 - kept / max(propagating, 1),
            "grid_pitch_um": self.config.pixel_size_um,
            "padded_shape_yx": list(self.padded_shape),
            "interpretation": "local transfer sampling bound; bandwidth reduction is not super-resolution",
        }

    def _transfer(self, z_mm: float, *, apply_bandlimit: bool = True):
        """生成指定距离的无均匀载波 complex64 传播函数，并抑制倏逝波。"""

        xp = cp if self.use_gpu else np
        phase = self.kz_offset * np.float32(float(z_mm) * 1e-3)
        transfer = xp.empty(self.padded_shape, dtype=xp.complex64)
        # Avoid full-frame boolean gathers and complex exponent temporaries.
        xp.cos(phase, out=transfer.real)
        xp.sin(phase, out=transfer.imag)
        transfer *= self.propagating
        if apply_bandlimit and self.config.angular_spectrum_bandlimit:
            transfer *= self._sampling_mask(z_mm)
        return transfer

    def _to_quantity_device(self, field, z_mm: float):
        xp = cp if self.use_gpu else np
        field = self._crop_field_device(field)

        if self.config.output_quantity == "amplitude":
            result = xp.abs(field).astype(xp.float32)
        elif self.config.output_quantity == "intensity":
            result = (xp.abs(field) ** 2).astype(xp.float32)
        else:
            # Use the same carrier-free envelope as scientific phase export.
            # A distance-dependent uniform phase adds no spatial object information.
            result = xp.angle(field).astype(xp.float32)
        return result

    def _crop_field_device(self, field):
        """裁剪复场最后两个轴；同时支持单层和 (批次, 高, 宽) 复场。"""

        if self.padded_shape == self.original_shape:
            return field
        y0 = (self.padded_shape[0] - self.original_shape[0]) // 2
        x0 = (self.padded_shape[1] - self.original_shape[1]) // 2
        return field[
            ...,
            y0 : y0 + self.original_shape[0],
            x0 : x0 + self.original_shape[1],
        ]

    def _to_quantity(self, field, z_mm: float) -> np.ndarray:
        return _as_host(self._to_quantity_device(field, z_mm))

    def propagate_device(self, z_mm: float):
        """传播到单个深度，并让结果继续停留在当前 CPU/GPU 数组后端。"""

        check_cancelled()
        if self._spectrum is None:
            raise RuntimeError("必须先调用 prepare()")
        spectrum = self._spectrum * self._transfer(z_mm)
        field = (
            fft_call(cp, "ifft2", spectrum)
            if self.use_gpu else
            scipy_fft.ifft2(spectrum, workers=self.fft_workers)
            if scipy_fft is not None else np.fft.ifft2(spectrum)
        )
        return self._to_quantity_device(field, z_mm)

    def propagate(self, z_mm: float) -> np.ndarray:
        """传播到单个深度，并以 NumPy 返回配置指定的振幅、强度或相位。"""

        return _as_host(self.propagate_device(z_mm))

    def propagate_field_device(self, z_mm: float, *, input_spectrum=None, transfer=None):
        """返回裁剪后的复场，同时保持其位于当前 CPU/GPU 后端。"""

        check_cancelled()
        prepared = self._spectrum if input_spectrum is None else input_spectrum
        if prepared is None:
            raise RuntimeError("必须先调用 prepare() 或 prepare_field()")
        spectrum = prepared * (self._transfer(z_mm) if transfer is None else transfer)
        field = (
            fft_call(cp, "ifft2", spectrum)
            if self.use_gpu else
            scipy_fft.ifft2(spectrum, workers=self.fft_workers)
            if scipy_fft is not None else np.fft.ifft2(spectrum)
        )
        field = self._crop_field_device(field)
        xp = cp if self.use_gpu else np
        return field.astype(xp.complex64, copy=False)

    def propagate_field(self, z_mm: float) -> np.ndarray:
        """返回裁剪后的 NumPy 复场，不进行显示量或百分位映射。"""

        return _as_host(self.propagate_field_device(z_mm))

    def propagate_layers(
        self,
        depths_mm: Iterable[float],
        batch_size: int | None = None,
    ) -> Iterator[np.ndarray]:
        """逐层产生 NumPy 重建结果，内部仍使用分层角谱批处理。

        每批首层直接锚定 H(z)，后续层递推乘以 H(Δz)，每批重新锚定以控制累计误差。
        实际批量同时受用户上限、CPU 64 MiB 工作区或 GPU 4 GiB 总预算约束。
        layer_batch_size=0 时，GPU 会尽可能使用预算内剩余显存。
        """

        for plane in self.propagate_layers_device(depths_mm, batch_size):
            yield _as_host(plane)
            del plane

    def propagate_layers_device(
        self,
        depths_mm: Iterable[float],
        batch_size: int | None = None,
    ) -> Iterator[object]:
        """执行分层批量传播，并让逐层显示量保留在活动数组后端。"""

        for batch_depths, fields in self.propagate_field_batches_device(
            depths_mm, batch_size
        ):
            for z_mm, field in zip(batch_depths, fields):
                quantity = self._to_quantity_device(field, float(z_mm))
                self._record_gpu_memory_peak()
                yield quantity
                del quantity, field
            # Release every view before asking the producer for its next batch.
            del fields

    def propagate_field_batches_device(
        self,
        depths_mm: Iterable[float],
        batch_size: int | None = None,
        workspace_factor: float = 2.0,
    ) -> Iterator[tuple[np.ndarray, object]]:
        """每次产生一个复场批次，供输出量和所有对焦指标共享同一次逆 FFT。

        workspace_factor 是每层相对一份 complex64 频谱的总工作区估算。主重建
        流水线会使用更大的系数，为振幅批次和矢量化指标临时数组预留显存。
        """

        check_cancelled()
        if self._spectrum is None:
            raise RuntimeError("必须先调用 prepare()")
        if not math.isfinite(workspace_factor) or workspace_factor < 2.0:
            raise ValueError("复场批处理工作区系数必须是不小于 2 的有限数")
        depths = np.asarray(list(depths_mm), dtype=np.float64)
        if depths.ndim != 1:
            raise ValueError("深度序列必须是一维")
        if not np.all(np.isfinite(depths)):
            raise ValueError("深度序列包含无效数值")
        if depths.size == 0:
            return
        requested_batch = self.config.layer_batch_size if batch_size is None else batch_size
        if not isinstance(requested_batch, int) or requested_batch < 0:
            raise ValueError("分层角谱批量层数必须是非负整数（0=显存自动）")
        requested_limit = min(16, int(depths.size)) if requested_batch == 0 else requested_batch
        bytes_per_spectrum = int(np.prod(self.padded_shape)) * np.dtype(np.complex64).itemsize
        xp = cp if self.use_gpu else np
        # Fitted particle depths have distinct, irregular deltas. Caching one
        # full-frame transfer for every delta grows with the number of particles.
        # Only consecutive equal steps benefit from reuse; keep one entry.
        step = None
        step_delta = None
        start = 0
        while start < depths.size:
            check_cancelled()
            remaining_layers = int(depths.size) - start
            if self.use_gpu:
                memory_safe_batch = self._gpu_memory_safe_batch(
                    bytes_per_spectrum, workspace_factor
                )
                if memory_safe_batch < 1:
                    step = None
                    step_delta = None
                    release_cupy_work_cache(cp)
                    memory_safe_batch = self._gpu_memory_safe_batch(
                        bytes_per_spectrum, workspace_factor
                    )
                if memory_safe_batch < 1:
                    raise MemoryError(
                        f"图像 {self.original_shape[1]}x{self.original_shape[0]}，"
                        f"FFT 网格 {self.padded_shape[1]}x{self.padded_shape[0]}："
                        "当前 GPU 可用显存或数组池预算不足以容纳一个传播层及固定工作区；"
                        "请减小图像尺寸、关闭 2 倍零填充或先释放其他 GPU 数据"
                    )
                if self._gpu_retry_batch_limit is not None:
                    memory_safe_batch = min(memory_safe_batch, self._gpu_retry_batch_limit)
            else:
                # CPU 路径继续使用保守的工作区，避免自动模式占满主内存。
                estimated_per_layer = max(
                    bytes_per_spectrum,
                    int(math.ceil(workspace_factor * bytes_per_spectrum)),
                )
                memory_safe_batch = max(1, (64 * 1024 * 1024) // estimated_per_layer)
            actual_batch = min(requested_limit, memory_safe_batch, remaining_layers)
            retried_single = False

            # 显存碎片、cuFFT 实际工作区和其他进程的竞争无法完全静态估算。
            # CUDA 路径在 OOM 时将批量减半重试，直到成功或连单层都无法容纳。
            while True:
                check_cancelled()
                batch_depths = depths[start : start + actual_batch]
                spectra = fields = anchor = None
                try:
                    spectra = xp.empty(
                        (batch_depths.size, *self.padded_shape), dtype=xp.complex64
                    )
                    anchor = self._transfer(
                        float(batch_depths[0]), apply_bandlimit=False
                    )
                    xp.multiply(self._spectrum, anchor, out=spectra[0])
                    anchor = None
                    for layer_index in range(1, batch_depths.size):
                        check_cancelled()
                        delta_mm = float(
                            batch_depths[layer_index] - batch_depths[layer_index - 1]
                        )
                        if step is None or step_delta != delta_mm:
                            step = None
                            step = self._transfer(delta_mm, apply_bandlimit=False)
                            step_delta = delta_mm
                            self.transfer_cache_peak_bytes = max(
                                self.transfer_cache_peak_bytes, int(step.nbytes)
                            )
                        xp.multiply(spectra[layer_index - 1], step, out=spectra[layer_index])

                    # Mask each absolute depth independently, AFTER the recurrence.
                    # Masking before recurrence would lose frequencies permanently
                    # when returning from a long distance to a shorter distance.
                    if self.config.angular_spectrum_bandlimit:
                        for layer_index, depth in enumerate(batch_depths):
                            check_cancelled()
                            spectra[layer_index] *= self._sampling_mask(float(depth))

                    fields = (
                        fft_call(cp, "ifft2", spectra, axes=(-2, -1))
                        if self.use_gpu else
                        scipy_fft.ifft2(spectra, axes=(-2, -1), workers=self.fft_workers)
                        if scipy_fft is not None else np.fft.ifft2(spectra, axes=(-2, -1))
                    )
                    self._record_gpu_memory_peak()
                    break
                except Exception as exc:
                    is_cuda_oom = (
                        self.use_gpu and (
                            isinstance(exc, cp.cuda.memory.OutOfMemoryError)
                            or (isinstance(exc, cp.cuda.cufft.CuFFTError) and str(exc) == "CUFFT_ALLOC_FAILED")
                        )
                    )
                    if not is_cuda_oom:
                        raise
                    # The failed _transfer/FFT frames can themselves own large
                    # arrays. Drop the traceback before trimming cached blocks.
                    exc.__traceback__ = None
                    spectra = fields = anchor = step = None
                    step_delta = None
                    self.gpu_oom_retries += 1
                    release_cupy_work_cache(cp)
                    if actual_batch <= 1:
                        if retried_single:
                            raise MemoryError(
                                f"图像 {self.original_shape[1]}x{self.original_shape[0]}："
                                "GPU 在清理缓存后仍无法处理单层传播；"
                                "请释放其他 GPU 任务、减小零填充或使用 CPU。"
                            ) from exc
                        retried_single = True
                    else:
                        actual_batch = max(1, actual_batch // 2)
                        self._gpu_retry_batch_limit = actual_batch

            self.last_layer_batch_size = max(self.last_layer_batch_size, actual_batch)
            # IFFT 完成后频谱栈不再需要。先释放它，再把唯一的复场批次交给调用方，
            # 调用方可从同一复场派生振幅、强度、相位和所有焦点评分。
            del spectra
            yield batch_depths, fields
            del fields
            start += actual_batch


# ========================= 灰尘复场标定与多高度相位恢复 =========================
# 目的：在灰尘所在深度估计复数透射函数，并通过正则化复除法去除幅度与相位污染。
# 多高度迭代复用同一个传播器，避免每次投影重复建立频率网格或传输完整复场。
@dataclass(slots=True)
class DustCalibration:
    """在指定灰尘深度估计得到的复数透射屏及其标定元数据。"""

    transmission: np.ndarray
    sensor_shape: tuple[int, int]
    dust_depth_mm: float
    used_multiplane_phase_retrieval: bool
    phase_retrieval_residual: float | None
    has_clean_reference: bool
    phase_retrieval_plane_residuals: tuple[float, ...] = ()
    phase_retrieval_residual_history: tuple[float, ...] = ()
    propagation_sampling: dict | None = None


def dark_correct_intensity(image: np.ndarray, dark: np.ndarray | None = None) -> np.ndarray:
    """减去主暗场、裁掉无效非正值，再按中位数归一化强度。"""

    xp = _array_module(image)
    result = xp.asarray(image, dtype=xp.float32)
    if result.ndim != 2:
        raise ValueError("校准图像必须是二维灰度数组")
    if dark is not None:
        dark_array = xp.asarray(dark, dtype=xp.float32)
        if dark_array.shape != result.shape:
            raise ValueError(f"暗场尺寸 {dark_array.shape} 与图像尺寸 {result.shape} 不一致")
        result = result - dark_array
    positive = result[result > 0]
    floor = max(_as_float(xp.percentile(positive, 0.01)) * 0.1 if positive.size else 0.0, 1e-6)
    result = xp.maximum(result, floor)
    scale = _as_float(xp.median(result))
    return (result / max(scale, np.finfo(np.float32).eps)).astype(xp.float32)


def _propagate_complex(field: np.ndarray, z_mm: float, config: ReconstructionConfig) -> np.ndarray:
    """供标定流程调用的复场传播包装；不重复应用边缘渐消，并返回 NumPy。"""

    result = _propagate_complex_device(field, z_mm, config)
    return _as_host(result)


def _propagate_complex_device(
    field: object,
    z_mm: float,
    config: ReconstructionConfig,
    propagator: AngularSpectrumReconstructor | None = None,
):
    """供标定迭代使用的设备驻留复场传播，避免每轮往返复制完整数组。"""

    phase_config = replace(
        config,
        apodization_alpha=0.0,
        padding_factor=1,
        output_quantity="amplitude",
        angular_spectrum_bandlimit=False,
    )
    if propagator is None:
        propagator = AngularSpectrumReconstructor(field.shape, phase_config)
    propagator.prepare_field(field, apply_window=False)
    return propagator.propagate_field_device(z_mm)


def recover_multiplane_field(
    intensities: Sequence[np.ndarray],
    depths_mm: Sequence[float],
    config: ReconstructionConfig,
    dark: np.ndarray | None = None,
    *,
    diagnostics: dict | None = None,
) -> tuple[np.ndarray, float]:
    """利用多高度强度图的幅度约束恢复主传感器平面的复场。

    每轮先把当前复场传播到各采集平面，以实测幅度替换预测幅度，再反向传播到
    z=0 并求平均。深度是相对主传感器面的带符号偏移，确定性迭代便于复现实验。
    """

    check_cancelled()
    if len(intensities) < 2:
        raise ValueError("多高度相位恢复至少需要 2 张背景图")
    if len(intensities) != len(depths_mm):
        raise ValueError("多高度背景图数量与距离数量不一致")
    depths_array = np.asarray(depths_mm, dtype=np.float64)
    if not np.all(np.isfinite(depths_array)) or np.unique(depths_array).size < 2:
        raise ValueError("多高度恢复必须提供至少两个不同的有限采集高度")
    shape = intensities[0].shape
    if any(image.shape != shape for image in intensities):
        raise ValueError("多高度背景图尺寸必须一致")
    phase_config = replace(config, apodization_alpha=0.0, padding_factor=1,
                           output_quantity="amplitude", angular_spectrum_bandlimit=False)
    propagator = AngularSpectrumReconstructor(shape, phase_config)
    xp = cp if propagator.use_gpu else np
    device_dark = None if dark is None else xp.asarray(dark, dtype=xp.float32)
    normalized = [
        dark_correct_intensity(xp.asarray(image, dtype=xp.float32), device_dark)
        for image in intensities
    ]
    amplitudes = [xp.sqrt(image).astype(xp.float32) for image in normalized]
    anchor = int(np.argmin(np.abs(np.asarray(depths_mm, dtype=np.float64))))
    field = amplitudes[anchor].astype(xp.complex64)
    anchor_depth = float(depths_mm[anchor])
    if anchor_depth != 0:
        field = _propagate_complex_device(field, -anchor_depth, config, propagator)

    residual_history = []

    def measure_residual(current):
        errors, signals, plane_residuals = [], [], []
        for amplitude, depth in zip(amplitudes, depths_mm):
            check_cancelled()
            predicted = _propagate_complex_device(current, float(depth), config, propagator)
            error = _as_float(xp.mean((xp.abs(predicted) - amplitude) ** 2))
            signal = _as_float(xp.mean(amplitude**2))
            errors.append(error)
            signals.append(signal)
            plane_residuals.append(math.sqrt(error / max(signal, np.finfo(np.float32).eps)))
        return math.sqrt(sum(errors) / max(sum(signals), np.finfo(np.float32).eps)), plane_residuals

    for _iteration in range(config.phase_retrieval_iterations):
        check_cancelled()
        estimates: list[object] = []
        for amplitude, depth in zip(amplitudes, depths_mm):
            check_cancelled()
            predicted = _propagate_complex_device(field, float(depth), config, propagator)
            constrained = amplitude * xp.exp(1j * xp.angle(predicted))
            estimates.append(_propagate_complex_device(
                constrained.astype(xp.complex64), -float(depth), config, propagator
            ))
        field = xp.mean(xp.stack(estimates, axis=0), axis=0, dtype=xp.complex64)
        median_amplitude = _as_float(xp.median(xp.abs(field)))
        if median_amplitude > 0:
            field /= xp.float32(median_amplitude)
        residual, plane_residuals = measure_residual(field)
        residual_history.append(residual)
    if diagnostics is not None:
        diagnostics.update({"plane_residuals": plane_residuals,
                            "residual_history": residual_history,
                            "distinct_height_count": int(np.unique(depths_array).size),
                            "sampling": propagator.sampling_diagnostics(float(np.max(np.abs(depths_array))))})
    return _as_host(field.astype(xp.complex64, copy=False)), float(residual)


def build_dust_calibration(
    dusty_background: np.ndarray,
    config: ReconstructionConfig,
    dark: np.ndarray | None = None,
    clean_reference: np.ndarray | None = None,
    phase_retrieval_images: Sequence[np.ndarray] | None = None,
) -> DustCalibration:
    """估计灰尘平面的复数透射函数，供深度域正则化校正使用。"""

    check_cancelled()
    config.validate()
    phase_config = replace(config, apodization_alpha=0.0, padding_factor=1,
                           output_quantity="amplitude", angular_spectrum_bandlimit=False)
    propagator = AngularSpectrumReconstructor(dusty_background.shape, phase_config)
    xp = cp if propagator.use_gpu else np
    device_dark = None if dark is None else xp.asarray(dark, dtype=xp.float32)
    dusty = dark_correct_intensity(xp.asarray(dusty_background, dtype=xp.float32), device_dark)
    phase_images = list(phase_retrieval_images or [])
    phase_diagnostics = {}
    if phase_images:
        if len(config.phase_retrieval_depths_mm) != len(phase_images):
            raise ValueError("请为每张多高度背景图提供一个对应的相对距离")
        dusty_sensor_field, residual = recover_multiplane_field(
            phase_images,
            config.phase_retrieval_depths_mm,
            config,
            dark,
            diagnostics=phase_diagnostics,
        )
        dusty_sensor_field = xp.asarray(dusty_sensor_field, dtype=xp.complex64)
        used_multiplane = True
    else:
        # 单张同轴强度图无法唯一确定相位。无法采集多高度图时使用零相位初始化，
        # 并在元数据中明确标记为近似方案，避免被误认为完整相位测量。
        dusty_sensor_field = xp.sqrt(dusty).astype(xp.complex64)
        residual = None
        used_multiplane = False

    dusty_plane = _propagate_complex_device(
        dusty_sensor_field, config.dust_depth_mm, config, propagator
    )
    if clean_reference is not None:
        clean = dark_correct_intensity(xp.asarray(clean_reference, dtype=xp.float32), device_dark)
        if clean.shape != dusty.shape:
            raise ValueError(f"无灰尘参考尺寸 {clean.shape} 与含灰尘背景 {dusty.shape} 不一致")
        clean_sensor_field = xp.sqrt(clean).astype(xp.complex64)
        reference_plane = _propagate_complex_device(
            clean_sensor_field, config.dust_depth_mm, config, propagator
        )
        has_clean_reference = True
    else:
        # 用缓慢变化的复数分量估计入射参考波。该方法无法完全区分系统像差与灰尘，
        # 但比假定单张强度图包含已测相位更符合物理约束。
        reference_plane = gaussian_lowpass(dusty_plane.real, config.dust_reference_blur_px).astype(
            xp.complex64
        )
        reference_plane += 1j * gaussian_lowpass(
            dusty_plane.imag, config.dust_reference_blur_px
        ).astype(xp.complex64)
        has_clean_reference = False

    reference_power = xp.abs(reference_plane) ** 2
    reference_floor = config.dust_regularization * max(_as_float(xp.median(reference_power)), 1e-6)
    transmission = dusty_plane * xp.conj(reference_plane) / (reference_power + reference_floor)
    transmission_amplitude = xp.abs(transmission)
    median_amplitude = max(_as_float(xp.median(transmission_amplitude)), 1e-6)
    unit_phase = transmission / xp.maximum(transmission_amplitude, 1e-6)
    global_phase = _as_float(xp.angle(xp.mean(unit_phase)))
    transmission /= np.complex64(median_amplitude * np.exp(1j * global_phase))
    return DustCalibration(
        transmission=_as_host(transmission.astype(xp.complex64)),
        sensor_shape=dusty.shape,
        dust_depth_mm=config.dust_depth_mm,
        used_multiplane_phase_retrieval=used_multiplane,
        phase_retrieval_residual=residual,
        has_clean_reference=has_clean_reference,
        phase_retrieval_plane_residuals=tuple(phase_diagnostics.get("plane_residuals", ())),
        phase_retrieval_residual_history=tuple(phase_diagnostics.get("residual_history", ())),
        propagation_sampling=propagator.sampling_diagnostics(max(
            abs(config.dust_depth_mm),
            max((abs(float(z)) for z in config.phase_retrieval_depths_mm), default=0.0),
        )),
    )


def correct_dust_field(
    hologram: np.ndarray,
    calibration: DustCalibration,
    config: ReconstructionConfig,
    dark: np.ndarray | None = None,
    *,
    _return_device: bool = False,
    sensor_field: object | None = None,
) -> np.ndarray:
    """在灰尘平面正则化复除法，再返回传感器面。

    sensor_field 是已恢复/测量且已校正相机响应的复场；提供它时不再对其扣暗。
    仅有 hologram 强度时仍是零相位近似，背景相位恢复不能补回样本相位。
    """

    check_cancelled()
    phase_config = replace(config, apodization_alpha=0.0, padding_factor=1,
                           output_quantity="amplitude", angular_spectrum_bandlimit=False)
    propagator = AngularSpectrumReconstructor(hologram.shape, phase_config)
    xp = cp if propagator.use_gpu else np
    device_dark = None if dark is None else xp.asarray(dark, dtype=xp.float32)
    if hologram.shape != calibration.sensor_shape:
        raise ValueError(
            f"全息图尺寸 {hologram.shape} 与灰尘校准尺寸 {calibration.sensor_shape} 不一致"
        )
    if sensor_field is None:
        intensity = dark_correct_intensity(xp.asarray(hologram, dtype=xp.float32), device_dark)
        sensor_field = xp.sqrt(intensity).astype(xp.complex64)
    else:
        sensor_field = xp.asarray(sensor_field)
        if (sensor_field.shape != calibration.sensor_shape or not xp.iscomplexobj(sensor_field)
                or not bool(_as_float(xp.all(xp.isfinite(sensor_field))))):
            raise ValueError("待校正传感器场必须是同尺寸的有限复数数组，且已完成暗场/相机校正")
        sensor_field = sensor_field.astype(xp.complex64)
    dust_plane_field = _propagate_complex_device(
        sensor_field, calibration.dust_depth_mm, config, propagator
    )
    transmission = xp.asarray(calibration.transmission, dtype=xp.complex64)
    transmission_power = xp.abs(transmission) ** 2
    regularizer = config.dust_regularization * max(_as_float(xp.median(transmission_power)), 1e-6)
    inverse = xp.conj(transmission) / (transmission_power + regularizer)
    corrected_dust_plane = dust_plane_field * inverse
    corrected_sensor = _propagate_complex_device(
        corrected_dust_plane, -calibration.dust_depth_mm, config, propagator
    )
    median_amplitude = _as_float(xp.median(xp.abs(corrected_sensor)))
    if median_amplitude > 0:
        corrected_sensor /= xp.float32(median_amplitude)
    corrected_sensor = corrected_sensor.astype(xp.complex64, copy=False)
    return corrected_sensor if _return_device else _as_host(corrected_sensor)



