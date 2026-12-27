"""GPU/CPU 通用的二维加权最小二乘相位解包裹。

算法将包裹相位的水平、垂直相位差映射到 [-pi, pi)，再求解：

    min_phi sum(wx * (Dx(phi) - gx)^2 + wy * (Dy(phi) - gy)^2)

正规方程由预条件共轭梯度法（PCG）求解。曲率较大的边通常更可能受到噪声、遮挡或
残差点影响，因此可用局部相位曲率生成质量权重。整个流程只使用逐元素运算，不构造
大型稀疏矩阵，适合显存受限的二维图像。
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .backend import create_backend, estimate_working_memory_bytes
from workspace_image import describe_array, plan_image_memory
from .config import UnwrapConfig

ProgressCallback = Callable[[float, str], None]
CancelCallback = Callable[[], bool]
_GPU_NORMAL_KERNEL = None


class ComputationCancelled(RuntimeError):
    """用户主动取消计算。"""


@dataclass(slots=True)
class UnwrapResult:
    phase: np.ndarray
    backend: str
    iterations: int
    relative_residual: float
    elapsed_seconds: float
    valid_pixels: int
    estimated_memory_mb: float
    input_memory_plan: dict | None = None


def _wrap(array, xp):
    """把任意弧度相位映射到 [-pi, pi)。"""

    return (array + xp.float32(math.pi)) % xp.float32(2.0 * math.pi) - xp.float32(
        math.pi
    )


def _report(callback: ProgressCallback | None, fraction: float, message: str) -> None:
    if callback is not None:
        callback(float(max(0.0, min(1.0, fraction))), message)


def _check_cancel(cancelled: CancelCallback | None) -> None:
    if cancelled is not None and cancelled():
        raise ComputationCancelled("计算已由用户取消")


def _edge_data(phase, valid, config: UnwrapConfig, xp):
    """计算包裹梯度以及每条像素边的质量权重。"""

    gx = _wrap(phase[:, 1:] - phase[:, :-1], xp)
    gy = _wrap(phase[1:, :] - phase[:-1, :], xp)

    valid_x = valid[:, 1:] & valid[:, :-1]
    valid_y = valid[1:, :] & valid[:-1, :]

    if config.quality_mode == "uniform":
        wx = valid_x.astype(xp.float32)
        wy = valid_y.astype(xp.float32)
        return gx, gy, wx, wy

    # 二阶包裹差分是局部可靠性的便宜近似。平滑区域曲率小、质量接近 1；
    # 条纹断裂或强噪声区域曲率大，权重按指数规律降低。
    curvature = xp.zeros_like(phase, dtype=xp.float32)
    if phase.shape[1] > 2:
        cx = xp.abs(_wrap(gx[:, 1:] - gx[:, :-1], xp))
        curvature[:, 1:-1] += cx
    if phase.shape[0] > 2:
        cy = xp.abs(_wrap(gy[1:, :] - gy[:-1, :], xp))
        curvature[1:-1, :] += cy

    quality = xp.exp(-curvature / xp.float32(config.quality_scale))
    quality = xp.clip(quality, xp.float32(config.min_weight), xp.float32(1.0))
    quality *= valid.astype(xp.float32)

    # 相邻两点采用几何平均，任意一端无效都会使边权重为零。
    wx = xp.sqrt(quality[:, 1:] * quality[:, :-1])
    wy = xp.sqrt(quality[1:, :] * quality[:-1, :])
    del curvature, quality
    return gx, gy, wx, wy


def _divergence_from_edges(gx, gy, wx, wy, shape, xp):
    """计算 D^T W g，对应正规方程右端。"""

    out = xp.zeros(shape, dtype=xp.float32)
    weighted_x = wx * gx
    weighted_y = wy * gy
    out[:, :-1] -= weighted_x
    out[:, 1:] += weighted_x
    out[:-1, :] -= weighted_y
    out[1:, :] += weighted_y
    return out


def _apply_normal_matrix(value, wx, wy, valid, xp):
    """计算 (D^T W D)value，不显式创建稀疏矩阵。"""

    global _GPU_NORMAL_KERNEL
    if xp is not np and all(array.flags.c_contiguous for array in (value, wx, wy, valid)):
        if _GPU_NORMAL_KERNEL is None:
            _GPU_NORMAL_KERNEL = xp.RawKernel(r'''
            extern "C" __global__ void normal_matrix(
                const float* v, const float* wx, const float* wy, const bool* valid,
                float* out, const int h, const int w, const long long n) {
                long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
                if (i >= n) return;
                if (!valid[i]) { out[i] = v[i]; return; }
                int y = i / w, x = i % w;
                float a = 0.f;
                if (x + 1 < w) a -= wx[(long long)y * (w - 1) + x] * (v[i + 1] - v[i]);
                if (x > 0) a += wx[(long long)y * (w - 1) + x - 1] * (v[i] - v[i - 1]);
                if (y + 1 < h) a -= wy[i] * (v[i + w] - v[i]);
                if (y > 0) a += wy[i - w] * (v[i] - v[i - w]);
                out[i] = a;
            }
            ''', "normal_matrix", options=("--fmad=false",))
        out = xp.empty_like(value)
        h, w = value.shape
        _GPU_NORMAL_KERNEL(((value.size + 255) // 256,), (256,),
                           (value, wx, wy, valid, out, np.int32(h), np.int32(w), np.int64(value.size)))
        return out
    out = xp.zeros_like(value, dtype=xp.float32)
    dx = value[:, 1:] - value[:, :-1]
    dy = value[1:, :] - value[:-1, :]
    weighted_x = wx * dx
    weighted_y = wy * dy
    out[:, :-1] -= weighted_x
    out[:, 1:] += weighted_x
    out[:-1, :] -= weighted_y
    out[1:, :] += weighted_y

    # 无效像素没有相连边。把其方程设为 x=0，防止预条件器出现除零。
    out[~valid] = value[~valid]
    return out


def _diagonal_preconditioner(wx, wy, valid, shape, xp):
    """正规矩阵对角线的倒数（Jacobi 预条件器）。"""

    diagonal = xp.zeros(shape, dtype=xp.float32)
    diagonal[:, :-1] += wx
    diagonal[:, 1:] += wx
    diagonal[:-1, :] += wy
    diagonal[1:, :] += wy
    diagonal[~valid] = xp.float32(1.0)
    return xp.float32(1.0) / xp.maximum(diagonal, xp.float32(1.0e-6))


def _scalar(value) -> float:
    """从 NumPy/CuPy 标量取得 Python float；GPU 情况会同步当前流。"""

    return float(value.item())


def _host_scalars(values, xp):
    array = xp.stack(values)
    return array.tolist() if xp is np else xp.asnumpy(array).tolist()


def _pcg(
    rhs,
    wx,
    wy,
    valid,
    initial,
    config: UnwrapConfig,
    xp,
    progress: ProgressCallback | None,
    cancelled: CancelCallback | None,
):
    """使用 Jacobi-PCG 求解半正定泊松系统的零均值解。"""

    solution = initial.astype(xp.float32, copy=True)
    solution[~valid] = xp.float32(0.0)
    residual = rhs - _apply_normal_matrix(solution, wx, wy, valid, xp)
    inverse_diagonal = _diagonal_preconditioner(
        wx, wy, valid, tuple(rhs.shape), xp
    )
    preconditioned = inverse_diagonal * residual
    direction = preconditioned.copy()

    rz_old = xp.sum(residual * preconditioned, dtype=xp.float64)
    _, rhs_squared, residual_squared = _host_scalars([
        rz_old, xp.sum(rhs * rhs, dtype=xp.float64), xp.sum(residual * residual, dtype=xp.float64)], xp)
    rhs_norm = math.sqrt(max(rhs_squared, 0.0))
    if rhs_norm <= 1.0e-20:
        return solution, 0, 0.0

    relative_residual = math.sqrt(
        max(residual_squared, 0.0)
    ) / rhs_norm

    # 对连续、低噪声干涉相位，快速路径积分初值通常已满足正规方程。
    if relative_residual <= config.tolerance:
        return solution, 0, relative_residual

    for iteration in range(1, config.max_iterations + 1):
        _check_cancel(cancelled)
        matrix_direction = _apply_normal_matrix(direction, wx, wy, valid, xp)
        denominator = xp.sum(direction * matrix_direction, dtype=xp.float64)
        usable = xp.abs(denominator) > 1.0e-30
        alpha = xp.where(usable, rz_old / xp.where(usable, denominator, 1.), 0.).astype(xp.float32)
        solution += alpha * direction
        residual -= alpha * matrix_direction
        preconditioned = inverse_diagonal * residual
        rz_new = xp.sum(residual * preconditioned, dtype=xp.float64)
        den_host, norm_squared, rz_host = _host_scalars([
            denominator, xp.sum(residual * residual, dtype=xp.float64), rz_old], xp)
        if abs(den_host) <= 1.0e-30:
            break
        residual_norm = math.sqrt(max(norm_squared, 0.0))
        relative_residual = residual_norm / rhs_norm

        if iteration == 1 or iteration % config.progress_interval == 0:
            fraction = 0.08 + 0.87 * iteration / config.max_iterations
            _report(
                progress,
                fraction,
                f"PCG 第 {iteration}/{config.max_iterations} 次，"
                f"相对残差 {relative_residual:.3e}",
            )

        if relative_residual <= config.tolerance:
            return solution, iteration, relative_residual

        if abs(rz_host) <= 1.0e-30:
            break
        beta = rz_new / rz_old
        direction = preconditioned + beta.astype(xp.float32) * direction
        rz_old = rz_new

    return solution, iteration, relative_residual


def unwrap_phase_2d(
    wrapped_phase: np.ndarray,
    mask: np.ndarray | None = None,
    config: UnwrapConfig | None = None,
    progress: ProgressCallback | None = None,
    cancelled: CancelCallback | None = None,
) -> UnwrapResult:
    """解包裹一张二维弧度相位图。

    参数 ``mask`` 中 True 表示有效像素。非有限相位会自动设为无效。输出无效位置为
    NaN。相位解包裹只能确定到每个连通区域的整数倍 2*pi 常数，本函数返回靠近
    最小二乘零均值解的分支。
    """

    started = time.perf_counter()
    config = config or UnwrapConfig()
    config.validate()

    phase_cpu = np.asarray(wrapped_phase)
    if np.iscomplexobj(phase_cpu):
        phase_cpu = np.angle(phase_cpu)
    phase_cpu = np.asarray(phase_cpu, dtype=np.float32)
    if phase_cpu.ndim != 2:
        raise ValueError(f"相位图必须是二维数组，当前形状为 {phase_cpu.shape}")
    if min(phase_cpu.shape) < 2:
        raise ValueError("相位图的高和宽都必须至少为 2")

    finite = np.isfinite(phase_cpu)
    if mask is None:
        valid_cpu = finite
    else:
        mask_cpu = np.asarray(mask, dtype=bool)
        if mask_cpu.shape != phase_cpu.shape:
            raise ValueError(
                f"掩膜形状 {mask_cpu.shape} 与相位图 {phase_cpu.shape} 不一致"
            )
        valid_cpu = finite & mask_cpu
    valid_pixels = int(np.count_nonzero(valid_cpu))
    if valid_pixels < 2:
        raise ValueError("有效像素少于 2 个，无法解包裹")

    image_info = describe_array(phase_cpu)
    estimated_bytes = estimate_working_memory_bytes(tuple(phase_cpu.shape))
    backend = create_backend(config.backend, config.max_gpu_memory_gb)
    memory_plan = None
    if backend.is_gpu:
        memory_plan = plan_image_memory(image_info, backend.available_bytes(),
                                        stage="phase PCG", bytes_per_pixel=96)
    if memory_plan is not None and memory_plan.batch_size == 0:
        backend.cleanup()
        if config.backend == "gpu":
            memory_plan.require_fit()
        backend = create_backend("cpu", config.max_gpu_memory_gb)

    xp = backend.xp
    _report(progress, 0.01, f"正在准备 {backend.name.upper()} 数据")
    _check_cancel(cancelled)

    try:
        host_phase = np.ascontiguousarray(np.where(valid_cpu, phase_cpu, 0.0))
        phase = xp.asarray(host_phase, dtype=xp.float32) if xp is np else xp.asarray(host_phase, dtype=xp.float32, blocking=True)
        valid = xp.ascontiguousarray(xp.asarray(valid_cpu, dtype=xp.bool_))

        _report(progress, 0.04, "正在计算包裹梯度和质量权重")
        gx, gy, wx, wy = _edge_data(phase, valid, config, xp)
        rhs = _divergence_from_edges(gx, gy, wx, wy, phase.shape, xp)
        rhs[~valid] = xp.float32(0.0)

        # 先按两个坐标轴做快速解包裹，得到低频趋势正确的初值。它本身不是最终算法：
        # 路径依赖造成的误差随后仍由全局加权最小二乘 PCG 校正。
        initial = xp.unwrap(xp.unwrap(phase, axis=1), axis=0).astype(xp.float32)

        solution, iterations, relative_residual = _pcg(
            rhs, wx, wy, valid, initial, config, xp, progress, cancelled
        )
        _check_cancel(cancelled)

        # 投影回与输入相位同余的分支：result - wrapped 始终是 2*pi 的整数倍
        # （float32 舍入误差范围内），同时保留全局最小二乘解确定的连续趋势。
        result_device = solution + _wrap(phase - solution, xp)
        result_device[~valid] = xp.nan
        _report(progress, 0.97, "正在将结果复制回内存")
        result = backend.to_numpy(result_device).astype(np.float32, copy=False)
        _report(progress, 1.0, "解包裹完成")
    finally:
        phase = valid = gx = gy = wx = wy = rhs = initial = solution = result_device = None
        backend.cleanup()

    return UnwrapResult(
        phase=result,
        backend=backend.name,
        iterations=iterations,
        relative_residual=float(relative_residual),
        elapsed_seconds=time.perf_counter() - started,
        valid_pixels=valid_pixels,
        estimated_memory_mb=estimated_bytes / 1024**2,
        input_memory_plan=memory_plan.as_dict() if memory_plan is not None else None,
    )

