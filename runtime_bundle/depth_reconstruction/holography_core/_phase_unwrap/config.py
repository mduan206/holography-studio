"""算法配置与参数校验。

界面层只负责收集文本；所有真正影响计算的约束集中在这里，便于脚本调用和单元测试
得到与 GUI 完全一致的行为。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(slots=True)
class UnwrapConfig:
    """二维加权最小二乘相位解包裹参数。"""

    backend: str = "auto"  # auto / gpu / cpu
    max_gpu_memory_gb: float = 22.0
    max_iterations: int = 2000
    tolerance: float = 1.0e-5
    quality_mode: str = "curvature"  # curvature / uniform
    quality_scale: float = 1.0
    min_weight: float = 0.03
    progress_interval: int = 25

    def validate(self) -> None:
        """尽早报告参数错误，避免计算到一半才失败。"""

        if self.backend not in {"auto", "gpu", "cpu"}:
            raise ValueError("计算后端必须是 auto、gpu 或 cpu")
        if not 0.25 <= self.max_gpu_memory_gb <= 22.0:
            raise ValueError("显存预算必须在 0.25～22.0 GiB 之间（含运行时预留）")
        if self.max_iterations < 1:
            raise ValueError("最大迭代次数必须大于 0")
        if not 0.0 < self.tolerance < 1.0:
            raise ValueError("收敛容差必须在 0～1 之间")
        if self.quality_mode not in {"curvature", "uniform"}:
            raise ValueError("质量权重模式必须是 curvature 或 uniform")
        if self.quality_scale <= 0.0:
            raise ValueError("质量尺度必须大于 0")
        if not 0.0 <= self.min_weight <= 1.0:
            raise ValueError("最小权重必须在 0～1 之间")
        if self.progress_interval < 1:
            raise ValueError("进度更新间隔必须大于 0")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

