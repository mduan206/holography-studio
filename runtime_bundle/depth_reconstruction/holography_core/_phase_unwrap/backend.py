"""Backend adapter for the bundled phase solver in the reconstruction worker."""

from dataclasses import dataclass
from typing import Any

from workspace_gpu import available_cupy_memory_bytes
from workspace_image import ImageInfo, plan_image_memory

from ..backend import cp, np


@dataclass(slots=True)
class ArrayBackend:
    xp: Any
    name: str

    @property
    def is_gpu(self) -> bool:
        return self.name == "gpu"

    def to_numpy(self, array) -> np.ndarray:
        return self.xp.asnumpy(array) if self.is_gpu else np.asarray(array)

    def cleanup(self) -> None:
        if self.is_gpu:
            self.xp.get_default_memory_pool().free_all_blocks()

    def available_bytes(self) -> int:
        return available_cupy_memory_bytes(self.xp)


def create_backend(requested: str, _max_gpu_memory_gb: float) -> ArrayBackend:
    # The reconstruction worker has already selected its CUDA device and
    # configured the shared pool. Keep that device and budget during PCG.
    return ArrayBackend(np, "cpu") if requested == "cpu" else ArrayBackend(cp, "gpu")


def estimate_working_memory_bytes(shape: tuple[int, int]) -> int:
    plan = plan_image_memory(ImageInfo(*shape), 0, stage="phase PCG",
                             bytes_per_pixel=96, safety_factor=1.0)
    return plan.per_item_bytes
