"""Portable depth reconstruction GPU budgets, adapted to free laptop VRAM.

22 GiB is the process budget, including a 1.5 GiB allowance for CUDA libraries
and allocations outside the framework pools. It is not a driver-enforced quota.
Independent processes must not run large GPU jobs concurrently.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from threading import RLock
from collections import deque
from contextlib import contextmanager

WORKSPACE = Path(__file__).resolve().parent
# Keep compiled kernels and library settings portable with the workspace.
_cache_root = Path(os.environ.get("PROCESSING_PROGRAM_CACHE_DIR") or (
    Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "ProcessingProgram" / "cache"
    if getattr(sys, "frozen", False) else WORKSPACE / ".runtime_cache"))
os.environ.setdefault("CUPY_CACHE_DIR", str(_cache_root / "cupy"))
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(_cache_root / "torch"))
os.environ.setdefault("YOLO_CONFIG_DIR", str(_cache_root / "ultralytics"))
for _cache_variable in ("CUPY_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "YOLO_CONFIG_DIR"):
    Path(os.environ[_cache_variable]).mkdir(parents=True, exist_ok=True)

# PyTorch bundles CUDA 12 DLLs; CuPy uses NVIDIA's CUDA 13 wheels. Register
# their directory explicitly so CuPy's lazy cuFFT import works after torch.
# Keep handles alive: closing an AddDllDirectory handle removes the directory.
_dll_handles = []
if sys.platform == "win32":
    _cuda_roots = [Path(sys.prefix) / "Lib" / "site-packages"]
    if getattr(sys, "frozen", False):
        _cuda_roots.insert(0, Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent)))
    _cuda_bin = next((root / "nvidia" / "cu13" / "bin" for root in _cuda_roots
                      if (root / "nvidia" / "cu13" / "bin").is_dir()),
                     _cuda_roots[0] / "nvidia" / "cu13" / "bin")
    for _dll_dir in (_cuda_bin, _cuda_bin / "x86_64"):
        if _dll_dir.is_dir():
            _dll_handles.append(os.add_dll_directory(str(_dll_dir)))
    # cuda-pathfinder reuses already-loaded libraries. Torch's NVRTC 12.8
    # cannot compile CUDA 13 headers, so make the matching major version
    # available before CuPy resolves its compiler/runtime (both DLLs coexist).
    import ctypes
    for _dll_name in ("cudart64_13.dll", "nvrtc64_130_0.dll"):
        _dll_path = _cuda_bin / "x86_64" / _dll_name
        if _dll_path.is_file():
            _dll_handles.append(ctypes.WinDLL(str(_dll_path)))

GIB = 1024**3
GPU_MEMORY_LIMIT_BYTES = 22 * GIB
GPU_RUNTIME_RESERVE_BYTES = 1536 * 1024**2
GPU_FFT_PLAN_CACHE_LIMIT_BYTES = 256 * 1024**2
GPU_ARRAY_MEMORY_LIMIT_BYTES = (
    GPU_MEMORY_LIMIT_BYTES - GPU_RUNTIME_RESERVE_BYTES - GPU_FFT_PLAN_CACHE_LIMIT_BYTES
)
_lock = RLock()
_hybrid = False
_process_budget_gib = 22.0


def limit_process_gpu_budget(total_budget_gib: float) -> None:
    """Set an inherited worker ceiling before allocation; later callers cannot enlarge it."""
    global _process_budget_gib
    if not math.isfinite(total_budget_gib) or not .25<=total_budget_gib<=22.:
        raise ValueError("GPU budget must be between 0.25 and 22 GiB")
    with _lock:
        _process_budget_gib = min(_process_budget_gib,float(total_budget_gib))


def enable_hybrid_budget() -> None:
    """Reserve separate pools for simultaneous CuPy reconstruction and YOLO.

    16 GiB CuPy + 4.25 GiB torch + .25 GiB FFT + 1.5 GiB runtime = 22 GiB.
    Call before constructing either backend. The smaller budget persists for
    the process lifetime so a later frame cannot restore two full-size pools.
    """
    global _hybrid
    with _lock:
        _hybrid = True
        cp = sys.modules.get("cupy")
        if cp is not None and cp.cuda.is_available():
            configure_cupy(cp)
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_initialized():
            configure_torch(torch.cuda.current_device())


def pool_budget_bytes(kind: str, total_budget_gib: float = 22.0) -> int:
    """Compute a framework budget without importing CUDA libraries."""
    if not math.isfinite(total_budget_gib) or not 0.25 <= total_budget_gib <= 22.0:
        raise ValueError("GPU budget must be between 0.25 and 22 GiB")
    total = int(min(total_budget_gib,_process_budget_gib) * GIB)
    if _hybrid:
        available = total-GPU_RUNTIME_RESERVE_BYTES-GPU_FFT_PLAN_CACHE_LIMIT_BYTES
        if available<=0:
            available = int(total*.75)
        torch_share = available*17//81
        if kind=="torch":
            return torch_share
        if kind=="cupy":
            return available-torch_share
        raise ValueError(f"Unknown GPU allocator: {kind}")
    if kind == "torch":
        available = total - GPU_RUNTIME_RESERVE_BYTES
        return available if available > 0 else int(total * 0.75)
    if kind == "cupy":
        available = total - GPU_RUNTIME_RESERVE_BYTES - GPU_FFT_PLAN_CACHE_LIMIT_BYTES
        # Small user budgets retain a proportional reserve instead of going negative.
        if available <= 0:
            available = int(total * 0.75)
        return available
    raise ValueError(f"Unknown GPU allocator: {kind}")


def configure_torch(device=None) -> int:
    """Limit the torch caching allocator; retain CPU and explicit-device support."""
    import torch

    if device is not None and str(device).lower() in {"cpu", "mps"}:
        return 0
    if not torch.cuda.is_available():
        return 0
    if device is None or str(device) in {"auto", "cuda", ""}:
        index = torch.cuda.current_device()
    elif isinstance(device, int) or str(device).isdigit():
        index = int(device)
    else:
        parsed = torch.device(device)
        if parsed.type != "cuda":
            return 0
        index = parsed.index if parsed.index is not None else torch.cuda.current_device()
    with _lock:
        # Another framework may be active in the same process. Never allow two
        # independent full-size allocators when both libraries have been loaded.
        cp = sys.modules.get("cupy")
        if cp is not None and cp.cuda.is_available():
            if not _hybrid:
                enable_hybrid_budget()
        total = int(torch.cuda.get_device_properties(index).total_memory)
        budget = min(pool_budget_bytes("torch"), max(1, total - GPU_RUNTIME_RESERVE_BYTES))
        if torch.cuda.memory_reserved(index) > budget:
            torch.cuda.empty_cache()
            if torch.cuda.memory_allocated(index) > budget:
                raise MemoryError("Live PyTorch tensors exceed the shared GPU budget; finish the active task first")
        torch.cuda.set_per_process_memory_fraction(budget / total, index)
        return budget


def laptop_memory_policy(total_bytes: int, free_bytes: int, cached_bytes: int = 0) -> dict:
    """Budget from physical VRAM and current free VRAM, including display use."""
    reserve = min(1536 * 1024**2, max(512 * 1024**2, int(total_bytes * .20)))
    fft_cache = min(256 * 1024**2, max(32 * 1024**2, int(total_bytes * .025)))
    ceiling = min(GPU_MEMORY_LIMIT_BYTES, int(total_bytes * .80))
    available = min(ceiling, int(free_bytes) + int(cached_bytes))
    arrays = max(0, available - reserve - fft_cache)
    return {"array_bytes": arrays, "reserve_bytes": reserve,
            "fft_cache_bytes": fft_cache, "process_ceiling_bytes": ceiling}


def configure_cupy(cp, total_budget_gib: float = 22.0, *, adaptive: bool = True) -> int:
    """Adapt the allocator to laptop VRAM instead of assuming a desktop card."""
    with _lock:
        pool = cp.get_default_memory_pool()
        free, total = cp.cuda.runtime.memGetInfo()
        fft_cache = GPU_FFT_PLAN_CACHE_LIMIT_BYTES
        ceiling = max(1, int(total) - GPU_RUNTIME_RESERVE_BYTES - fft_cache)
        if adaptive:
            policy = laptop_memory_policy(int(total), int(free), pool.free_bytes())
            ceiling = policy["array_bytes"]
            fft_cache = policy["fft_cache_bytes"]
        budget = min(ceiling, pool_budget_bytes("cupy", total_budget_gib))
        if budget < 128 * 1024**2:
            raise MemoryError("GPU 可用显存不足；关闭其他占用显存的程序，或选择 cpu 后端。")
        if pool.used_bytes() > budget:
            raise MemoryError("Live CuPy arrays exceed the GPU budget")
        if pool.total_bytes() > budget:
            pool.free_all_blocks()
        pool.set_limit(size=budget)
        cp.cuda.set_allocator(pool.malloc)
        cache = cp.fft.config.get_plan_cache()
        cache.set_memsize(fft_cache)
        cache.set_size(8)
        return budget


def available_cupy_memory_bytes(cp, headroom_bytes: int = 128 * 1024**2) -> int:
    """Workspace capacity, considering both allocator caps and other processes."""
    pool = cp.get_default_memory_pool()
    free, total = cp.cuda.runtime.memGetInfo()
    limit = pool.get_limit() or int(total)
    available = min(int(limit) - pool.used_bytes(), int(free) + pool.free_bytes())
    return max(0, int(available) - int(headroom_bytes))


def release_cupy_work_cache(cp):
    """Release this worker's finished FFT work and unused pool blocks only."""
    cp.cuda.get_current_stream().synchronize()
    cp.fft.config.get_plan_cache().clear()
    cp.get_default_memory_pool().free_all_blocks()


def fft_call(xp, operation, *args, **kwargs):
    """Keep bounded plan caching without rejecting large/prime-size FFT grids.

    CuPy raises on cache insertion even when the FFT work area was allocated
    successfully. Retry only that error with caching disabled on this thread
    and device; real allocation failures propagate to the caller's OOM policy.
    Never resize the image or lift the array allocator limit.
    """
    function = getattr(xp.fft, operation)
    try:
        return function(*args, **kwargs)
    except RuntimeError as exc:
        if str(exc).strip().lower().rstrip(".") != "the plan memsize is too large":
            raise
        if not hasattr(xp.fft, "config"):
            raise
        exc.__traceback__ = None  # release the rejected plan/work area before retry
    cache = xp.fft.config.get_plan_cache()
    size = cache.get_size()
    cache.set_size(0)
    try:
        result = function(*args, **kwargs)
        # The uncached plan may own the FFT work area; finish before it can be
        # released/reused and before restoring the normal cache policy.
        xp.cuda.get_current_stream().synchronize()
        return result
    finally:
        cache.set_size(size)


def available_torch_memory_bytes(device=None, headroom_bytes: int = 256 * 1024**2) -> int:
    """Conservative capacity for inference buffers under the current torch quota."""
    import torch
    selected = torch.device(device or "cuda")
    if selected.type != "cuda":
        return 0
    if selected.index is None:
        selected = torch.device("cuda", torch.cuda.current_device())
    free, total = torch.cuda.mem_get_info(selected)
    limit = int(torch.cuda.get_per_process_memory_fraction(selected) * total)
    allocated = torch.cuda.memory_allocated(selected)
    cached = torch.cuda.memory_reserved(selected) - allocated
    return max(0, min(limit - allocated, int(free) + cached) - int(headroom_bytes))


def preflight_torch_batch(tensor, device, *, stage, bytes_per_pixel=4096,
                          layout="NCHW", processing_shape=None):
    """Check the actual NCHW batch before upload, without changing training semantics."""
    from workspace_image import describe_array, plan_image_memory
    info = describe_array(tensor, layout)
    if str(device) in {"cpu", "mps"}:
        return {"image": info.as_dict(), "stage": stage, "backend": str(device)}
    configure_torch(device)
    plan = plan_image_memory(info, available_torch_memory_bytes(device), stage=stage,
                             bytes_per_pixel=bytes_per_pixel,
                             requested_batch=info.frames,
                             processing_shape=processing_shape).require_fit()
    if plan.batch_size != info.frames:
        raise MemoryError(f"{stage}: {info.width}x{info.height}, batch {info.frames}; "
                          f"estimated safe batch {plan.batch_size}. Reduce the configured "
                          "training/validation batch or crop; it was not silently changed.")
    return plan.as_dict()


@contextmanager
def pinned_tensor_uploads(device, max_pending: int = 2):
    """Bounded async H2D copies with owned pinned sources and completion fences."""
    import torch
    selected = torch.device(device)
    if max_pending<1:
        raise ValueError("max_pending must be positive")
    pending = deque()

    def upload(source):
        if selected.type!="cuda" or source.device.type!="cpu":
            return source.to(selected)
        while len(pending)>=max_pending:
            event,owned = pending.popleft()
            event.synchronize()
        # Copy into owned storage even if the caller already provided pinned
        # memory: the caller may modify its source as soon as upload returns.
        owned = torch.empty_like(source,device="cpu",pin_memory=True,memory_format=torch.contiguous_format)
        owned.copy_(source)
        destination = owned.to(selected,non_blocking=True)
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(selected))
        pending.append((event,owned))
        return destination

    try:
        yield upload
    finally:
        while pending:
            event,owned = pending.popleft()
            event.synchronize()
