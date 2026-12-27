"""Camera-independent image geometry and GPU work estimates.

No CUDA imports, GUI state, working-directory assumptions or image resizing.
File bytes, decoded bytes and algorithm working bytes are separate quantities.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path


@dataclass(frozen=True)
class ImageInfo:
    height: int
    width: int
    channels: int = 1
    frames: int = 1
    dtype: str = "float32"
    itemsize: int = 4
    source: str | None = None
    file_bytes: int | None = None

    def __post_init__(self):
        for name in ("height", "width", "channels", "frames", "itemsize"):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) != value or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")

    @property
    def decoded_bytes(self):
        return self.height * self.width * self.channels * self.frames * self.itemsize

    def as_dict(self):
        return {**asdict(self), "decoded_bytes": self.decoded_bytes}


def describe_array(array, layout="HW") -> ImageInfo:
    """Inspect NumPy/CuPy/Torch metadata without copying or uploading pixels.

    Layout is explicit for stacks/tensors: HW, HWC, CHW, NHW, NCHW or NHWC.
    A 3D stack must never be guessed to be a colour image.
    """
    axes = {"HW": "HW", "HWC": "HWC", "CHW": "CHW", "NHW": "NHW",
            "NCHW": "NCHW", "NHWC": "NHWC"}
    if layout not in axes or len(array.shape) != len(layout):
        raise ValueError(f"Image layout {layout!r} does not match shape {array.shape}")
    dims = dict(zip(layout, map(int, array.shape)))
    itemsize = array.element_size() if hasattr(array, "element_size") else array.dtype.itemsize
    return ImageInfo(dims["H"], dims["W"], dims.get("C", 1), dims.get("N", 1),
                     str(array.dtype), int(itemsize))


def inspect_image(path, layout=None) -> ImageInfo:
    """Read image headers (or a memory-mapped NPY); do not decode a full image."""
    import numpy as np
    from PIL import Image
    path = Path(path).expanduser().resolve()
    size = path.stat().st_size
    if path.suffix.lower() == ".npy":
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if layout is None and array.ndim != 2:
            raise ValueError("A non-2D NPY input requires an explicit image layout")
        info = describe_array(array, layout or "HW")
        return ImageInfo(info.height, info.width, info.channels, info.frames,
                         info.dtype, info.itemsize, str(path), size)
    with Image.open(path) as image:
        # Palette images are decoded as indices here; adapters record their
        # actual converted tensor separately. EXIF rotation is not applied.
        dtype = ("uint16" if image.mode.startswith("I;16") else
                 "int32" if image.mode == "I" else
                 "float32" if image.mode == "F" else "uint8")
        return ImageInfo(image.height, image.width, len(image.getbands()),
                         getattr(image, "n_frames", 1), dtype, np.dtype(dtype).itemsize,
                         str(path), size)


@dataclass(frozen=True)
class ImageMemoryPlan:
    image: ImageInfo
    stage: str
    processing_shape: tuple[int, int]
    available_bytes: int
    per_item_bytes: int
    fixed_bytes: int
    requested_batch: int
    batch_size: int

    @property
    def estimated_bytes(self):
        return self.fixed_bytes + self.per_item_bytes * self.batch_size

    def require_fit(self):
        if self.batch_size < 1:
            needed = self.fixed_bytes + self.per_item_bytes
            raise MemoryError(
                f"{self.stage}: input {self.image.width}x{self.image.height} "
                f"({self.image.dtype}, {self.image.channels} channels); processing "
                f"{self.processing_shape[1]}x{self.processing_shape[0]} needs an estimated "
                f"{needed / 1024**3:.3f} GiB for one item, "
                f"available {self.available_bytes / 1024**3:.3f} GiB. "
                "Use a supported smaller tile/batch, CPU, or free GPU memory.")
        return self

    def as_dict(self):
        return {**asdict(self), "image": self.image.as_dict(),
                "estimated_bytes": self.estimated_bytes,
                "estimate_is_hard_guarantee": False}


def plan_image_memory(image: ImageInfo, available_bytes: int, *, stage: str,
                      bytes_per_pixel: float, requested_batch: int = 1,
                      processing_shape=None, fixed_bytes: int = 0,
                      safety_factor: float = 1.25) -> ImageMemoryPlan:
    """Plan against current free allocator capacity, after resident model/state.

    bytes_per_pixel describes the algorithm's *working* representation, not the
    compressed file or sensor dtype. Full-grid algorithms must pass their padded
    FFT size; neural adapters pass the actual tile/network input size.
    """
    if (not math.isfinite(bytes_per_pixel) or bytes_per_pixel <= 0 or
            not math.isfinite(safety_factor) or safety_factor < 1):
        raise ValueError("Working bytes must be positive and safety_factor >= 1")
    if int(requested_batch) != requested_batch or requested_batch < 1:
        raise ValueError("requested_batch must be a positive integer")
    if available_bytes < 0 or fixed_bytes < 0:
        raise ValueError("Memory capacities must be nonnegative")
    shape = tuple(processing_shape or (image.height, image.width))
    if len(shape) != 2 or any(int(n) != n or n < 1 for n in shape):
        raise ValueError("processing_shape must contain two positive integers")
    shape = tuple(map(int, shape))
    per_item = math.ceil(math.prod(shape) * bytes_per_pixel * safety_factor)
    batch = min(int(requested_batch), max(0, (int(available_bytes) - int(fixed_bytes)) // per_item))
    return ImageMemoryPlan(image, stage, shape, int(available_bytes), per_item,
                           int(fixed_bytes), int(requested_batch), batch)
