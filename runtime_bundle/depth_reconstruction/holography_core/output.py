"""异步图像写入、归一化、标注及比例尺绘制。"""

from __future__ import annotations

from pathlib import Path
from queue import Queue
from threading import Lock, Thread
from typing import Callable, Sequence
import math
import re

from PIL import Image, ImageDraw, ImageFont

from .backend import _array_module, _as_float, _as_host, np
from .config import ReconstructionConfig


_FOOTER_HEIGHT = 40
_PHASE_PALETTE = np.rint(np.stack([
    np.interp(np.arange(257), np.linspace(0, 256, 7), channel)
    for channel in np.array([
        (0, 46, 255), (0, 170, 255), (0, 255, 211), (45, 255, 163),
        (175, 255, 30), (255, 190, 0), (255, 49, 0),
    ]).T
], axis=-1)).astype(np.uint8)


def group_accepted_particles_by_focus_depth(
    particles: Sequence[dict[str, object]], decimals: int = 4
) -> dict[float, list[dict[str, object]]]:
    """按最终细扫焦深分组，只保留可实际标注的已接受颗粒。"""

    groups: dict[float, list[dict[str, object]]] = {}
    for particle in particles:
        if not particle.get("accepted") or "focused_bbox_xyxy_px" not in particle:
            continue
        depth = round(float(particle["depth_mm"]), decimals)
        groups.setdefault(depth, []).append(particle)
    return groups


# ============================== 显示映射与图像输出 ==============================
# 目的：把浮点物理量稳健映射为 8/16 位图片，并绘制深度、清晰度、颗粒框和比例尺。
# 百分位映射可在 GPU 完成；编码和文字绘制交给 PIL，因此最后一步必须回到 CPU。
class AsyncImageWriter:
    """Use a bounded queue to overlap image encoding and propagation."""

    _STOP = object()

    def __init__(self, max_pending: int = 4, workers: int = 1):
        if min(max_pending, workers) < 1:
            raise ValueError("异步写盘队列长度和线程数必须为正整数")
        self._queue: Queue[object] = Queue(maxsize=max_pending)
        self._error: BaseException | None = None
        self._error_lock = Lock()
        self._closed = False
        self._threads = [Thread(target=self._worker, name=f"holography-png-writer-{index}",
                                daemon=True) for index in range(workers)]
        for thread in self._threads:
            thread.start()

    def _worker(self) -> None:
        while True:
            task = self._queue.get()
            try:
                if task is self._STOP:
                    return
                function, args, kwargs = task
                if self._error is None:
                    function(*args, **kwargs)
            except BaseException as exc:  # 由主线程在 close/下一次 submit 时重新抛出。
                with self._error_lock:
                    if self._error is None:
                        self._error = exc
            finally:
                self._queue.task_done()

    def submit(self, function: Callable[..., object], /, *args, **kwargs) -> None:
        if self._closed:
            raise RuntimeError("异步写盘器已经关闭")
        if self._error is not None:
            raise RuntimeError("后台 PNG 写盘失败") from self._error
        self._queue.put((function, args, kwargs))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for _ in self._threads:
            self._queue.put(self._STOP)
        self._queue.join()
        for thread in self._threads:
            thread.join()
        if self._error is not None:
            raise RuntimeError("后台 PNG 写盘失败") from self._error

    def __enter__(self) -> "AsyncImageWriter":
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        self.close()
        return False


def normalize_for_save(
    image: np.ndarray,
    low_percentile: float,
    high_percentile: float,
    bit_depth: int,
    *,
    fixed_range: tuple[float, float] | None = None,
) -> np.ndarray:
    """按百分位或固定数值范围将浮点数据编码为 uint8/uint16。"""

    xp = _array_module(image)
    data = xp.asarray(image)
    valid = xp.isfinite(data)
    if fixed_range is None:
        finite = data[valid]
        if finite.size == 0:
            raise ValueError("重建结果没有有限数值")
        low, high = (_as_float(value) for value in xp.percentile(finite, [low_percentile, high_percentile]))
        if high <= low:
            high = low + 1.0
        scaled = xp.clip((data - low) / (high - low), 0.0, 1.0)
    else:
        if not bool(_as_float(xp.any(valid))):
            raise ValueError("重建结果没有有限数值")
        low, high = fixed_range
        scaled = data.astype(xp.float64, copy=True)
        xp.clip(scaled, low, high, out=scaled)
        scaled[~valid] = low
        scaled -= low
        scaled /= high - low
    if bit_depth == 8:
        mapped = xp.rint(scaled * 255).astype(xp.uint8)
    else:
        mapped = xp.rint(scaled * 65535).astype(xp.uint16)
    return _as_host(mapped)


def map_png(
    image: np.ndarray,
    config: ReconstructionConfig,
    *,
    bit_depth: int | None = None,
    wrapped_phase: bool = False,
) -> np.ndarray:
    """使用重建配置编码灰度图，包裹相位在固定模式下采用完整弧度范围。"""
    return normalize_for_save(
        image, config.display_low_percentile, config.display_high_percentile,
        config.save_bit_depth if bit_depth is None else bit_depth,
        fixed_range=config.png_fixed_range(wrapped_phase=wrapped_phase),
    )


def save_image(path: str | Path, array: np.ndarray) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if array.dtype == np.uint16:
        image = Image.fromarray(array)
    elif array.dtype == np.uint8:
        image = Image.fromarray(array, mode="L")
    else:
        raise ValueError(f"只能保存 uint8/uint16 数组，当前为 {array.dtype}")
    image.save(destination)


def save_particle_crop(path, plane, contour, measurement_window, low_percentile, high_percentile,
                       bit_depth, *, fixed_range=None):
    """Keep native particle pixels and blank the outside of its tight contour."""
    (left, top, right, bottom), mask = contour
    x0, y0, x1, y1 = measurement_window
    x0, y0 = min(x0, left), min(y0, top)
    x1, y1 = max(x1, right), max(y1, bottom)
    display = normalize_for_save(
        plane[y0:y1, x0:x1], low_percentile, high_percentile, bit_depth, fixed_range=fixed_range,
    )
    crop = display[top-y0:bottom-y0, left-x0:right-x0]
    crop[~mask] = np.iinfo(crop.dtype).max
    save_image(path, crop)
    # Preserve the segmentation itself; a white-background preview cannot recover it.
    mask_path = Path(path).with_name(Path(path).stem + "_mask.npy")
    np.save(mask_path, np.asarray(mask, dtype=np.uint8), allow_pickle=False)


def publish_particle_crops(staging: Path, destination: Path) -> None:
    """Publish this frame's crops and remove stale program-generated crops."""
    destination.mkdir(parents=True, exist_ok=True)
    names = set()
    for path in staging.iterdir():
        path.replace(destination / path.name)
        names.add(path.name)
    for path in destination.iterdir():
        if path.name not in names and re.fullmatch(r"particle_[0-9]{4,}_focus(?:\.png|_mask\.npy)", path.name) and path.is_file():
            path.unlink()


def save_reconstructed_image(
    path: str | Path,
    array: np.ndarray,
    pixel_size_um: float,
    scale_bar_enabled: bool = True,
    scale_bar_fraction: float = 0.1,
) -> None:
    """保持 8/16 位像素精度保存重建图，并按需绘制物理比例尺。"""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if array.dtype not in {np.dtype(np.uint8), np.dtype(np.uint16)}:
        raise ValueError(f"只能保存 uint8/uint16 数组，当前为 {array.dtype}")
    image = Image.fromarray(array)
    if scale_bar_enabled:
        image = _add_output_footer(image, pixel_size_um, scale_bar_fraction)
    image.save(destination)


def render_phase_preview(
    plane: np.ndarray, config: ReconstructionConfig, *, wrapped: bool = False,
) -> Image.Image:
    """将单个弧度相位平面上色，并在底框绘制相位与物理长度图例。"""

    valid = np.isfinite(plane)
    rgb = np.full((*plane.shape, 3), 30, dtype=np.uint8)
    finite = plane[valid]
    ticks = []
    if finite.size:
        if wrapped and config.png_fixed_max is not None:
            low, center, high = -math.pi, 0.0, math.pi
        else:
            low_pct, high_pct = config.display_low_percentile, config.display_high_percentile
            low, center, high = np.percentile(finite, [low_pct, (low_pct + high_pct) / 2, high_pct])
            if low == center:
                low = finite.min()
            if high == center:
                high = finite.max()
        ticks = [(128, center)]
        if low < center:
            ticks.insert(0, (0, low))
        if center < high:
            ticks.append((256, high))
        colors, values = zip(*ticks)
        indices = np.rint(np.interp(finite, values, colors)).astype(np.intp)
        rgb[valid] = _PHASE_PALETTE[indices]

    return _add_output_footer(
        Image.fromarray(rgb),
        config.pixel_size_um if config.scale_bar_enabled else None,
        config.scale_bar_fraction,
        ticks,
    )


def save_phase_preview(path: Path, plane: np.ndarray, config: ReconstructionConfig) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    render_phase_preview(plane, config, wrapped=True).save(path)


def save_annotated_plane(
    path: str | Path,
    plane: np.ndarray,
    z_mm: float,
    normalized_clarity: float,
    focus_score: float,
    low_percentile: float,
    high_percentile: float,
    pixel_size_um: float,
    scale_bar_enabled: bool,
    scale_bar_fraction: float,
    focused_particles: Sequence[dict[str, object]] = (),
    absolute_tenengrad_score: float | None = None,
    absolute_tenengrad_threshold: float | None = None,
    *,
    fixed_range: tuple[float, float] | None = None,
) -> None:
    """保存清晰平面，并用紧贴轮廓的绿色框标注已接受颗粒。"""

    mapped = normalize_for_save(plane, low_percentile, high_percentile, 8, fixed_range=fixed_range)
    image = Image.fromarray(mapped).convert("RGB")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except OSError:
        font = ImageFont.load_default(size=18)
    line1 = f"Clear particle plane | Depth: {z_mm:+.4f} mm"
    if absolute_tenengrad_score is not None and absolute_tenengrad_threshold is not None:
        line2 = (
            f"Tenengrad: {absolute_tenengrad_score:.6e} | "
            f"Threshold: {absolute_tenengrad_threshold:.6e} | "
            f"Focused particles: {len(focused_particles)}"
        )
    else:
        line2 = (
            f"Particle clarity: {normalized_clarity * 100.0:.1f}% | "
            f"Focus score: {focus_score:.6e} | Focused particles: {len(focused_particles)}"
        )
    # 黑色实心标题栏可在明亮干涉条纹上保持可读；标签只使用 ASCII，确保系统缺少
    # 外部字体时 Pillow 内置字体仍可正常绘制。
    draw.rectangle((0, 0, image.width, 60), fill=(0, 0, 0))
    draw.text((10, 6), line1, fill=(255, 255, 255), font=font)
    draw.text((10, 32), line2, fill=(255, 255, 255), font=font)
    box_width = max(2, int(round(min(image.size) / 500.0)))
    for particle in focused_particles:
        bbox = particle.get("focused_bbox_xyxy_px")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        x0, y0, x1, y1 = (int(value) for value in bbox)
        x0 = min(max(0, x0), image.width - 1)
        y0 = min(max(0, y0), image.height - 1)
        x1 = min(max(x0 + 1, x1), image.width)
        y1 = min(max(y0 + 1, y1), image.height)
        # Pillow 矩形描边向内绘制，因此轮廓外安全边距仍位于完整颗粒外部。这里不做
        # 重叠抑制，相邻独立颗粒的标注框允许相交。
        draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline=(0, 255, 0), width=box_width)
        particle_id = particle.get("particle_id")
        if particle_id is not None:
            label_y = y0 - 18 if y0 >= 78 else min(image.height - 18, y1 + 2)
            draw.text((x0 + 2, label_y), f"P{particle_id}", fill=(0, 255, 0), font=font)
    if scale_bar_enabled:
        image = _add_output_footer(image, pixel_size_um, scale_bar_fraction)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination)


def _nice_scale_length_um(target_um: float) -> float:
    """选择接近目标长度且便于阅读的 1–9×10^n 比例尺长度。"""

    if target_um <= 0:
        raise ValueError("长度图例的物理长度必须大于 0")
    exponent = math.floor(math.log10(target_um))
    candidates = [
        multiplier * 10.0**power
        for power in range(exponent - 1, exponent + 2)
        for multiplier in range(1, 10)
    ]
    return min(candidates, key=lambda value: abs(value - target_um))


def scale_bar_geometry(
    image_width_px: int, pixel_size_um: float, fraction: float = 0.1
) -> tuple[int, float, str]:
    """返回比例尺像素长度、物理微米长度和可直接绘制的英文单位标签。"""

    if image_width_px <= 0 or pixel_size_um <= 0:
        raise ValueError("长度图例需要有效的图像宽度和像元尺寸")
    target_um = image_width_px * fraction * pixel_size_um
    length_um = _nice_scale_length_um(target_um)
    length_px = max(1, int(round(length_um / pixel_size_um)))
    if length_um >= 1000:
        label = f"{length_um / 1000:g} mm"
    elif length_um >= 1:
        label = f"{length_um:g} um"
    else:
        label = f"{length_um * 1000:g} nm"
    return length_px, length_um, label


def _draw_scale_bar(draw, width, bar_px, label, font, color):
    """在底框右端绘制长度标尺，返回为其保留区域的左边界。"""
    margin = max(8, width // 60)
    half_label = math.ceil(font.getlength(label) / 2)
    right = width - margin - max(0, half_label - bar_px // 2)
    left = right - bar_px
    center = (left + right) // 2
    boundary = min(left - 1, center - half_label)
    if boundary < margin:
        return width
    draw.line((left, 12, right, 12), fill=color, width=3)
    for x in (left, right):
        draw.line((x, 7, x, 17), fill=color, width=3)
    draw.text((center, 22), label, font=font, fill=color, anchor="mt")
    return boundary


def _add_output_footer(image, pixel_size_um, fraction, phase_ticks=()):
    width, height = image.size
    color_image = image.mode == "RGB"
    footer = Image.new("RGB" if color_image else "L", (width, _FOOTER_HEIGHT))
    draw = ImageDraw.Draw(footer)
    draw.rectangle(
        (0, 0, width - 1, _FOOTER_HEIGHT - 1),
        fill=(245, 246, 248) if color_image else 246,
        outline=(193, 198, 206) if color_image else 198,
    )
    try:
        font = ImageFont.truetype("arial.ttf", 14)
    except OSError:
        font = ImageFont.load_default(size=14)

    boundary = width
    if pixel_size_um is not None:
        bar_px, _, label = scale_bar_geometry(width, pixel_size_um, fraction)
        boundary = _draw_scale_bar(
            draw, width, bar_px, label, font, (0, 50, 210) if color_image else 35
        )
    has_length_bar = boundary < width
    if phase_ticks:
        for precision in range(4, 18):
            labels = [f"{value:.{precision}g}" for _, value in phase_ticks]
            if len(set(labels)) == len(labels):
                break
        halves = [math.ceil(font.getlength(label) / 2) for label in labels]
        gap = max((a + b + 6 for a, b in zip(halves, halves[1:])), default=0)
        minimum = max(35, gap * (len(labels) - 1) + 1)
        x0 = 8 + halves[0]
        unit_gap = halves[-1] + 8
        available = boundary - x0 - unit_gap - math.ceil(font.getlength("rad")) - 12
        target = min(240, round(width * 0.23)) if len(labels) > 1 else 45
        span = min(available, max(minimum + 1, target))
        if span % 2 == 0:
            span -= 1
        if span >= minimum:
            first, last = phase_ticks[0][0], phase_ticks[-1][0]
            indices = np.rint(np.linspace(first, last, span)).astype(np.intp)
            gradient = np.broadcast_to(_PHASE_PALETTE[indices], (9, span, 3))
            footer.paste(Image.fromarray(gradient), (x0, 7))
            for (index, _), label in zip(phase_ticks, labels):
                ratio = (index - first) / (last - first) if first != last else 0.5
                x = x0 + round((span - 1) * ratio)
                draw.line((x, 16, x, 20), fill=(35, 40, 48))
                draw.text((x, 22), label, font=font, fill=(35, 40, 48), anchor="mt")
            draw.text((x0 + span - 1 + unit_gap, 22), "rad", font=font, fill=(35, 40, 48), anchor="lt")
        elif not has_length_bar:
            return image
    elif not has_length_bar:
        return image

    if image.mode == "I;16":
        footer = Image.fromarray(np.asarray(footer, dtype=np.uint16) * 257)
    canvas = Image.new(image.mode, (width, height + _FOOTER_HEIGHT))
    canvas.paste(image)
    canvas.paste(footer, (0, height))
    return canvas


def safe_depth_name(z_mm: float) -> str:
    sign = "p" if z_mm >= 0 else "m"
    return f"z_{sign}{abs(z_mm):010.4f}mm"



