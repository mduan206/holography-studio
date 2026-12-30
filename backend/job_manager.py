"""Single-GPU serialized job queue scheduler with Pause/Resume/Cancel and WebSocket telemetry."""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
import json
from pathlib import Path
import threading
import time
import traceback
from typing import Any
import uuid

import psutil
import torch

from backend.inference_engine import WARM_REGISTRY, execute_studio_job
from backend.batch_suite import compact_job_dir
from backend.schemas import JobCreateRequest
from backend.storage import StudioStorage, utc_now_iso


@dataclass
class _JobControl:
    cancel_event: threading.Event = field(default_factory=threading.Event)
    pause_event: threading.Event = field(default_factory=threading.Event)
    started_monotonic: float = 0.0


class TelemetryHub:
    """Thread-safe async WebSocket broadcaster bridging worker threads -> asyncio event loop."""

    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._clients: set[Any] = set()
        self._lock = threading.Lock()

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    async def register(self, ws: Any) -> None:
        with self._lock:
            self._clients.add(ws)

    async def unregister(self, ws: Any) -> None:
        with self._lock:
            self._clients.discard(ws)

    def broadcast_sync(self, event: dict[str, Any]) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        with self._lock:
            clients = list(self._clients)
        if not clients:
            return
        payload = json.dumps(event, ensure_ascii=False)
        for ws in clients:
            asyncio.run_coroutine_threadsafe(self._send_safe(ws, payload), loop)

    async def _send_safe(self, ws: Any, payload: str) -> None:
        try:
            await ws.send_text(payload)
        except Exception:
            await self.unregister(ws)


class SingleGPUJobManager:
    """Serialized single-GPU batch queue supporting pause, resume, cancel, and checkpoint recovery."""

    def __init__(self, storage: StudioStorage, runs_dir: Path, telemetry_hub: TelemetryHub, zslice_service: Any = None):
        self.storage = storage
        self.runs_dir = Path(runs_dir).resolve()
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.hub = telemetry_hub
        self.zslice_service = zslice_service

        self._lock = threading.RLock()
        self._queue: deque[str] = deque()
        self._controls: dict[str, _JobControl] = {}
        self._active_job_id: str | None = None
        self._wake = threading.Event()
        self._shutdown = threading.Event()
        self._worker_thread: threading.Thread | None = None

        # Mark any stale 'running' / 'paused' jobs from a previous crashed process as 'cancelled' (resumable)
        self._recover_interrupted_jobs()

    def _recover_interrupted_jobs(self) -> None:
        for st in ("running", "paused", "queued"):
            for job in self.storage.list_jobs(status=st, limit=500):
                self.storage.update_job(
                    job["job_id"],
                    status="cancelled",
                    current_message="上次服务退出时中断，可点击继续（断点续传）",
                    finished_at=utc_now_iso(),
                )

    def start(self) -> None:
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        self._shutdown.clear()
        self._worker_thread = threading.Thread(target=self._worker_loop, name="holoresnet-gpu-worker", daemon=True)
        self._worker_thread.start()

    def stop(self) -> None:
        self._shutdown.set()
        with self._lock:
            for ctrl in self._controls.values():
                ctrl.pause_event.clear()
                ctrl.cancel_event.set()
        self._wake.set()
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join()

    # -------------------------------------------------------- Public Control --
    def validate_job(self, req: JobCreateRequest) -> JobCreateRequest:
        # Validate input paths exist upfront before queueing
        missing = [p for p in req.images if not Path(p).is_file()]
        if missing:
            raise FileNotFoundError(f"找不到输入全息图文件（共 {len(missing)} 个），示例：{missing[0]}")
        if req.lens_calibration and not Path(req.lens_calibration).is_file():
            raise FileNotFoundError(f"找不到标定文件：{req.lens_calibration}")
        if req.mask_reference and not Path(req.mask_reference).is_file():
            raise FileNotFoundError(f"找不到基底参考帧：{req.mask_reference}")

        # Validate optical group & lens calibration compatibility upfront so a mismatched
        # calibration is caught immediately (HTTP 400) instead of creating a dead failed job.
        try:
            from calibration_profile import resolve_hybrid_optics
            optics = resolve_hybrid_optics(
                req.optics,
                req.optical_magnification,
                req.lens_calibration,
                direction=int(req.all_focus.direction),
            )
        except ValueError as exc:
            cal_info = f"（optics={req.optics}, lens_calibration={req.lens_calibration or 'auto'}）"
            raise ValueError(f"{exc}{cal_info}") from exc
        if optics.profile_path is not None:
            return req.model_copy(update={"lens_calibration": str(optics.profile_path)})
        return req

    def _register_job(self, req: JobCreateRequest, fingerprint: str | None = None) -> dict[str, Any]:
        job_id = f"job_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        first_stem = Path(req.images[0]).stem
        default_name = f"{req.optics}_{req.physical_focus.mode}_{first_stem}_{len(req.images)}f"
        name = (req.name or default_name).strip() or default_name
        output_dir = self.runs_dir / job_id

        req_dict = req.model_dump()
        if fingerprint is not None:
            req_dict["input_fingerprint"] = fingerprint
        return self.storage.create_job(
            job_id=job_id,
            name=name,
            pipeline=req.pipeline,
            optics=req.optics,
            focus_mode=req.physical_focus.mode,
            total_frames=len(req.images),
            output_dir=output_dir,
            config=req_dict,
            tags=req.tags,
        )

    def _enqueue_registered(self, jobs: list[dict[str, Any]]) -> None:
        for job in jobs:
            job_id = job["job_id"]
            self._controls[job_id] = _JobControl()
            self._queue.append(job_id)
            self.hub.broadcast_sync({"type": "job_queued", "job": job})
        if jobs:
            self._wake.set()

    def submit_job(self, req: JobCreateRequest) -> dict[str, Any]:
        req = self.validate_job(req)
        with self._lock:
            job = self._register_job(req)
            self._enqueue_registered([job])
        return job

    def submit_suite(self, requests: list[tuple[JobCreateRequest, str]], *, reuse: bool, **suite_fields: Any):
        created = []
        job_ids = []
        with self._lock:
            with self.storage.transaction():
                matches = self.storage.reusable_jobs({fingerprint for _, fingerprint in requests}) if reuse else {}
                for req, fingerprint in requests:
                    job_id = matches.get(fingerprint)
                    if job_id is None:
                        job = self._register_job(req, fingerprint)
                        created.append(job)
                        job_id = job["job_id"]
                    job_ids.append(job_id)
                suite = self.storage.create_suite(job_ids=job_ids, **suite_fields)
            self._enqueue_registered(created)
        return suite, len(job_ids) - len(created)

    def pause_job(self, job_id: str) -> dict[str, Any]:
        job = self.storage.get_job(job_id, include_detail=False)
        if job is None:
            raise KeyError(f"Job not found: {job_id}")
        with self._lock:
            ctrl = self._controls.get(job_id)
            if self._active_job_id == job_id and ctrl is not None:
                ctrl.pause_event.set()
                self.storage.update_job(job_id, status="paused", current_message="已暂停（等待恢复）")
            elif job["status"] == "queued":
                if ctrl is not None:
                    ctrl.pause_event.set()
                self.storage.update_job(job_id, status="paused", current_message="队列中已暂停")
            else:
                raise ValueError(f"无法暂停状态为 '{job['status']}' 的任务")
        updated = self.storage.get_job(job_id, include_detail=False)
        self.hub.broadcast_sync({"type": "job_status", "job": updated})
        return updated  # type: ignore[return-value]

    def resume_job(self, job_id: str) -> dict[str, Any]:
        job = self.storage.get_job(job_id, include_detail=True)
        if job is None:
            raise KeyError(f"Job not found: {job_id}")
        with self._lock:
            ctrl = self._controls.get(job_id)
            if self._active_job_id == job_id and ctrl is not None and ctrl.pause_event.is_set():
                ctrl.pause_event.clear()
                self.storage.update_job(job_id, status="running", current_message="已恢复执行")
            elif job["status"] == "paused" and job_id in self._queue:
                if ctrl is not None:
                    ctrl.pause_event.clear()
                self.storage.update_job(job_id, status="queued", current_message="已恢复排队")
                self._wake.set()
            elif job["status"] in ("cancelled", "failed", "paused"):
                # Re-enqueue for checkpoint resume from already completed frames!
                self._controls[job_id] = _JobControl()
                self._queue.append(job_id)
                self.storage.update_job(
                    job_id,
                    status="queued",
                    error_message=None,
                    finished_at=None,
                    current_message="已重新加入队列（断点续传）",
                )
                self._wake.set()
            else:
                raise ValueError(f"无法恢复状态为 '{job['status']}' 的任务")
        updated = self.storage.get_job(job_id, include_detail=False)
        self.hub.broadcast_sync({"type": "job_status", "job": updated})
        return updated  # type: ignore[return-value]

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        job = self.storage.get_job(job_id, include_detail=False)
        if job is None:
            raise KeyError(f"Job not found: {job_id}")
        with self._lock:
            ctrl = self._controls.get(job_id)
            if self._active_job_id == job_id and ctrl is not None:
                ctrl.pause_event.clear()
                ctrl.cancel_event.set()
                self.storage.update_job(job_id, current_message="正在停止当前帧...")
            elif job_id in self._queue:
                self._queue = deque(j for j in self._queue if j != job_id)
                if ctrl is not None:
                    ctrl.cancel_event.set()
                self.storage.update_job(
                    job_id,
                    status="cancelled",
                    current_message="已在队列中取消",
                    finished_at=utc_now_iso(),
                )
            elif job["status"] in ("completed", "cancelled", "failed"):
                return job
            else:
                self.storage.update_job(
                    job_id,
                    status="cancelled",
                    current_message="已取消",
                    finished_at=utc_now_iso(),
                )
        updated = self.storage.get_job(job_id, include_detail=False)
        self.hub.broadcast_sync({"type": "job_status", "job": updated})
        return updated  # type: ignore[return-value]

    def get_telemetry(self) -> dict[str, Any]:
        with self._lock:
            active_id = self._active_job_id
            queued = list(self._queue)

        gpu_avail = torch.cuda.is_available()
        gpu_name = None
        vram_alloc = vram_res = vram_total = 0.0
        if gpu_avail:
            try:
                gpu_name = torch.cuda.get_device_name(0)
                vram_alloc = torch.cuda.memory_allocated(0) / (1024 ** 2)
                vram_res = torch.cuda.memory_reserved(0) / (1024 ** 2)
                vram_total = torch.cuda.get_device_properties(0).total_memory / (1024 ** 2)
            except Exception:
                pass

        vm = psutil.virtual_memory()
        return {
            "timestamp": time.time(),
            "active_job_id": active_id,
            "queued_job_ids": queued,
            "gpu_available": gpu_avail,
            "gpu_name": gpu_name,
            "vram_allocated_mb": round(vram_alloc, 1),
            "vram_reserved_mb": round(vram_res, 1),
            "vram_total_mb": round(vram_total, 1),
            "gpu_utilization_pct": None,
            "cpu_percent": psutil.cpu_percent(interval=None),
            "ram_used_gb": round(vm.used / (1024 ** 3), 2),
            "ram_total_gb": round(vm.total / (1024 ** 3), 2),
            "warm_models": WARM_REGISTRY.warm_model_keys(),
            "zslice_cache_size": self.zslice_service.cache_size() if self.zslice_service is not None else 0,
        }

    # --------------------------------------------------------- Worker Loop --
    def _worker_loop(self) -> None:
        while not self._shutdown.is_set():
            next_job_id = None
            with self._lock:
                # Skip paused queued items until resumed
                rotated = 0
                while self._queue and rotated < len(self._queue):
                    cand = self._queue.popleft()
                    ctrl = self._controls.get(cand)
                    if ctrl is not None and ctrl.pause_event.is_set():
                        self._queue.append(cand)
                        rotated += 1
                        continue
                    next_job_id = cand
                    self._active_job_id = cand
                    break

            if next_job_id is None:
                self._wake.wait(timeout=0.5)
                self._wake.clear()
                continue

            try:
                self._run_single_job(next_job_id)
            except Exception:
                traceback.print_exc()
            finally:
                with self._lock:
                    if self._active_job_id == next_job_id:
                        self._active_job_id = None

    def _run_single_job(self, job_id: str) -> None:
        job = self.storage.get_job(job_id, include_detail=True)
        if job is None:
            return
        with self._lock:
            ctrl = self._controls.setdefault(job_id, _JobControl())
            ctrl.started_monotonic = time.perf_counter()

        req_dict = job["config"]
        output_dir = Path(job["output_dir"])
        stop_requested = ()

        self.storage.update_job(
            job_id,
            status="running",
            started_at=job.get("started_at") or utc_now_iso(),
            current_message="正在准备 GPU 推理引擎...",
            error_message=None,
        )
        self.hub.broadcast_sync({"type": "job_status", "job": self.storage.get_job(job_id, include_detail=False)})

        def _check_control() -> None:
            if self._shutdown.is_set() or ctrl.cancel_event.is_set():
                raise worker_mod.StopRequested
            if ctrl.pause_event.is_set():
                self.storage.update_job(job_id, status="paused", current_message="已暂停（等待恢复）")
                self.hub.broadcast_sync({"type": "job_status", "job": self.storage.get_job(job_id, include_detail=False)})
                while ctrl.pause_event.is_set():
                    if self._shutdown.is_set() or ctrl.cancel_event.is_set():
                        raise worker_mod.StopRequested
                    time.sleep(0.1)
                self.storage.update_job(job_id, status="running", current_message="已恢复执行")
                self.hub.broadcast_sync({"type": "job_status", "job": self.storage.get_job(job_id, include_detail=False)})

        def _on_frame_saved(frame_meta: dict[str, Any], rows: list[dict[str, Any]]) -> None:
            frame_meta = self.storage.record_inference_frame(frame_meta, rows)
            self.hub.broadcast_sync(
                {
                    "type": "frame_completed",
                    "job_id": job_id,
                    "frame": frame_meta,
                }
            )

        def _on_progress(pct: float, msg: str, done_frames: int, total_frames: int) -> None:
            elapsed = max(1e-6, time.perf_counter() - ctrl.started_monotonic)
            fps = done_frames / elapsed if done_frames > 0 else None
            eta = (total_frames - done_frames) / fps if (fps and fps > 0 and done_frames < total_frames) else None
            self.storage.update_job(
                job_id,
                completed_frames=int(done_frames),
                progress_percent=round(min(max(pct, 0.0), 100.0), 2),
                current_message=msg,
                elapsed_seconds=round(elapsed, 3),
                fps=round(fps, 3) if fps is not None else None,
                eta_seconds=round(eta, 1) if eta is not None else None,
            )
            self.hub.broadcast_sync(
                {
                    "type": "job_progress",
                    "job_id": job_id,
                    "completed_frames": int(done_frames),
                    "total_frames": int(total_frames),
                    "progress_percent": round(min(max(pct, 0.0), 100.0), 2),
                    "message": msg,
                    "elapsed_seconds": round(elapsed, 3),
                    "fps": round(fps, 3) if fps is not None else None,
                    "eta_seconds": round(eta, 1) if eta is not None else None,
                }
            )

        try:
            worker_mod = WARM_REGISTRY.ensure_initialized()
            stop_requested = (worker_mod.StopRequested,)
            summary = execute_studio_job(
                job_id=job_id,
                req_dict=req_dict,
                output_dir=output_dir,
                on_progress=_on_progress,
                on_frame_saved=_on_frame_saved,
                has_checkpoint=lambda frame_index: self.storage.has_frame_checkpoint(job_id, frame_index),
                check_control=_check_control,
            )

            with self.storage.transaction():
                agg = self.storage.sync_job_disk_artifacts(job_id, finalize=True)
                summary.update(agg)

                storage_profile = str(req_dict.get("storage_profile", "full") or "full")
                if storage_profile != "full":
                    summary["storage_stats"] = self._compact_outputs(job_id, output_dir, storage_profile, completed=True)

                elapsed = time.perf_counter() - ctrl.started_monotonic
                total_f = len(req_dict["images"])
                self.storage.update_job(
                    job_id,
                    status="completed",
                    completed_frames=total_f,
                    progress_percent=100.0,
                    current_message=f"已完成 {total_f} 帧 · {agg['particle_count']} 粒（定径 {agg['sized_particle_count']} 粒）",
                    particle_count=agg["particle_count"],
                    sized_particle_count=agg["sized_particle_count"],
                    d10_um=agg["d10_um"],
                    d50_um=agg["d50_um"],
                    d90_um=agg["d90_um"],
                    smd_d32_um=agg["smd_d32_um"],
                    mean_diameter_um=agg["mean_diameter_um"],
                    optical_magnification=summary.get("optical_magnification"),
                    effective_pixel_size_um=summary.get("effective_pixel_size_um"),
                    elapsed_seconds=round(elapsed, 3),
                    fps=round(total_f / max(elapsed, 1e-6), 3),
                    eta_seconds=0.0,
                    finished_at=utc_now_iso(),
                    summary=summary,
                )
            self.hub.broadcast_sync({"type": "job_completed", "job": self.storage.get_job(job_id, include_detail=False)})
        except stop_requested:
            agg = self.storage.compute_job_aggregate(job_id)
            elapsed = time.perf_counter() - ctrl.started_monotonic
            self.storage.update_job(
                job_id,
                status="cancelled",
                current_message="已取消（已完成帧已保留，可断点续传）",
                particle_count=agg["particle_count"],
                sized_particle_count=agg["sized_particle_count"],
                d10_um=agg["d10_um"],
                d50_um=agg["d50_um"],
                d90_um=agg["d90_um"],
                smd_d32_um=agg["smd_d32_um"],
                mean_diameter_um=agg["mean_diameter_um"],
                elapsed_seconds=round(elapsed, 3),
                finished_at=utc_now_iso(),
            )
            self.hub.broadcast_sync({"type": "job_cancelled", "job": self.storage.get_job(job_id, include_detail=False)})
        except Exception as exc:
            traceback.print_exc()
            elapsed = time.perf_counter() - ctrl.started_monotonic
            self.storage.update_job(
                job_id,
                status="failed",
                current_message=f"执行失败：{exc}",
                error_message=f"{type(exc).__name__}: {exc}",
                elapsed_seconds=round(elapsed, 3),
                finished_at=utc_now_iso(),
            )
            self.hub.broadcast_sync({"type": "job_failed", "job": self.storage.get_job(job_id, include_detail=False)})
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def compact_job(self, job_id: str, profile: str) -> dict[str, Any]:
        with self._lock, self.storage.transaction():
            job = self.storage.get_job(job_id, include_detail=False)
            if job is None:
                raise KeyError(job_id)
            if job["status"] not in ("completed", "cancelled"):
                raise ValueError("仅支持对已完成或已取消的任务执行存储压缩。")
            return self._compact_outputs(job_id, Path(job["output_dir"]), profile, completed=job["status"] == "completed")

    def _compact_outputs(self, job_id: str, output_dir: Path, profile: str, *, completed: bool) -> dict[str, Any]:
        stats = compact_job_dir(output_dir, profile, keep_frame_csv=not completed)
        for frame in self.storage.list_frames(job_id):
            folder = Path(frame["frame_dir"])
            frame["has_diagnostics"] = (folder / "diagnostics.npz").is_file()
            if not frame["has_diagnostics"]:
                frame["available_diagnostics"] = []
            frame["has_all_focus_clean"] = any((folder / f"ALL_FOCUS_clean.{ext}").is_file()
                                               for ext in ("png", "jpg", "webp"))
            frame["has_all_focus"] = frame["has_all_focus_clean"] or (folder / "ALL_FOCUS.png").is_file()
            self.storage.upsert_frame(frame)
        return stats
