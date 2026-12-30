"""FastAPI application factory for HoloResNet Studio backend."""

from __future__ import annotations

import asyncio
import base64
from contextlib import asynccontextmanager
import json
from pathlib import Path
import re
from shutil import copy2, rmtree
import subprocess
import sys
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
import torch

from backend import __version__
from backend.config import (
    BUNDLED_CALIBRATION_ROOT,
    CALIBRATION_ROOT,
    IMAGE_EXTENSIONS,
    LAB_DATA_ROOT,
    PROC_DATA_ROOT,
    RUNTIME_BUNDLE_ACTIVE,
    STUDIO_ROOT,
    SUPPORTED_FOCUS_MODES,
    SUPPORTED_OPTICS,
    SUPPORTED_PIPELINES,
    SUPPORTED_SUBSTRATE_MODES,
    ensure_data_dirs,
)
from backend.inference_engine import WARM_REGISTRY
from backend.job_manager import SingleGPUJobManager, TelemetryHub
from backend.schemas import (
    BatchCompareRequest,
    BatchCompareResponse,
    DirectoryBrowseResponse,
    FilePickRequest,
    FilePickResponse,
    FocusCurveResponse,
    FrameSummary,
    JobCreateRequest,
    JobDetail,
    JobSaveDialogRequest,
    JobSummary,
    ManualRoiRecomputeRequest,
    ParticlePageResponse,
    ParticleRecheckRequest,
    ParticleReviewRequest,
    PointCloudResponse,
    SaveContentDialogRequest,
    SaveDialogResponse,
    SequenceScanRequest,
    SequenceScanResponse,
    TelemetrySnapshot,
    TrackComputeRequest,
    TrackListResponse,
)
from backend.storage import StudioStorage, write_particles_parquet
from backend.tracking import compute_3d_tracks
from backend.zslice_service import ZSliceService


_NATURAL_RE = re.compile(r"(\d+)")


def _natural_key(path: Path) -> list[Any]:
    return [int(tok) if tok.isdigit() else tok.casefold() for tok in _NATURAL_RE.split(path.name)]


def _discover_calibrations() -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    roots = [CALIBRATION_ROOT]
    if CALIBRATION_ROOT.is_dir():
        roots.extend(sorted(CALIBRATION_ROOT.glob("multiscale_recalibration_*"), reverse=True))
    if BUNDLED_CALIBRATION_ROOT.is_dir() and BUNDLED_CALIBRATION_ROOT.resolve() != CALIBRATION_ROOT.resolve():
        roots.append(BUNDLED_CALIBRATION_ROOT)
    for group in SUPPORTED_OPTICS:
        seen: set[str] = set()
        items: list[str] = []
        for root in roots:
            gdir = root / group
            if not gdir.is_dir():
                continue
            for p in sorted(gdir.glob("run_*/lens_calibration.json"), reverse=True):
                rp = str(p.resolve())
                if rp not in seen:
                    seen.add(rp)
                    items.append(rp)
        if items:
            found[group] = items
    return found


def create_app(data_dir: Path | None = None, *, telemetry_interval_s: float = 1.0) -> FastAPI:
    base_dir, runs_dir, db_path = ensure_data_dirs(data_dir)
    storage = StudioStorage(db_path)
    zslice_service = ZSliceService()
    hub = TelemetryHub()
    job_manager = SingleGPUJobManager(storage, runs_dir, hub, zslice_service=zslice_service)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        loop = asyncio.get_running_loop()
        hub.bind_loop(loop)
        job_manager.start()

        stop_telemetry = asyncio.Event()

        async def _telemetry_loop():
            while not stop_telemetry.is_set():
                try:
                    snap = job_manager.get_telemetry()
                    hub.broadcast_sync({"type": "telemetry", "data": snap})
                except Exception:
                    pass
                try:
                    await asyncio.wait_for(stop_telemetry.wait(), timeout=telemetry_interval_s)
                except asyncio.TimeoutError:
                    pass

        bg_task = asyncio.create_task(_telemetry_loop())
        try:
            yield
        finally:
            stop_telemetry.set()
            bg_task.cancel()
            try:
                await bg_task
            except asyncio.CancelledError:
                pass
            job_manager.stop()
            zslice_service.clear_cache()
            storage.close()

    app = FastAPI(
        title="HoloResNet Studio API",
        version=__version__,
        description="High-speed scientific backend for HoloResNet v4 Dual-PGA holographic particle autofocusing.",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=[
            "X-Recon-Ms", "X-Total-Ms", "X-Image-Width", "X-Image-Height",
            "X-Z-Mm", "X-Vmin", "X-Vmax", "X-Map-Name", "X-Mean", "X-P50", "X-P90", "X-Active-Frac",
        ],
    )

    # Expose services on app.state for tests & desktop wrapper
    app.state.data_dir = base_dir
    app.state.storage = storage
    app.state.job_manager = job_manager
    app.state.zslice_service = zslice_service
    app.state.telemetry_hub = hub

    # ------------------------------------------------------------- Helpers --
    def _resolve_job_optics_params(job: dict[str, Any]) -> tuple[float, int, int]:
        mag = job.get("optical_magnification")
        if mag is None:
            mag = (job.get("summary") or {}).get("optical_magnification")
        if mag is None:
            mag = (job.get("config") or {}).get("optical_magnification")
        if mag is None:
            # Resolve via lens_calibration or optics preset
            cfg = job.get("config") or {}
            try:
                WARM_REGISTRY.ensure_initialized()
                from calibration_profile import resolve_hybrid_optics
                direction = int((cfg.get("all_focus") or {}).get("direction", 1))
                opt = resolve_hybrid_optics(cfg["optics"], None, cfg.get("lens_calibration"), direction=direction)
                mag = opt.magnification
            except Exception:
                defaults = {"CF2": 2.0, "CF3": 3.15, "CF4": 4.0, "CF5": 5.0}
                mag = defaults.get(job["optics"], 4.0)
        cfg = job.get("config") or {}
        direction = int((cfg.get("all_focus") or {}).get("direction", 1))
        gpu_device = int(cfg.get("gpu_device", 0))
        return float(mag), direction, gpu_device

    # -------------------------------------------------------------- System --
    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "gpu_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "data_dir": str(base_dir),
        }

    @app.get("/api/system/capabilities")
    def capabilities() -> dict[str, Any]:
        return {
            "version": __version__,
            "pipelines": list(SUPPORTED_PIPELINES),
            "optics": list(SUPPORTED_OPTICS),
            "focus_modes": list(SUPPORTED_FOCUS_MODES),
            "substrate_modes": list(SUPPORTED_SUBSTRATE_MODES),
            "calibrations": _discover_calibrations(),
            "runtime_bundle_active": RUNTIME_BUNDLE_ACTIVE,
            "algorithms": [
                "PlanB-Selective (TRAIN-010 · Adaptive Mode-Selective Subspace Mixer + Best 2D BG)",
                "PlanB-Nested (TRAIN-010 · Continuous Effective Rank K_eff Subspace Mixer)",
                "PlanB-SelfSup (TRAIN-010 · Zero-GT Self-Supervised Subspace Mixer)",
                "Clean-LogPOD4 (TRAIN-010 Updated · Top Coarse-Detection Single-Slot)",
                "Ortho-Dual-PGA (TRAIN-010 Updated · 3-Slot Simplex PGA + Best Axial Accuracy)",
                "HoloResNet v5 Phys (TRAIN-007 · step100 EMA + B4_LogBand + Movable 5cm Band)",
                "ALGO-003 LP-SRV v2 (>=100um soot review)",
                "ALGO-004 Complex Cascade Focus A3c (ToG/GoG -> Dubois-Tenengrad)",
                "ALGO-005 Morph Subpx FWHM Segmentation S3 v2",
                "Dense Field K=600 Threshold Unlock (b5_score_threshold)",
            ],
            "telemetry": job_manager.get_telemetry(),
        }

    @app.get("/api/system/telemetry", response_model=TelemetrySnapshot)
    def telemetry() -> dict[str, Any]:
        return job_manager.get_telemetry()

    @app.post("/api/system/release-vram")
    def release_vram() -> dict[str, Any]:
        snap = job_manager.get_telemetry()
        if snap["active_job_id"] is not None:
            raise HTTPException(status_code=409, detail="当前有推理任务正在运行，无法释放显存。")
        zslice_service.clear_cache()
        WARM_REGISTRY.release_all()
        return {"released": True, "telemetry": job_manager.get_telemetry()}

    @app.post("/api/files/scan-sequence", response_model=SequenceScanResponse)
    def scan_sequence(req: SequenceScanRequest) -> dict[str, Any]:
        folder = Path(req.directory).expanduser().resolve()
        if not folder.is_dir():
            raise HTTPException(status_code=404, detail=f"目录不存在：{folder}")

        candidates = [
            p for p in folder.glob(req.pattern)
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]
        if req.regex:
            try:
                rx = re.compile(req.regex)
            except re.error as exc:
                raise HTTPException(status_code=400, detail=f"无效正则表达式：{exc}") from exc
            candidates = [p for p in candidates if rx.search(p.name)]

        if req.sort_by == "natural":
            candidates.sort(key=_natural_key)
        elif req.sort_by == "mtime":
            candidates.sort(key=lambda p: (p.stat().st_mtime, p.name))
        else:
            candidates.sort(key=lambda p: p.name.casefold())

        total = len(candidates)
        sliced = candidates[req.start_index : (req.start_index + req.limit) if req.limit else None]

        first_shape = None
        if sliced:
            try:
                with Image.open(sliced[0]) as im:
                    first_shape = [int(im.height), int(im.width)]
            except Exception:
                first_shape = None

        calibs = []
        for g_paths in _discover_calibrations().values():
            calibs.extend(g_paths[:2])

        return {
            "directory": str(folder),
            "total_matched": total,
            "returned": len(sliced),
            "images": [str(p.resolve()) for p in sliced],
            "first_image_shape": first_shape,
            "detected_calibrations": calibs,
        }

    def _infer_optics_from_path(path_str: str) -> str | None:
        upper = path_str.upper()
        for opt in ("CF5", "CF4", "CF3", "CF2"):
            if opt in upper:
                return opt
        return None

    @app.get("/api/files/browse", response_model=DirectoryBrowseResponse)
    def browse_directory(path: str | None = Query(default=None)) -> dict[str, Any]:
        default_root = LAB_DATA_ROOT if LAB_DATA_ROOT.is_dir() else Path.cwd()
        target = Path(path).expanduser().resolve() if path else default_root.resolve()
        if not target.is_dir():
            target = default_root.resolve()

        subdirs = []
        image_count = 0
        try:
            for entry in sorted(target.iterdir(), key=_natural_key):
                if entry.is_dir() and not entry.name.startswith("."):
                    sub_imgs = 0
                    sub_dirs = 0
                    try:
                        for child in entry.iterdir():
                            if child.is_dir():
                                sub_dirs += 1
                            elif child.is_file() and child.suffix.lower() in IMAGE_EXTENSIONS:
                                sub_imgs += 1
                    except OSError:
                        pass
                    subdirs.append(
                        {
                            "name": entry.name,
                            "path": str(entry.resolve()),
                            "image_count": sub_imgs,
                            "subdir_count": sub_dirs,
                        }
                    )
                elif entry.is_file() and entry.suffix.lower() in IMAGE_EXTENSIONS:
                    image_count += 1
        except OSError as exc:
            raise HTTPException(status_code=403, detail=f"无法读取目录：{exc}") from exc

        parent = str(target.parent) if target.parent != target else None
        return {
            "current_dir": str(target),
            "parent_dir": parent,
            "root_dir": str(default_root.resolve()),
            "subdirs": subdirs,
            "image_count": image_count,
        }

    @app.post("/api/files/pick-dialog", response_model=FilePickResponse)
    def pick_dialog(req: FilePickRequest) -> dict[str, Any]:
        default_dir = LAB_DATA_ROOT if LAB_DATA_ROOT.is_dir() else Path.cwd()
        init_dir = default_dir
        if req.initial_dir:
            cand = Path(req.initial_dir).expanduser()
            if cand.is_dir():
                init_dir = cand
            elif cand.parent.is_dir():
                init_dir = cand.parent

        title = req.title or (
            "选择被测全息图文件夹 (默认定位 E:\\Lab_data)"
            if req.mode == "folder"
            else "选择被测全息图文件 (可多选)"
            if req.mode == "files"
            else "选择图像文件"
        )

        # Spawn an isolated short-lived Tk process so Windows Explorer opens cleanly on top
        # without any thread-affinity conflict with Uvicorn/asyncio/CUDA.
        helper_code = (
            "import json, sys, tkinter as tk\n"
            "from tkinter import filedialog\n"
            "mode, init_dir, title = sys.argv[1], sys.argv[2], sys.argv[3]\n"
            "root = tk.Tk()\n"
            "root.withdraw()\n"
            "root.attributes('-topmost', True)\n"
            "root.update()\n"
            "ftypes = [('全息图图像', '*.tif *.tiff *.bmp *.png *.jpg *.jpeg'), ('所有文件', '*.*')]\n"
            "if mode == 'folder':\n"
            "    res = filedialog.askdirectory(parent=root, initialdir=init_dir, title=title, mustexist=True)\n"
            "    out = {'folder': res or ''}\n"
            "elif mode == 'files':\n"
            "    res = filedialog.askopenfilenames(parent=root, initialdir=init_dir, title=title, filetypes=ftypes)\n"
            "    out = {'files': list(res) if res else []}\n"
            "else:\n"
            "    res = filedialog.askopenfilename(parent=root, initialdir=init_dir, title=title, filetypes=ftypes)\n"
            "    out = {'files': [res] if res else []}\n"
            "root.destroy()\n"
            "print(json.dumps(out, ensure_ascii=False))\n"
        )

        proc = subprocess.run(
            [sys.executable, "-c", helper_code, req.mode, str(init_dir), title],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=300,
        )
        if proc.returncode != 0:
            raise HTTPException(status_code=500, detail=f"文件浏览器调用失败：{proc.stderr.strip()}")

        payload = json.loads(proc.stdout.strip() or "{}")

        if req.mode == "folder":
            folder_str = payload.get("folder") or ""
            if not folder_str:
                return {"cancelled": True, "mode": "folder"}
            folder = Path(folder_str).resolve()
            imgs = sorted(
                (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
                key=_natural_key,
            )
            first_shape = None
            inferred_pattern = "*"
            if imgs:
                exts = {p.suffix.lower() for p in imgs}
                if len(exts) == 1:
                    inferred_pattern = f"*{next(iter(exts))}"
                try:
                    with Image.open(imgs[0]) as im:
                        first_shape = [int(im.height), int(im.width)]
                except Exception:
                    first_shape = None
            return {
                "cancelled": False,
                "mode": "folder",
                "directory": str(folder),
                "files": [str(p.resolve()) for p in imgs],
                "first_image_shape": first_shape,
                "inferred_optics": _infer_optics_from_path(str(folder)),
                "inferred_pattern": inferred_pattern,
            }

        raw_files = payload.get("files") or []
        if not raw_files:
            return {"cancelled": True, "mode": req.mode}
        paths = sorted((Path(f).resolve() for f in raw_files if Path(f).is_file()), key=_natural_key)
        first_shape = None
        if paths:
            try:
                with Image.open(paths[0]) as im:
                    first_shape = [int(im.height), int(im.width)]
            except Exception:
                first_shape = None
        parent_dir = str(paths[0].parent) if paths else None
        return {
            "cancelled": False,
            "mode": req.mode,
            "directory": parent_dir,
            "files": [str(p) for p in paths],
            "first_image_shape": first_shape,
            "inferred_optics": _infer_optics_from_path(parent_dir or ""),
            "inferred_pattern": "*",
        }

    # ---------------------------------------------------------------- Jobs --
    @app.post("/api/jobs", response_model=JobDetail, status_code=201)
    def create_job(req: JobCreateRequest) -> dict[str, Any]:
        try:
            return job_manager.submit_job(req)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/jobs", response_model=list[JobSummary])
    def list_jobs(
        status: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> list[dict[str, Any]]:
        return storage.list_jobs(status=status, limit=limit, offset=offset)

    @app.get("/api/jobs/{job_id}", response_model=JobDetail)
    def get_job(job_id: str) -> dict[str, Any]:
        job = storage.get_job(job_id, include_detail=True)
        if job is None:
            raise HTTPException(status_code=404, detail=f"任务不存在：{job_id}")
        return job

    @app.post("/api/jobs/{job_id}/pause", response_model=JobSummary)
    def pause_job(job_id: str) -> dict[str, Any]:
        try:
            return job_manager.pause_job(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/jobs/{job_id}/resume", response_model=JobSummary)
    def resume_job(job_id: str) -> dict[str, Any]:
        try:
            return job_manager.resume_job(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/jobs/{job_id}/cancel", response_model=JobSummary)
    def cancel_job(job_id: str) -> dict[str, Any]:
        try:
            return job_manager.cancel_job(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.delete("/api/jobs/{job_id}")
    def delete_job(job_id: str, delete_files: bool = Query(default=False)) -> dict[str, Any]:
        job = storage.get_job(job_id, include_detail=False)
        if job is None:
            raise HTTPException(status_code=404, detail=f"任务不存在：{job_id}")
        if job["status"] in ("running", "paused"):
            raise HTTPException(status_code=409, detail="请先取消运行中的任务后再删除。")
        out_dir = Path(job["output_dir"])
        storage.delete_job(job_id)
        if delete_files and out_dir.is_dir():
            rmtree(out_dir, ignore_errors=True)
        return {"deleted": True, "job_id": job_id, "files_deleted": bool(delete_files)}

    # ---------------------------------------------- Frames, Z-Slice & Maps --
    @app.get("/api/jobs/{job_id}/frames", response_model=list[FrameSummary])
    def list_frames(job_id: str) -> list[dict[str, Any]]:
        if storage.get_job(job_id, include_detail=False) is None:
            raise HTTPException(status_code=404, detail=f"任务不存在：{job_id}")
        return storage.list_frames(job_id)

    @app.get("/api/jobs/{job_id}/frames/{frame_index}/image")
    def get_frame_image(
        job_id: str,
        frame_index: int,
        kind: str = Query(default="all_focus", pattern="^(raw|all_focus|all_focus_clean|particles|substrate_mask)$"),
    ):
        frame = storage.get_frame(job_id, frame_index)
        if frame is None:
            raise HTTPException(status_code=404, detail=f"帧不存在：{job_id} #{frame_index}")
        fdir = Path(frame["frame_dir"])
        if kind == "raw":
            src = Path(frame["source_image"])
            if not src.is_file():
                raise HTTPException(status_code=404, detail=f"原始图像不存在：{src}")
            # Convert TIFF to fast lossless PNG so browsers & WebGL2 can decode directly
            if src.suffix.lower() in (".tif", ".tiff"):
                WARM_REGISTRY.ensure_initialized()
                from pod_attention_inference import read_gray
                import cv2
                arr = read_gray(src)
                ok, enc = cv2.imencode(".png", arr, [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
                if not ok:
                    raise HTTPException(status_code=500, detail="PNG 编码失败")
                return Response(
                    content=enc.tobytes(),
                    media_type="image/png",
                    headers={"X-Image-Width": str(arr.shape[1]), "X-Image-Height": str(arr.shape[0])},
                )
            return FileResponse(src)

        file_map = {
            "all_focus": fdir / "ALL_FOCUS.png",
            "all_focus_clean": fdir / "ALL_FOCUS_clean.png",
            "particles": fdir / "particles.png",
            "substrate_mask": fdir / "substrate_mask.png",
        }
        target = file_map[kind]
        if not target.is_file():
            raise HTTPException(status_code=404, detail=f"图像文件不存在：{target.name}")
        return FileResponse(target, media_type="image/png")

    @app.get("/api/jobs/{job_id}/frames/{frame_index}/z-slice")
    def get_z_slice(
        job_id: str,
        frame_index: int,
        z_mm: float = Query(..., ge=0.0, le=200.0),
        fmt: str = Query(default="png", pattern="^(png|jpeg|jpg|raw_u8|raw)$"),
        downsample: int = Query(default=1, ge=1, le=8),
        vmin: float | None = Query(default=None),
        vmax: float | None = Query(default=None),
        auto_contrast: bool = Query(default=False),
        jpeg_quality: int = Query(default=88, ge=40, le=100),
    ):
        job = storage.get_job(job_id, include_detail=True)
        if job is None:
            raise HTTPException(status_code=404, detail=f"任务不存在：{job_id}")
        frame = storage.get_frame(job_id, frame_index)
        if frame is not None:
            img_path = Path(frame["source_image"])
        else:
            imgs = (job.get("config") or {}).get("images") or []
            if 1 <= frame_index <= len(imgs):
                img_path = Path(imgs[frame_index - 1])
            else:
                raise HTTPException(status_code=404, detail=f"帧不存在：{job_id} #{frame_index}")

        if not img_path.is_file():
            raise HTTPException(status_code=404, detail=f"原始全息图不存在：{img_path}")

        mag, direction, gpu_device = _resolve_job_optics_params(job)
        body, media, headers = zslice_service.render_z_slice(
            img_path,
            z_mm,
            mag,
            direction=direction,
            gpu_device=gpu_device,
            fmt=fmt,
            vmin=vmin,
            vmax=vmax,
            auto_contrast=auto_contrast,
            downsample=downsample,
            jpeg_quality=jpeg_quality,
        )
        return Response(content=body, media_type=media, headers=headers)

    @app.get("/api/jobs/{job_id}/frames/{frame_index}/diagnostics/{map_name}")
    def get_diagnostic_map(
        job_id: str,
        frame_index: int,
        map_name: str,
        fmt: str = Query(default="png", pattern="^(png|raw_u8|raw)$"),
        colormap: str = Query(default="inferno", pattern="^(inferno|viridis|turbo|magma|plasma|jet|gray)$"),
        full_res: bool = Query(default=True),
        alpha_min: float = Query(default=0.0, ge=0.0, le=1.0),
    ):
        frame = storage.get_frame(job_id, frame_index)
        if frame is None:
            raise HTTPException(status_code=404, detail=f"帧不存在：{job_id} #{frame_index}")
        target_shape = None
        if full_res:
            src = Path(frame["source_image"])
            if src.is_file():
                with Image.open(src) as im:
                    target_shape = (int(im.height), int(im.width))
        try:
            body, media, headers = zslice_service.render_diagnostic_map(
                Path(frame["frame_dir"]),
                map_name,
                target_shape=target_shape,
                fmt=fmt,
                colormap=colormap,
                alpha_min=alpha_min,
            )
            return Response(content=body, media_type=media, headers=headers)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # --------------------------------------- Particles, 3D Cloud & Curves --
    @app.get("/api/jobs/{job_id}/particles", response_model=ParticlePageResponse)
    def query_particles(
        job_id: str,
        frame_index: int | None = Query(default=None, ge=1),
        valid_only: bool = Query(default=False),
        include_deleted: bool = Query(default=False),
        z_min_mm: float | None = Query(default=None),
        z_max_mm: float | None = Query(default=None),
        d_min_um: float | None = Query(default=None),
        d_max_um: float | None = Query(default=None),
        min_confidence: float | None = Query(default=None),
        sort_by: str = Query(default="frame_index"),
        sort_desc: bool = Query(default=False),
        offset: int = Query(default=0, ge=0),
        limit: int = Query(default=500, ge=1, le=5000),
    ) -> dict[str, Any]:
        if storage.get_job(job_id, include_detail=False) is None:
            raise HTTPException(status_code=404, detail=f"任务不存在：{job_id}")
        return storage.query_particles(
            job_id,
            frame_index=frame_index,
            valid_only=valid_only,
            include_deleted=include_deleted,
            z_min_mm=z_min_mm,
            z_max_mm=z_max_mm,
            d_min_um=d_min_um,
            d_max_um=d_max_um,
            min_confidence=min_confidence,
            sort_by=sort_by,
            sort_desc=sort_desc,
            offset=offset,
            limit=limit,
        )

    @app.get("/api/jobs/{job_id}/point-cloud", response_model=PointCloudResponse)
    def get_point_cloud(
        job_id: str,
        frame_start: int | None = Query(default=None, ge=1),
        frame_end: int | None = Query(default=None, ge=1),
        valid_only: bool = Query(default=False),
        min_confidence: float | None = Query(default=None),
        max_points: int = Query(default=100000, ge=1, le=500000),
    ) -> dict[str, Any]:
        if storage.get_job(job_id, include_detail=False) is None:
            raise HTTPException(status_code=404, detail=f"任务不存在：{job_id}")
        return storage.query_point_cloud(
            job_id,
            frame_start=frame_start,
            frame_end=frame_end,
            valid_only=valid_only,
            min_confidence=min_confidence,
            max_points=max_points,
        )

    @app.get(
        "/api/jobs/{job_id}/frames/{frame_index}/particles/{particle_id}/focus-curve",
        response_model=FocusCurveResponse,
    )
    def get_particle_focus_curve(
        job_id: str,
        frame_index: int,
        particle_id: int,
        span_mm: float = Query(default=6.0, ge=0.5, le=50.0),
        step_mm: float = Query(default=0.25, ge=0.05, le=5.0),
    ) -> dict[str, Any]:
        job = storage.get_job(job_id, include_detail=True)
        if job is None:
            raise HTTPException(status_code=404, detail=f"任务不存在：{job_id}")
        particle = storage.get_particle(job_id, frame_index, particle_id)
        if particle is None:
            raise HTTPException(status_code=404, detail=f"粒子不存在：frame={frame_index}, particle_id={particle_id}")

        img_path = Path(particle["source_image"])
        if not img_path.is_file():
            raise HTTPException(status_code=404, detail=f"原始全息图不存在：{img_path}")
        mag, direction, gpu_device = _resolve_job_optics_params(job)
        return zslice_service.compute_particle_focus_curve(
            job_id=job_id,
            frame_index=frame_index,
            particle=particle,
            image_path=img_path,
            magnification=mag,
            direction=direction,
            span_mm=span_mm,
            step_mm=step_mm,
            gpu_device=gpu_device,
        )

    # ------------------------------ Particle Review, Recheck & Manual ROI --
    @app.patch("/api/jobs/{job_id}/frames/{frame_index}/particles/{particle_id}/review")
    def review_particle(
        job_id: str,
        frame_index: int,
        particle_id: int,
        req: ParticleReviewRequest,
    ) -> dict[str, Any]:
        if storage.get_particle(job_id, frame_index, particle_id) is None:
            raise HTTPException(status_code=404, detail=f"粒子不存在：frame={frame_index}, particle_id={particle_id}")
        updates: dict[str, Any] = {}
        if req.apply_refined_z_mm is not None:
            updates["reconstruction_z_mm"] = float(req.apply_refined_z_mm)
            updates["focus_peak_z_mm"] = float(req.apply_refined_z_mm)
        if req.apply_refined_diameter_um is not None:
            updates["apparent_equivalent_diameter_um"] = float(req.apply_refined_diameter_um)
            updates["measurement_valid"] = True
            updates["size_reason"] = ""
        if req.apply_refined_circularity is not None:
            updates["circularity"] = float(req.apply_refined_circularity)

        updated, agg = storage.set_particle_review(
            job_id, frame_index, particle_id, req.review_status, updates=updates
        )
        return {"particle": updated, "job_aggregate": agg}

    @app.post("/api/jobs/{job_id}/frames/{frame_index}/particles/{particle_id}/recheck")
    def recheck_particle(
        job_id: str,
        frame_index: int,
        particle_id: int,
        req: ParticleRecheckRequest,
    ) -> dict[str, Any]:
        job = storage.get_job(job_id, include_detail=True)
        if job is None:
            raise HTTPException(status_code=404, detail=f"任务不存在：{job_id}")
        particle = storage.get_particle(job_id, frame_index, particle_id)
        if particle is None:
            raise HTTPException(status_code=404, detail=f"粒子不存在：frame={frame_index}, particle_id={particle_id}")
        img_path = Path(particle["source_image"])
        if not img_path.is_file():
            raise HTTPException(status_code=404, detail=f"原始全息图不存在：{img_path}")
        mag, direction, gpu_device = _resolve_job_optics_params(job)
        res = zslice_service.recheck_particle_dense(
            job_id=job_id,
            frame_index=frame_index,
            particle=particle,
            image_path=img_path,
            magnification=mag,
            direction=direction,
            span_mm=req.span_mm,
            step_mm=req.step_mm,
            gpu_device=gpu_device,
        )
        if req.auto_flag:
            storage.set_particle_review(job_id, frame_index, particle_id, "flagged")
        return res

    @app.post("/api/jobs/{job_id}/frames/{frame_index}/roi-recompute")
    def roi_recompute(
        job_id: str,
        frame_index: int,
        req: ManualRoiRecomputeRequest,
    ) -> dict[str, Any]:
        job = storage.get_job(job_id, include_detail=True)
        if job is None:
            raise HTTPException(status_code=404, detail=f"任务不存在：{job_id}")
        frame = storage.get_frame(job_id, frame_index)
        if frame is not None:
            img_path = Path(frame["source_image"])
        else:
            imgs = (job.get("config") or {}).get("images") or []
            if 1 <= frame_index <= len(imgs):
                img_path = Path(imgs[frame_index - 1])
            else:
                raise HTTPException(status_code=404, detail=f"帧不存在：{job_id} #{frame_index}")
        if not img_path.is_file():
            raise HTTPException(status_code=404, detail=f"原始全息图不存在：{img_path}")
        mag, direction, gpu_device = _resolve_job_optics_params(job)
        out = zslice_service.recompute_manual_roi(
            job_id=job_id,
            frame_index=frame_index,
            image_path=img_path,
            magnification=mag,
            box_xyxy=(req.x0_px, req.y0_px, req.x1_px, req.y1_px),
            z_hint_mm=req.z_hint_mm,
            direction=direction,
            span_mm=req.span_mm,
            step_mm=req.step_mm,
            gpu_device=gpu_device,
        )
        inserted, agg = storage.insert_manual_particle(job_id, frame_index, out["record"])
        return {
            "particle": inserted,
            "job_aggregate": agg,
            "scanned_planes": out["scanned_planes"],
            "compute_ms": out["compute_ms"],
        }

    # --------------------------------------- 3D Temporal Trajectory Tracking --
    @app.post("/api/jobs/{job_id}/tracks/compute", response_model=TrackListResponse)
    def compute_tracks_endpoint(job_id: str, req: TrackComputeRequest) -> dict[str, Any]:
        if storage.get_job(job_id, include_detail=False) is None:
            raise HTTPException(status_code=404, detail=f"任务不存在：{job_id}")
        all_parts = storage.query_particles(
            job_id,
            valid_only=req.valid_only,
            min_confidence=req.min_confidence if req.min_confidence > 0 else None,
            limit=500000,
        )["items"]
        tracks, assignment = compute_3d_tracks(
            all_parts,
            fps_hz=req.fps_hz,
            max_disp_xy_um=req.max_disp_xy_um,
            max_disp_z_mm=req.max_disp_z_mm,
            max_diam_ratio=req.max_diam_ratio,
            max_frame_gap=req.max_frame_gap,
            min_track_len=req.min_track_len,
        )
        storage.save_job_tracks(job_id, req.fps_hz, tracks, assignment)
        return {
            "job_id": job_id,
            "fps_hz": req.fps_hz,
            "track_count": len(tracks),
            "tracked_particles": len(assignment),
            "tracks": tracks,
        }

    @app.get("/api/jobs/{job_id}/tracks", response_model=TrackListResponse)
    def list_tracks_endpoint(job_id: str) -> dict[str, Any]:
        if storage.get_job(job_id, include_detail=False) is None:
            raise HTTPException(status_code=404, detail=f"任务不存在：{job_id}")
        fps_hz, tracks = storage.list_job_tracks(job_id)
        tracked_p = sum(t["frame_count"] for t in tracks)
        return {
            "job_id": job_id,
            "fps_hz": fps_hz,
            "track_count": len(tracks),
            "tracked_particles": tracked_p,
            "tracks": tracks,
        }

    @app.post("/api/jobs/{job_id}/tracks/save-dialog", response_model=SaveDialogResponse)
    def save_tracks_via_dialog(job_id: str, initial_dir: str | None = Query(default=None)) -> dict[str, Any]:
        job = storage.get_job(job_id, include_detail=False)
        if job is None:
            raise HTTPException(status_code=404, detail=f"任务不存在：{job_id}")
        fps_hz, tracks = storage.list_job_tracks(job_id)
        if not tracks:
            raise HTTPException(status_code=400, detail="当前任务尚未生成轨迹，请先点击「运行轨迹匹配」。")
        init_dir = _resolve_save_init_dir(initial_dir)
        safe_name = re.sub(r'[<>:"/\\|?*]+', "_", str(job["name"])).strip("_") or job_id
        chosen = _run_save_dialog("file", init_dir, "保存 3D 颗粒轨迹与动力学表 (.csv)", f"{safe_name}_tracks.csv", "csv")
        if not chosen:
            return {"cancelled": True, "saved_path": None, "files_saved": 0}
        import csv as _csv
        dst = Path(chosen).resolve()
        dst.parent.mkdir(parents=True, exist_ok=True)
        fields = [
            "track_id", "frame_index", "particle_id", "t_ms",
            "x_um", "y_um", "z_mm", "diameter_um", "confidence",
            "vx_mm_s", "vy_mm_s", "vz_mm_s", "speed_mm_s",
            "track_frame_count", "track_mean_speed_mm_s", "track_delta_diam_um", "track_diam_rate_um_per_ms",
        ]
        with dst.open("w", encoding="utf-8-sig", newline="") as f:
            writer = _csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for tr in tracks:
                for pt in tr["points"]:
                    writer.writerow({
                        "track_id": tr["track_id"],
                        "frame_index": pt["frame_index"],
                        "particle_id": pt["particle_id"],
                        "t_ms": pt["t_ms"],
                        "x_um": pt["x_um"],
                        "y_um": pt["y_um"],
                        "z_mm": pt["z_mm"],
                        "diameter_um": pt.get("diameter_um", ""),
                        "confidence": pt["confidence"],
                        "vx_mm_s": pt.get("vx_mm_s", ""),
                        "vy_mm_s": pt.get("vy_mm_s", ""),
                        "vz_mm_s": pt.get("vz_mm_s", ""),
                        "speed_mm_s": pt.get("speed_mm_s", ""),
                        "track_frame_count": tr["frame_count"],
                        "track_mean_speed_mm_s": tr["mean_speed_mm_s"],
                        "track_delta_diam_um": tr.get("delta_diam_um", ""),
                        "track_diam_rate_um_per_ms": tr.get("diam_rate_um_per_ms", ""),
                    })
        return {"cancelled": False, "saved_path": str(dst), "files_saved": 1}

    # ------------------------------------------ Analytics & Legacy Exports --
    @app.post("/api/analytics/compare", response_model=BatchCompareResponse)
    def compare_batches(req: BatchCompareRequest) -> dict[str, Any]:
        return storage.compare_batches(
            req.job_ids,
            bin_count=req.bin_count,
            d_min_um=req.d_min_um,
            d_max_um=req.d_max_um,
            z_min_mm=req.z_min_mm,
            z_max_mm=req.z_max_mm,
            min_confidence=req.min_confidence,
            valid_only=req.valid_only,
        )

    @app.get("/api/jobs/{job_id}/export/{artifact}")
    def export_artifact(
        job_id: str,
        artifact: str,
    ):
        job = storage.get_job(job_id, include_detail=False)
        if job is None:
            raise HTTPException(status_code=404, detail=f"任务不存在：{job_id}")
        out_dir = Path(job["output_dir"])
        mapping = {
            "csv": (out_dir / "particle_measurements.csv", "text/csv", f"{job_id}_particle_measurements.csv"),
            "parquet": (out_dir / "particles.parquet", "application/octet-stream", f"{job_id}_particles.parquet"),
            "batch_summary": (out_dir / "batch_summary.json", "application/json", f"{job_id}_batch_summary.json"),
            "hybrid_summary": (out_dir / "hybrid_summary.json", "application/json", f"{job_id}_hybrid_summary.json"),
            "run_manifest": (out_dir / "run_manifest.json", "application/json", f"{job_id}_run_manifest.json"),
        }
        if artifact not in mapping:
            raise HTTPException(status_code=400, detail=f"不支持的导出类型：{artifact}，可选：{list(mapping)}")
        path, media, filename = mapping[artifact]
        if not path.is_file():
            raise HTTPException(status_code=404, detail=f"产物尚未生成：{path.name}")
        return FileResponse(path, media_type=media, filename=filename)

    def _run_save_dialog(mode: str, init_dir: Path, title: str, default_name: str = "", ext: str = "") -> str:
        helper_code = (
            "import json, sys, tkinter as tk\n"
            "from tkinter import filedialog\n"
            "mode, init_dir, title, def_name, ext = sys.argv[1:6]\n"
            "root = tk.Tk()\n"
            "root.withdraw()\n"
            "root.attributes('-topmost', True)\n"
            "root.update()\n"
            "if mode == 'folder':\n"
            "    res = filedialog.askdirectory(parent=root, initialdir=init_dir, title=title, mustexist=False)\n"
            "else:\n"
            "    ext_map = {\n"
            "        'csv': [('CSV 表格 (*.csv)', '*.csv'), ('所有文件', '*.*')],\n"
            "        'parquet': [('Apache Parquet (*.parquet)', '*.parquet'), ('所有文件', '*.*')],\n"
            "        'json': [('JSON 文件 (*.json)', '*.json'), ('所有文件', '*.*')],\n"
            "        'png': [('PNG 图像 (*.png)', '*.png'), ('所有文件', '*.*')],\n"
            "        'svg': [('SVG 矢量图 (*.svg)', '*.svg'), ('所有文件', '*.*')],\n"
            "    }\n"
            "    ftypes = ext_map.get(ext, [('所有文件', '*.*')])\n"
            "    res = filedialog.asksaveasfilename(\n"
            "        parent=root, initialdir=init_dir, title=title,\n"
            "        initialfile=def_name, defaultextension=(f'.{ext}' if ext else ''), filetypes=ftypes\n"
            "    )\n"
            "root.destroy()\n"
            "print(json.dumps({'path': res or ''}, ensure_ascii=False))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", helper_code, mode, str(init_dir), title, default_name, ext],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=300,
        )
        if proc.returncode != 0:
            raise HTTPException(status_code=500, detail=f"保存对话框调用失败：{proc.stderr.strip()}")
        return str((json.loads(proc.stdout.strip() or "{}")).get("path") or "")

    def _resolve_save_init_dir(requested: str | None) -> Path:
        if requested:
            cand = Path(requested).expanduser()
            if cand.is_dir():
                return cand.resolve()
            if cand.parent.is_dir():
                return cand.parent.resolve()
        if PROC_DATA_ROOT.is_dir():
            return PROC_DATA_ROOT.resolve()
        if LAB_DATA_ROOT.is_dir():
            return LAB_DATA_ROOT.resolve()
        return Path.cwd().resolve()

    def _sync_clean_exports_from_db(job_id: str, dst_csv: Path | None = None, dst_parquet: Path | None = None) -> int:
        rows = storage.export_active_particles_rows(job_id)
        if dst_parquet is not None:
            write_particles_parquet(dst_parquet, job_id, rows)
        if dst_csv is not None:
            import csv as _csv
            fieldnames = list(rows[0].keys()) if rows else ["job_id", "frame_index", "particle_id", "review_status"]
            with dst_csv.open("w", encoding="utf-8-sig", newline="") as f:
                writer = _csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
        return len(rows)

    @app.post("/api/jobs/{job_id}/save-dialog", response_model=SaveDialogResponse)
    def save_job_via_dialog(job_id: str, req: JobSaveDialogRequest) -> dict[str, Any]:
        job = storage.get_job(job_id, include_detail=False)
        if job is None:
            raise HTTPException(status_code=404, detail=f"任务不存在：{job_id}")
        out_dir = Path(job["output_dir"])
        init_dir = _resolve_save_init_dir(req.initial_dir)
        safe_name = re.sub(r'[<>:"/\\|?*]+', "_", str(job["name"])).strip("_") or job_id

        if req.artifact == "all_bundle":
            chosen = _run_save_dialog("folder", init_dir, f"选择保存目录（导出 {job['name']} 全部结果）")
            if not chosen:
                return {"cancelled": True, "saved_path": None, "files_saved": 0}
            dst_root = Path(chosen).resolve() / f"{safe_name}_results"
            dst_root.mkdir(parents=True, exist_ok=True)
            copied = 0
            # Write cleaned active particles from DuckDB (reflects deletions, manual ROI additions & track_id)
            _sync_clean_exports_from_db(
                job_id,
                dst_csv=dst_root / "particle_measurements.csv",
                dst_parquet=dst_root / "particles.parquet",
            )
            copied += 2
            for fname in ("batch_summary.json", "hybrid_summary.json", "run_manifest.json"):
                src = out_dir / fname
                if src.is_file():
                    copy2(src, dst_root / fname)
                    copied += 1
            frames_src = out_dir / "frames"
            if frames_src.is_dir():
                af_dir = dst_root / "ALL_FOCUS"
                af_dir.mkdir(exist_ok=True)
                for fdir in sorted(frames_src.iterdir()):
                    if not fdir.is_dir():
                        continue
                    for img_name in ("ALL_FOCUS.png", "ALL_FOCUS_clean.png"):
                        s_img = fdir / img_name
                        if s_img.is_file():
                            copy2(s_img, af_dir / f"{fdir.name}_{img_name}")
                            copied += 1
            return {"cancelled": False, "saved_path": str(dst_root), "files_saved": copied}

        file_map = {
            "csv": (out_dir / "particle_measurements.csv", f"{safe_name}_particles.csv", "csv", "保存粒子测量表 CSV"),
            "parquet": (out_dir / "particles.parquet", f"{safe_name}_particles.parquet", "parquet", "保存粒子测量表 Parquet"),
            "batch_summary": (out_dir / "batch_summary.json", f"{safe_name}_batch_summary.json", "json", "保存批次汇总 JSON"),
            "hybrid_summary": (out_dir / "hybrid_summary.json", f"{safe_name}_hybrid_summary.json", "json", "保存任务摘要 JSON"),
            "run_manifest": (out_dir / "run_manifest.json", f"{safe_name}_run_manifest.json", "json", "保存运行清单 JSON"),
        }
        src_path, def_name, ext, title = file_map[req.artifact]
        chosen = _run_save_dialog("file", init_dir, title, def_name, ext)
        if not chosen:
            return {"cancelled": True, "saved_path": None, "files_saved": 0}
        dst_file = Path(chosen).resolve()
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        if req.artifact == "csv":
            _sync_clean_exports_from_db(job_id, dst_csv=dst_file)
        elif req.artifact == "parquet":
            _sync_clean_exports_from_db(job_id, dst_parquet=dst_file)
        else:
            if not src_path.is_file():
                raise HTTPException(status_code=404, detail=f"产物尚未生成：{src_path.name}")
            copy2(src_path, dst_file)
        return {"cancelled": False, "saved_path": str(dst_file), "files_saved": 1}

    @app.post("/api/files/save-content-dialog", response_model=SaveDialogResponse)
    def save_content_via_dialog(req: SaveContentDialogRequest) -> dict[str, Any]:
        init_dir = _resolve_save_init_dir(req.initial_dir)
        title = req.title or f"保存结果文件 (.{req.file_ext})"
        chosen = _run_save_dialog("file", init_dir, title, req.default_filename, req.file_ext)
        if not chosen:
            return {"cancelled": True, "saved_path": None, "files_saved": 0}
        try:
            raw = base64.b64decode(req.content_base64)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"无效文件内容编码：{exc}") from exc
        dst = Path(chosen).resolve()
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(raw)
        return {"cancelled": False, "saved_path": str(dst), "files_saved": 1}

    # ------------------------------------------------- WebSocket Telemetry --
    @app.websocket("/ws/telemetry")
    async def ws_telemetry(ws: WebSocket):
        await ws.accept()
        await hub.register(ws)
        try:
            # Push immediate welcome snapshot
            await ws.send_text(
                json.dumps(
                    {
                        "type": "telemetry",
                        "data": job_manager.get_telemetry(),
                    },
                    ensure_ascii=False,
                )
            )
            while True:
                # Keep connection alive; accept optional client ping messages
                msg = await ws.receive_text()
                if msg.strip().lower() == "ping":
                    await ws.send_text(json.dumps({"type": "pong"}))
        except WebSocketDisconnect:
            pass
        finally:
            await hub.unregister(ws)

    # Serve built React SPA when present (enables single-process local & LAN Web access)
    frontend_dist = STUDIO_ROOT / "frontend" / "dist"
    if (frontend_dist / "index.html").is_file():
        assets_dir = frontend_dist / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="studio_assets")

        @app.get("/", include_in_schema=False)
        def serve_spa_root():
            return FileResponse(frontend_dist / "index.html")

    return app


app = create_app()
