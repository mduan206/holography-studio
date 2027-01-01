r"""CLI Automation Runner for HoloResNet Studio Batch Combustion Suites.

Automatically discovers nested subfolders and splits non-contiguous frame numbers into
independent combustion segments, submits `segments × models` with full tunable diagnostic
parameters, writes directly into HoloResNet Studio's DuckDB (either via running Studio HTTP
API or headless in-process), and exports a consolidated `suite_summary.csv`.

Examples:
  # 1. Dry-run discovery & storage estimate on E:\Lab_data\测试集_18帧
  python scripts/run_batch_suite.py --root "E:\Lab_data\测试集_18帧" --models planb_selective_sup clean_pod4 ortho_dual_pga --dry-run

  # 2. Run 3 core models on all 38 segments in balanced storage mode (~1.1 MB/frame)
  python scripts/run_batch_suite.py --root "E:\Lab_data\测试集_18帧" --models planb_selective_sup clean_pod4 ortho_dual_pga --storage balanced --wait

  # 3. Filter specific conditions & run particles + ALGO-004/005 + ALGO-003
  python scripts/run_batch_suite.py --root "E:\Lab_data\测试集_18帧" --conditions case1_cf4 mg_cf4_qyl_neo25 --models planb_selective_sup --focus-mode particles --storage compact --wait
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import time
from typing import Any
import urllib.error
import urllib.request

STUDIO_ROOT = Path(__file__).resolve().parents[1]
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from backend.config import SUPPORTED_PIPELINES


def _http_json(base_url: str, method: str, path: str, body: dict[str, Any] | None = None, timeout: float = 30.0) -> Any:
    url = f"{base_url.rstrip('/')}{path}"
    data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _server_alive(base_url: str) -> bool:
    try:
        res = _http_json(base_url, "GET", "/api/health", timeout=2.0)
        return res.get("status") == "ok"
    except Exception:
        return False


def _print_discovery_table(disc: dict[str, Any], models: list[str], storage: str) -> None:
    segs = disc["segments"]
    total_f = sum(s["frame_count"] for s in segs)
    mb_f = disc["storage_profiles"][storage]["mb_per_frame"]
    est_mb = total_f * len(models) * mb_f
    print(f"\n=== 自动识别结果: {disc['root_dir']} ===")
    print(
        f"工况数: {disc['condition_count']} | 燃烧片段数: {len(segs)} | 帧总数: {total_f} | "
        f"光学分布: {disc['optics_breakdown']}"
    )
    print(
        f"模型数: {len(models)} ({', '.join(models)}) | 计划任务: {len(segs) * len(models)} 个 | "
        f"总推理帧: {total_f * len(models)}"
    )
    print(
        f"存储策略: {storage} (~{mb_f:.2f} MB/帧) | 预计占盘: {est_mb / 1024:.2f} GB ({est_mb:.0f} MB) | "
        f"磁盘剩余: {disc['disk_free_gb']:.1f} GB"
    )
    print("-" * 108)
    print(f"{'ID':<8} {'Condition':<20} {'Segment':<22} {'Frames':>8} {'Range':<18} {'Opt':<4} {'Shape/Mode'}")
    print("-" * 108)
    for s in segs:
        rng = (
            f"{s['frame_start_num']}-{s['frame_end_num']}"
            if s.get("frame_start_num") is not None
            else "seq"
        )
        shp = f"{s['image_shape'][1]}x{s['image_shape'][0]}" if s.get("image_shape") else "-"
        mode = s.get("image_mode") or "-"
        opt_flag = s["optics"] + ("" if s.get("optics_inferred", True) else "*")
        print(
            f"{s['segment_id']:<8} {s['condition'][:20]:<20} {s['segment_name'][:22]:<22} "
            f"{s['frame_count']:>8} {rng:<18} {opt_flag:<4} {shp} ({mode})"
        )
    print("-" * 108)


def _export_summary_csv(suite: dict[str, Any], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "job_id", "name", "status", "pipeline", "optics", "focus_mode",
        "total_frames", "completed_frames", "particle_count", "sized_particle_count",
        "d10_um", "d50_um", "d90_um", "mean_diameter_um", "smd_d32_um",
        "elapsed_seconds", "fps", "disk_mb",
    ]
    temporary = out_csv.with_name(out_csv.name + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for j in suite.get("jobs") or []:
            w.writerow(j)
    temporary.replace(out_csv)
    print(f"\n[OK] 套件汇总表已写入: {out_csv}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="HoloResNet Studio 批量燃烧片段自动化处理脚本")
    p.add_argument("--root", required=True, help="实拍根目录（支持多级子文件夹与帧号断层自动拆分）")
    p.add_argument("--name", default=None, help="自定义批量套件名称")
    p.add_argument(
        "--models",
        nargs="+",
        default=["planb_selective_sup"],
        help=f"要运行的模型管道列表（可选: {', '.join(SUPPORTED_PIPELINES)}）",
    )
    p.add_argument("--conditions", nargs="*", default=None, help="仅运行指定工况名（如 case1_cf2 mg_cf4_qyl_neo25）")
    p.add_argument("--max-frame-gap", type=int, default=2, help="断帧阈值：帧序号差 > 此值自动拆为新片段 (默认 2)")
    p.add_argument("--min-segment-frames", type=int, default=3, help="过滤小于此帧数的片段 (默认 3)")
    p.add_argument("--max-frames-per-segment", type=int, default=None, help="每段最多截取帧数（默认全部）")
    p.add_argument("--sample-mode", choices=("center", "head", "stride"), default="center", help="超长片段截取模式")
    p.add_argument("--regex", default=None, help="可选文件名正则过滤")

    # Tunable diagnostic parameters
    p.add_argument("--focus-mode", choices=("learned", "particles"), default="learned")
    p.add_argument("--v5-band-mode", choices=("auto", "native", "full100", "band_5cm", "stitch_2band"), default="auto")
    p.add_argument("--v5-z-min", type=float, default=0.0)
    p.add_argument("--v5-z-max", type=float, default=100.0)
    p.add_argument("--substrate-mode", choices=("auto", "frame", "band", "off"), default="auto")
    p.add_argument("--dense-k600-thresh", type=float, default=None, help="设置后解锁 K=600 密集场检测（如 0.20）")
    p.add_argument("--no-high-fidelity-sizing", action="store_true")
    p.add_argument("--no-algo004", action="store_true", help="关闭 ALGO-004 复数波前级联精对焦")
    p.add_argument("--no-algo005", action="store_true", help="关闭 ALGO-005 全形态亚像素 FWHM 分割")
    p.add_argument("--no-soot-review", action="store_true", help="关闭 ALGO-003 大颗粒防烟炱复查")
    p.add_argument("--no-diagnostics", action="store_true", help="不落盘诊断热图")

    # Storage & scheduling
    p.add_argument("--storage", choices=("full", "balanced", "compact"), default="balanced", help="存储策略 (默认 balanced)")
    p.add_argument("--order", choices=("by_model", "by_segment"), default="by_segment")
    p.add_argument("--no-skip-existing", action="store_true", help="即使已有同名完成任务也重新计算")
    p.add_argument("--api-url", default="http://127.0.0.1:8765", help="运行中的 Studio 后端地址")
    p.add_argument("--headless", action="store_true", help="强制本地进程内直接运行（不连接 8765 服务）")
    p.add_argument("--expected-data-dir", type=Path, help="要求已运行服务使用指定数据目录，校验失败时退出")
    p.add_argument("--expected-segments", type=int, help="提交前校验识别出的片段数")
    p.add_argument("--expected-frames", type=int, help="提交前校验每个模型的总输入帧数")
    p.add_argument("--wait", action="store_true", help="等待全部任务完成并实时打印进度")
    p.add_argument("--summary-csv", default=None, help="完成后导出汇总 CSV 路径")
    p.add_argument("--dry-run", action="store_true", help="仅扫描识别片段并估算存储，不执行 GPU 推理")
    return p


def main() -> int:
    args = build_parser().parse_args()
    use_http = (not args.headless) and _server_alive(args.api_url)
    if args.expected_data_dir is not None:
        if not use_http:
            raise SystemExit("指定的数据目录要求连接已运行的 Studio 服务。")
        health = _http_json(args.api_url, "GET", "/api/health")
        if health.get("service") != "holoresnet-studio" or Path(health["data_dir"]).resolve() != args.expected_data_dir.resolve():
            raise SystemExit("当前 Studio 服务或数据目录与预期不符。")

    disc_req = {
        "root_dir": args.root,
        "max_frame_gap": args.max_frame_gap,
        "min_segment_frames": args.min_segment_frames,
        "max_frames_per_segment": args.max_frames_per_segment,
        "sample_mode": args.sample_mode,
        "filename_regex": args.regex,
    }

    if use_http:
        print(f"[Mode] 已检测到运行中的 HoloResNet Studio 服务 ({args.api_url})，将通过 API 协同提交。")
        disc = _http_json(args.api_url, "POST", "/api/batch-suite/discover", disc_req)
    else:
        from backend.app import _discover_calibrations
        from backend.batch_suite import discover_combustion_segments

        print("[Mode] Studio 服务未运行，将使用本地进程直连 studio.duckdb（完成后打开 Studio 即可直接查看全部结果）。")
        disc = discover_combustion_segments(
            args.root,
            calibrations_by_optics=_discover_calibrations(),
            max_frame_gap=args.max_frame_gap,
            min_segment_frames=args.min_segment_frames,
            max_frames_per_segment=args.max_frames_per_segment,
            sample_mode=args.sample_mode,
            filename_regex=args.regex,
        )

    if args.conditions:
        wanted = {c.casefold() for c in args.conditions}
        disc["segments"] = [s for s in disc["segments"] if s["condition"].casefold() in wanted]

    segment_count = len(disc["segments"])
    frame_count = sum(s["frame_count"] for s in disc["segments"])
    if args.expected_segments is not None and args.expected_segments != segment_count:
        raise SystemExit(f"片段数不符：{segment_count}，预期 {args.expected_segments}")
    if args.expected_frames is not None and args.expected_frames != frame_count:
        raise SystemExit(f"帧数不符：{frame_count}，预期 {args.expected_frames}")

    _print_discovery_table(disc, args.models, args.storage)
    if args.dry_run:
        print("[Dry-Run] 仅扫描预览，未提交任务。")
        return 0
    if not disc["segments"]:
        print("[Warn] 没有匹配的燃烧片段，已退出。")
        return 1

    submit_payload = {
        "name": args.name,
        "root_dir": disc["root_dir"],
        "segments": [
            {
                "segment_id": s["segment_id"],
                "condition": s["condition"],
                "segment_name": s["segment_name"],
                "display_name": s["display_name"],
                "directory": s["directory"],
                "optics": s["optics"],
                "lens_calibration": s["lens_calibration"],
                "images": s["images"],
            }
            for s in disc["segments"]
        ],
        "pipelines": args.models,
        "focus_mode": args.focus_mode,
        "substrate_mode": args.substrate_mode,
        "max_particles_per_frame": 600 if args.dense_k600_thresh is not None else 350,
        "b5_score_threshold": args.dense_k600_thresh,
        "save_diagnostics": not args.no_diagnostics,
        "high_fidelity_sizing": not args.no_high_fidelity_sizing,
        "complex_physical_focus": not args.no_algo004,
        "morph_contour_sizing": not args.no_algo005,
        "large_particle_soot_review": not args.no_soot_review,
        "v5_band_mode": args.v5_band_mode,
        "v5_z_min_mm": args.v5_z_min,
        "v5_z_max_mm": args.v5_z_max,
        "storage_profile": args.storage,
        "schedule_order": args.order,
        "skip_existing": not args.no_skip_existing,
    }

    if use_http:
        suite = _http_json(args.api_url, "POST", "/api/batch-suite/submit", submit_payload, timeout=300.0)
        suite_id = suite["suite_id"]
        print(
            f"\n[Submitted] suite_id={suite_id} | name={suite['name']} | "
            f"jobs={suite['total_jobs']} (reused={suite.get('reused_jobs', 0)})"
        )
        if not args.wait:
            print("任务已进入 HoloResNet Studio 队列，可直接在软件「批量自动化套件」页查看实时进度。")
            return 0

        while True:
            st = _http_json(args.api_url, "GET", f"/api/batch-suite/{suite_id}", timeout=30.0)
            sc = st["status_counts"]
            print(
                f"\r[Progress] {st['completed_frames']}/{st['total_frames']}f ({st['progress_percent']:.1f}%) | "
                f"done={sc['completed']} run={sc['running']} queue={sc['queued']} fail={sc['failed']} | "
                f"disk={st['disk_used_mb']:.1f} MB",
                end="",
                flush=True,
            )
            if sc["queued"] == 0 and sc["running"] == 0 and sc["paused"] == 0:
                print()
                if args.summary_csv:
                    _export_summary_csv(st, Path(args.summary_csv))
                return 0 if (
                    sc["completed"] == segment_count * len(args.models)
                    and st["completed_frames"] == frame_count * len(args.models)
                ) else 2
            time.sleep(5.0)

    # Headless in-process execution directly against Studio's DuckDB & FastAPI routes
    from fastapi.testclient import TestClient
    from backend.app import create_app

    app = create_app(telemetry_interval_s=60.0)
    with TestClient(app) as client:
        r = client.post("/api/batch-suite/submit", json=submit_payload)
        if r.status_code >= 400:
            print(f"[Error] 提交失败: {r.status_code} {r.text}")
            return 1
        suite = r.json()
        suite_id = suite["suite_id"]
        print(f"\n[Headless Running] suite_id={suite_id} | jobs={suite['total_jobs']} | storage={args.storage}")
        while True:
            st = client.get(f"/api/batch-suite/{suite_id}").json()
            sc = st["status_counts"]
            print(
                f"\r[Progress] {st['completed_frames']}/{st['total_frames']}f ({st['progress_percent']:.1f}%) | "
                f"done={sc['completed']} run={sc['running']} queue={sc['queued']} fail={sc['failed']} | "
                f"disk={st['disk_used_mb']:.1f} MB",
                end="",
                flush=True,
            )
            if sc["queued"] == 0 and sc["running"] == 0 and sc["paused"] == 0:
                print()
                out_csv = Path(args.summary_csv) if args.summary_csv else Path(app.state.data_dir) / f"{suite_id}_summary.csv"
                _export_summary_csv(st, out_csv)
                return 0 if (
                    sc["completed"] == segment_count * len(args.models)
                    and st["completed_frames"] == frame_count * len(args.models)
                ) else 2
            time.sleep(1.5)


if __name__ == "__main__":
    raise SystemExit(main())
