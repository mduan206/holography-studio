"""CLI entrypoint to run the HoloResNet Studio FastAPI + WebSocket backend."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import threading
import time

STUDIO_ROOT = Path(__file__).resolve().parents[1]
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

import uvicorn

def main() -> int:
    parser = argparse.ArgumentParser(description="Run HoloResNet Studio Backend Server")
    parser.add_argument("--host", default=os.environ.get("HOLORESNET_STUDIO_HOST", "127.0.0.1"),
                        help="Bind host (use 0.0.0.0 for LAN access)")
    parser.add_argument("--port", type=int, default=os.environ.get("HOLORESNET_STUDIO_PORT", "8765"),
                        help="Bind port (default: 8765)")
    parser.add_argument("--data-dir", type=Path, default=None, help="Override studio_data directory")
    parser.add_argument("--reload", action="store_true", help="Enable uvicorn auto-reload for dev")
    parser.add_argument("--desktop-stop-file", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--desktop-owner", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.data_dir is not None:
        os.environ["HOLORESNET_STUDIO_DATA_DIR"] = str(args.data_dir.resolve())

    if args.desktop_stop_file is not None:
        import psutil

        server = uvicorn.Server(uvicorn.Config("backend.app:app", host=args.host, port=args.port, log_level="info"))
        try:
            owner = psutil.Process(args.desktop_owner)
        except psutil.NoSuchProcess:
            return 1

        def wait_for_desktop_exit() -> None:
            while owner.is_running() and not args.desktop_stop_file.exists():
                time.sleep(.15)
            server.should_exit = True

        threading.Thread(target=wait_for_desktop_exit, name="studio-desktop-lifetime", daemon=True).start()
        server.run()
        return 0

    uvicorn.run(
        "backend.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
