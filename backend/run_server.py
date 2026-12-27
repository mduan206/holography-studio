"""CLI entrypoint to run the HoloResNet Studio FastAPI + WebSocket backend."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

STUDIO_ROOT = Path(__file__).resolve().parents[1]
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

import uvicorn

from backend.config import DEFAULT_HOST, DEFAULT_PORT


def main() -> int:
    parser = argparse.ArgumentParser(description="Run HoloResNet Studio Backend Server")
    parser.add_argument("--host", default=DEFAULT_HOST, help="Bind host (use 0.0.0.0 for LAN access)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Bind port (default: 8765)")
    parser.add_argument("--data-dir", type=Path, default=None, help="Override studio_data directory")
    parser.add_argument("--reload", action="store_true", help="Enable uvicorn auto-reload for dev")
    args = parser.parse_args()

    if args.data_dir is not None:
        import os
        os.environ["HOLORESNET_STUDIO_DATA_DIR"] = str(args.data_dir.resolve())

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
