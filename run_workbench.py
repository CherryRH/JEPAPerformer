#!/usr/bin/env python3
"""Launch the unified JEPA Performer Web Workbench."""

from __future__ import annotations

import argparse
import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the JEPA Performer Web Workbench")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    args = parser.parse_args()

    print(f"🎹 JEPA Performer Workbench running at http://{args.host}:{args.port}")
    uvicorn.run("jepa_performer.server.app:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
