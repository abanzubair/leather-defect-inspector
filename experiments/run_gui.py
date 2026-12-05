"""Launch the Stop-Inspect-Plotter Web GUI inside experiments/."""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path
import webbrowser

import uvicorn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _open_browser_when_ready(url: str) -> None:
    time.sleep(1.2)
    webbrowser.open(url)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Launch the Stop-Inspect-Plotter Leather Inspection & G-code Web GUI."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8001, help="Bind port (default: 8001)")
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Start server without automatically opening a browser tab.",
    )
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    print(f"Starting Stop-Inspect-Plotter GUI at {url}")
    if not args.no_browser:
        threading.Thread(target=_open_browser_when_ready, args=(url,), daemon=True).start()

    uvicorn.run("experiments.gui.app:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
