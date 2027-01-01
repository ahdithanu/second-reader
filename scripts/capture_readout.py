#!/usr/bin/env python3
"""Capture a screenshot of the interactive readout at docs/index.html.

Writes docs/images/readout.png. Requires a local Chrome or Chromium binary.
Does not run the paid pipeline or touch saved results.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
READOUT = ROOT / "docs" / "index.html"
DEFAULT_OUT = ROOT / "docs" / "images" / "readout.png"

CHROME_CANDIDATES = (
    "google-chrome",
    "google-chrome-stable",
    "chromium",
    "chromium-browser",
    "chrome",
)


def find_chrome() -> str:
    for name in CHROME_CANDIDATES:
        path = shutil.which(name)
        if path:
            return path
    raise SystemExit(
        "No Chrome or Chromium binary found. Install Google Chrome or Chromium "
        "and retry."
    )


def capture(out: Path, width: int, height: int) -> None:
    if not READOUT.is_file():
        raise SystemExit(f"Readout not found: {READOUT}")

    out.parent.mkdir(parents=True, exist_ok=True)
    chrome = find_chrome()
    url = READOUT.resolve().as_uri()
    with tempfile.TemporaryDirectory(prefix="second-reader-chrome-") as profile:
        cmd = [
            chrome,
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--no-first-run",
            "--no-default-browser-check",
            "--no-sandbox",
            "--disable-dev-shm-usage",
            f"--user-data-dir={profile}",
            f"--window-size={width},{height}",
            "--virtual-time-budget=8000",
            "--timeout=15000",
            f"--screenshot={out}",
            url,
        ]
        # Chrome sometimes writes the PNG and then hangs on shutdown.
        if out.exists():
            out.unlink()
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        deadline = time.time() + 25
        try:
            while time.time() < deadline:
                if out.is_file() and out.stat().st_size > 0 and proc.poll() is not None:
                    break
                if out.is_file() and out.stat().st_size > 0:
                    time.sleep(0.4)
                    break
                if proc.poll() is not None:
                    break
                time.sleep(0.1)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()

    if not out.is_file() or out.stat().st_size == 0:
        raise SystemExit(f"Screenshot was not written: {out}")
    print(f"wrote {out} ({out.stat().st_size} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help="output PNG path (default: docs/images/readout.png)",
    )
    parser.add_argument("--width", type=int, default=1200)
    parser.add_argument(
        "--height",
        type=int,
        default=1080,
        help="viewport height in CSS pixels; tall enough to show the hero and pipeline figure",
    )
    args = parser.parse_args()
    capture(args.out, args.width, args.height)


if __name__ == "__main__":
    sys.exit(main())
