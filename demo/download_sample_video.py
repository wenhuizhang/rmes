#!/usr/bin/env python3
"""
Download a sample video from the internet for demos and integration tests.
Saves to demo/sample_video.mp4 (or path given as argument).
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

# Public-domain / free sample video URLs (short, small file)
SAMPLE_VIDEO_URLS = [
    "https://www.sample-videos.com/video321/mp4/720/big_buck_bunny_720p_1mb.mp4",
    "https://sample-videos.com/video321/mp4/720/big_buck_bunny_720p_1mb.mp4",
    "https://file-examples.com/wp-content/uploads/2017/04/SampleVideo_1280x720_1mb.mp4",
]

DEFAULT_OUTPUT = Path(__file__).resolve().parent / "sample_video.mp4"


def download_video(
    output_path: Path | str = DEFAULT_OUTPUT,
    urls: list[str] | None = None,
) -> Path:
    """Download sample video from first working URL. Returns path to saved file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    urls = urls or SAMPLE_VIDEO_URLS

    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
            if len(data) < 1000:
                continue
            output_path.write_bytes(data)
            return output_path
        except Exception as e:
            print(f"  Skip {url[:50]}...: {e}", file=sys.stderr)
            continue

    raise RuntimeError("All sample video URLs failed. Check network or try another source.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download a sample video for demos/tests.")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output file path (default: {DEFAULT_OUTPUT})",
    )
    args = parser.parse_args()
    try:
        path = download_video(args.output)
        print(f"Downloaded to {path} ({path.stat().st_size} bytes)")
    except RuntimeError as e:
        print(str(e), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
