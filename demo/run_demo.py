#!/usr/bin/env python3
"""
Demo: run video emotion recognition on a sample video.
Downloads the sample video if it does not exist, then runs the recognition pipeline.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Add project root so we can import video_emotion_recognition
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from video_emotion_recognition import run

DEMO_VIDEO = Path(__file__).resolve().parent / "sample_video.mp4"


def main() -> None:
    if not DEMO_VIDEO.is_file():
        print("Sample video not found. Downloading...")
        try:
            from download_sample_video import download_video
            download_video(DEMO_VIDEO)
        except Exception as e:
            print(f"Download failed: {e}", file=sys.stderr)
            sys.exit(1)

    print(f"Running emotion recognition on {DEMO_VIDEO.name} (max 10 frames for quick demo)...")
    result = run(str(DEMO_VIDEO), fps_sample=0.5, max_frames=10)

    if "error" in result:
        print(result["error"], file=sys.stderr)
        sys.exit(1)

    s = result["summary"]
    print("\n========== Demo Summary ==========")
    print(f"Frames analyzed: {s['total_frames_analyzed']}")
    print(f"Video duration (s): {s['video_duration_sec']}")
    print(f"Dominant emotion: {s['dominant_emotion_label']} ({s['dominant_emotion']})")
    print("Emotion counts:", s["emotion_counts"])
    print("\nDone.")


if __name__ == "__main__":
    main()
