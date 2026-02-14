#!/usr/bin/env python3
"""
Video emotion / micro-expression recognition: face detection and emotion classification
(excited, angry, happy, sad, etc.) on input video.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# All emotion classes - canonical list for classification
EMOTION_CLASSES = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "sad",
    "surprise",
    "neutral",
]

# Model key -> display label (English)
EMOTION_LABELS = {
    "angry": "Angry",
    "disgust": "Disgust",
    "fear": "Fear",
    "happy": "Happy",
    "sad": "Sad",
    "surprise": "Surprise",
    "neutral": "Neutral",
}

# When True, show "surprise" as "Excited" in output
SURPRISE_AS_EXCITED = True


def _ensure_deps():
    try:
        import cv2  # noqa: F401
    except ImportError:
        print("Please install: pip install opencv-python-headless", file=sys.stderr)
        sys.exit(1)
    try:
        from deepface import DeepFace  # noqa: F401
    except ImportError:
        print("Please install: pip install deepface", file=sys.stderr)
        sys.exit(1)


def analyze_frame(frame_bgr, enforce_detection: bool = False):
    """Run emotion analysis on a single BGR frame; return dominant key, display label, and scores."""
    from deepface import DeepFace

    try:
        result = DeepFace.analyze(
            frame_bgr,
            actions=["emotion"],
            enforce_detection=enforce_detection,
            silent=True,
        )
    except Exception as e:
        return None, None, str(e)

    if not result or (isinstance(result, list) and len(result) == 0):
        return None, None, "No face detected"

    # DeepFace may return a single dict or a list of dicts
    if isinstance(result, list):
        result = result[0]

    emotions = result.get("emotion", {})
    if not emotions:
        return None, None, "No emotion output"

    dominant = max(emotions, key=emotions.get)
    label = EMOTION_LABELS.get(dominant, dominant)
    if SURPRISE_AS_EXCITED and dominant == "surprise":
        label = "Excited"

    return dominant, label, emotions


def sample_frames(video_path: Path, fps_sample: float | None, max_frames: int | None):
    """Sample frames from video by target FPS or by max count (uniformly)."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = total / video_fps if total else 0

    # Step: if fps_sample set, sample at that rate; else sample uniformly up to max_frames
    if fps_sample is not None and fps_sample > 0:
        step = max(1, int(round(video_fps / fps_sample)))
    else:
        step = max(1, total // max(max_frames or 30, 1))

    frames = []
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % step == 0:
            frames.append((frame_idx, frame))
        frame_idx += 1
    cap.release()

    if max_frames and len(frames) > max_frames:
        # Uniformly downsample to max_frames
        indices = [int(i * (len(frames) - 1) / (max_frames - 1)) for i in range(max_frames)]
        frames = [frames[i] for i in indices]

    return frames, video_fps, duration_sec


def run(video_path: str, fps_sample: float | None = 1.0, max_frames: int | None = 60):
    """Run emotion recognition on video; return per-frame results and overall summary."""
    import cv2
    from deepface import DeepFace

    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    frames, video_fps, duration_sec = sample_frames(path, fps_sample, max_frames)
    if not frames:
        return {"error": "No frames read from video", "frames": [], "summary": {}}

    results = []
    emotion_counts = {}

    for idx, frame in frames:
        dominant, label, emotions = analyze_frame(frame, enforce_detection=False)
        t_sec = idx / video_fps

        if dominant:
            emotion_counts[dominant] = emotion_counts.get(dominant, 0) + 1

        results.append({
            "frame": idx,
            "time_sec": round(t_sec, 2),
            "dominant": dominant,
            "dominant_label": label,
            "emotions": emotions,
            "error": emotions if dominant is None else None,
        })

    # Summary: dominant by count
    summary_dominant = max(emotion_counts, key=emotion_counts.get) if emotion_counts else None
    summary_label = EMOTION_LABELS.get(summary_dominant, summary_dominant) if summary_dominant else None
    if SURPRISE_AS_EXCITED and summary_dominant == "surprise":
        summary_label = "Excited"

    summary = {
        "total_frames_analyzed": len(results),
        "video_duration_sec": round(duration_sec, 2),
        "dominant_emotion": summary_dominant,
        "dominant_emotion_label": summary_label,
        "emotion_counts": emotion_counts,
        "emotion_classes": EMOTION_CLASSES,
    }

    return {"frames": results, "summary": summary}


def main():
    parser = argparse.ArgumentParser(
        description="Video emotion recognition: detect excited, angry, happy, sad, etc."
    )
    parser.add_argument(
        "video",
        type=str,
        help="Input video path",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=1.0,
        help="Sample rate (frames per second to analyze), default 1.0",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=60,
        help="Max frames to analyze (uniformly sampled if exceeded), default 60",
    )
    parser.add_argument(
        "--no-excited",
        action="store_true",
        help="Do not show 'surprise' as 'Excited' in output",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Print per-frame emotion results",
    )
    args = parser.parse_args()

    global SURPRISE_AS_EXCITED
    SURPRISE_AS_EXCITED = not args.no_excited

    _ensure_deps()

    try:
        out = run(args.video, fps_sample=args.fps, max_frames=args.max_frames)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    if "error" in out:
        print(out["error"], file=sys.stderr)
        sys.exit(1)

    summary = out["summary"]
    print("========== Summary ==========")
    print(f"Frames analyzed: {summary['total_frames_analyzed']}")
    print(f"Video duration (s): {summary['video_duration_sec']}")
    print(f"Dominant emotion: {summary['dominant_emotion_label']} ({summary['dominant_emotion']})")
    print("Emotion counts:", summary["emotion_counts"])
    all_counts = {e: summary["emotion_counts"].get(e, 0) for e in summary["emotion_classes"]}
    print("All emotion classes:", all_counts)
    print()

    if args.verbose:
        print("---------- Per-frame ----------")
        for r in out["frames"]:
            err = r.get("error")
            if err:
                print(f"  Frame {r['frame']} ({r['time_sec']}s): no face - {err}")
            else:
                print(f"  Frame {r['frame']} ({r['time_sec']}s): {r['dominant_label']} ({r['dominant']})")


if __name__ == "__main__":
    main()
