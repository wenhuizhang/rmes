"""
Tests for video_emotion_recognition: constants, frame sampling, run() structure.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

# Project root
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from video_emotion_recognition import (
    EMOTION_CLASSES,
    EMOTION_LABELS,
    analyze_frame,
    run,
    sample_frames,
)


class TestConstants:
    """Emotion classes and labels are complete and consistent."""

    def test_emotion_classes_count(self):
        assert len(EMOTION_CLASSES) == 7

    def test_emotion_classes_are_strings(self):
        assert all(isinstance(c, str) for c in EMOTION_CLASSES)

    def test_emotion_labels_cover_all_classes(self):
        for c in EMOTION_CLASSES:
            assert c in EMOTION_LABELS, f"Missing label for {c}"
        assert len(EMOTION_LABELS) == len(EMOTION_CLASSES)

    def test_emotion_labels_are_english_strings(self):
        for k, v in EMOTION_LABELS.items():
            assert isinstance(v, str) and v
            assert k in EMOTION_CLASSES


class TestSampleFrames:
    """Frame sampling from video file."""

    def test_sample_frames_returns_list_and_metadata(self, sample_video_path):
        frames, fps, duration_sec = sample_frames(
            sample_video_path, fps_sample=5.0, max_frames=20
        )
        assert len(frames) >= 1
        assert fps > 0
        assert duration_sec >= 0
        for idx, frame in frames:
            assert isinstance(idx, int)
            assert frame is not None
            assert hasattr(frame, "shape")

    def test_sample_frames_respects_max_frames(self, sample_video_path):
        frames, _, _ = sample_frames(
            sample_video_path, fps_sample=100.0, max_frames=5
        )
        assert len(frames) <= 5

    def test_sample_frames_invalid_path_raises(self):
        with pytest.raises(RuntimeError, match="Cannot open video"):
            sample_frames(Path("/nonexistent/video.mp4"), 1.0, 60)


class TestRun:
    """Full run() pipeline structure and output shape."""

    def test_run_missing_file_raises(self):
        with pytest.raises(FileNotFoundError, match="Video file not found"):
            run("/nonexistent/video.mp4")

    def test_run_returns_frames_and_summary(self, sample_video_path):
        # Mock analyze_frame to avoid DeepFace (no face in synthetic video)
        def mock_analyze(_frame, enforce_detection=False):
            return "neutral", "Neutral", {"neutral": 100.0}

        with patch("video_emotion_recognition.analyze_frame", side_effect=mock_analyze):
            result = run(str(sample_video_path), fps_sample=5.0, max_frames=5)

        assert "frames" in result
        assert "summary" in result
        assert "error" not in result or result.get("error") is None
        assert len(result["frames"]) >= 1
        summary = result["summary"]
        assert "total_frames_analyzed" in summary
        assert "video_duration_sec" in summary
        assert "dominant_emotion" in summary
        assert "dominant_emotion_label" in summary
        assert "emotion_counts" in summary
        assert "emotion_classes" in summary
        assert summary["dominant_emotion"] == "neutral"
        assert summary["dominant_emotion_label"] == "Neutral"

    def test_run_empty_or_invalid_video_behavior(self, tmp_path):
        # Non-video file: OpenCV may open it and yield 0 frames, so run() returns error
        empty_mp4 = tmp_path / "empty.mp4"
        empty_mp4.write_bytes(b"not a video")
        result = run(str(empty_mp4), fps_sample=1.0, max_frames=5)
        if "error" in result:
            assert "No frames" in result["error"]
        else:
            assert "frames" in result and "summary" in result
            assert result["summary"]["total_frames_analyzed"] >= 0


class TestAnalyzeFrame:
    """analyze_frame return shape and label mapping (mocked to avoid DeepFace in unit tests)."""

    def test_analyze_frame_return_shape_when_mocked(self):
        with patch("deepface.DeepFace.analyze") as mock_analyze:
            mock_analyze.return_value = {
                "emotion": {"angry": 0, "disgust": 0, "fear": 0, "happy": 80, "sad": 0, "surprise": 10, "neutral": 10}
            }
            dominant, label, emotions = analyze_frame(b"dummy_frame", enforce_detection=False)
            assert dominant == "happy"
            assert label == "Happy"
            assert isinstance(emotions, dict)
            assert "happy" in emotions

    def test_analyze_frame_surprise_as_excited_when_enabled(self):
        with patch("video_emotion_recognition.SURPRISE_AS_EXCITED", True):
            with patch("deepface.DeepFace.analyze") as mock_analyze:
                mock_analyze.return_value = {
                    "emotion": {"angry": 0, "disgust": 0, "fear": 0, "happy": 0, "sad": 0, "surprise": 90, "neutral": 10}
                }
                dominant, label, _ = analyze_frame(b"dummy_frame", enforce_detection=False)
            assert dominant == "surprise"
            assert label == "Excited"


@pytest.mark.integration
class TestIntegration:
    """Integration tests: real video file and full pipeline (optional, slower)."""

    def test_run_on_demo_video_if_present(self):
        demo_video = ROOT / "demo" / "sample_video.mp4"
        if not demo_video.is_file():
            pytest.skip("Demo video not found; run demo/download_sample_video.py first")
        result = run(str(demo_video), fps_sample=0.5, max_frames=3)
        assert "frames" in result
        assert "summary" in result
        if "error" not in result:
            assert result["summary"]["total_frames_analyzed"] >= 1
            assert result["summary"]["dominant_emotion"] in EMOTION_CLASSES + [None]
