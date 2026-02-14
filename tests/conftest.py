"""
Pytest fixtures for video emotion recognition tests.
Provides a small synthetic video (no network) for unit tests.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def sample_video_path(tmp_path_factory):
    """Create a short synthetic video file (few frames) for testing without network."""
    try:
        import cv2
    except ImportError:
        pytest.skip("opencv-python-headless not installed")

    path = tmp_path_factory.mktemp("video") / "sample.mp4"
    # Small frame size, few frames
    w, h, n_frames = 320, 240, 15
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(path), fourcc, 10.0, (w, h))
    try:
        import numpy as np
    except ImportError:
        pytest.skip("numpy not installed (required for opencv frame arrays)")
    for _ in range(n_frames):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        out.write(frame)
    out.release()
    return Path(path)
