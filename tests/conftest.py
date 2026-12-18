"""Shared test fixtures.

Test images come from scikit-image's built-in "astronaut" photo: a NASA portrait
of Eileen Collins, in the public domain. No dataset images are used in tests.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from skimage import data

from deeptrace.faces import FaceDetector


@pytest.fixture(scope="session")
def astronaut() -> np.ndarray:
    """512x512 BGR photo with one face."""
    return cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)


@pytest.fixture(scope="session")
def detector() -> FaceDetector:
    return FaceDetector()


@pytest.fixture
def astronaut_video(tmp_path: Path, astronaut: np.ndarray) -> Path:
    """A 2-second, 20-frame video of the astronaut drifting slowly to the right."""
    path = tmp_path / "astronaut.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (512, 512))
    assert writer.isOpened(), "MJPG video writer not available"
    for i in range(20):
        shift = np.float32([[1, 0, i * 2], [0, 1, 0]])
        writer.write(cv2.warpAffine(astronaut, shift, (512, 512)))
    writer.release()
    return path
