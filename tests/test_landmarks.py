import cv2
import numpy as np
import pytest

from deeptrace.faces import crop_face
from deeptrace.faces.landmarks import LandmarkFinder

pytestmark = pytest.mark.model


def _tilt(points):
    right, left = points[[33, 133]].mean(0), points[[263, 362]].mean(0)
    return np.degrees(np.arctan2(left[1] - right[1], left[0] - right[0]))


def test_landmarks_follow_head_tilt(astronaut, detector):
    crop = crop_face(astronaut, detector.detect(astronaut)[0])
    finder = LandmarkFinder()
    straight = finder.find(crop)
    assert straight.shape == (478, 2)
    turn = cv2.getRotationMatrix2D((112, 112), 20, 1)
    tilted = finder.find(cv2.warpAffine(crop, turn, (224, 224)))
    assert _tilt(straight) - _tilt(tilted) == pytest.approx(20, abs=3)


def test_no_face_gives_none():
    assert LandmarkFinder().find(np.full((224, 224, 3), 128, np.uint8)) is None
