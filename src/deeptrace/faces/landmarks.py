"""Dense face landmarks with MediaPipe (needs the `train` extra).

MediaPipe finds 478 points on a face, enough to draw its outline. Training uses
them to blend faces. Detecting deepfakes does not need them.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from deeptrace.assets import FACE_LANDMARKER, fetch

NUM_LANDMARKS = 478


class LandmarkFinder:
    """Finds the landmarks of the one face in a face crop."""

    def __init__(self, model_path: str | Path | None = None, min_score: float = 0.2) -> None:
        # The score is low because YuNet already decided that the crop shows a face.
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path or fetch(FACE_LANDMARKER))),
            num_faces=1,
            min_face_detection_confidence=min_score,
            min_face_presence_confidence=min_score,
        )
        self._model = vision.FaceLandmarker.create_from_options(options)

    def find(self, crop: np.ndarray) -> np.ndarray | None:
        """Return the (478, 2) landmarks of a BGR crop in pixels, or None if there is no face."""
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        result = self._model.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if not result.face_landmarks:
            return None
        h, w = crop.shape[:2]
        return np.array([[p.x * w, p.y * h] for p in result.face_landmarks[0]], np.float32)
