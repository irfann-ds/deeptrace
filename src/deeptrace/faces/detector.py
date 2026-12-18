"""Face detection with YuNet (OpenCV).

YuNet is small and fast, but it only finds faces roughly 10-300 px in size.
So we shrink large images before detecting, and if nothing is found we retry
at a smaller size (that catches close-ups where the face fills the frame).
Coordinates are always mapped back to the original image.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from deeptrace.assets import YUNET, fetch
from deeptrace.faces.types import Face


def to_bgr(image: np.ndarray) -> np.ndarray:
    """Convert grayscale or BGRA images to 3-channel BGR uint8."""
    if image.dtype != np.uint8:
        raise ValueError(f"Expected a uint8 image, got {image.dtype}")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if image.ndim == 3 and image.shape[2] == 3:
        return image
    raise ValueError(f"Unsupported image shape {image.shape}")


class FaceDetector:
    """Finds faces in BGR images.

    Args:
        model_path: YuNet ONNX file. Downloaded and verified automatically if omitted.
        score_threshold: minimum confidence (0-1) to keep a detection.
        nms_threshold: overlap threshold for merging duplicate boxes.
        detect_sides: longest image side (px) to try, in order, until a face is found.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        score_threshold: float = 0.6,
        nms_threshold: float = 0.3,
        detect_sides: Sequence[int] = (640, 320),
    ) -> None:
        if not detect_sides:
            raise ValueError("detect_sides must not be empty")
        path = Path(model_path) if model_path else fetch(YUNET)
        self.score_threshold = score_threshold
        self.detect_sides = tuple(detect_sides)
        # OpenCV 5 prints a harmless "Targets are not supported" warning here; hide it.
        previous = cv2.utils.logging.getLogLevel()
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
        try:
            self._net = cv2.FaceDetectorYN.create(
                str(path), "", (320, 320), score_threshold, nms_threshold, 5000
            )
        finally:
            cv2.utils.logging.setLogLevel(previous)

    def detect(self, image: np.ndarray) -> list[Face]:
        """Return faces sorted from largest to smallest."""
        image = to_bgr(image)
        h, w = image.shape[:2]
        for side in self.detect_sides:
            scale = min(1.0, side / max(h, w))  # only ever shrink, never enlarge
            faces = self._detect_at_scale(image, scale)
            if faces:
                return sorted(faces, key=lambda f: f.area, reverse=True)
        return []

    def _detect_at_scale(self, image: np.ndarray, scale: float) -> list[Face]:
        if scale < 1.0:
            small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        else:
            small = image
        sh, sw = small.shape[:2]
        self._net.setInputSize((sw, sh))
        _, raw = self._net.detect(small)
        if raw is None:
            return []

        faces = []
        for row in raw:
            # Each row: x, y, w, h, 5 landmark (x, y) pairs, score.
            box = tuple(float(v) / scale for v in row[:4])
            landmarks = row[4:14].reshape(5, 2).astype(np.float64) / scale
            faces.append(Face(box=box, landmarks=landmarks, score=float(row[14])))
        return faces
