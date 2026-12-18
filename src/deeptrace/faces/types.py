"""Data types shared by the face pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Order of YuNet's five landmarks. "Right" means the person's right,
# which appears on the left side of the image.
LANDMARK_NAMES = ("right_eye", "left_eye", "nose_tip", "mouth_right", "mouth_left")


@dataclass
class Face:
    """One detected face, in pixel coordinates of the original image."""

    box: tuple[float, float, float, float]  # x, y, width, height
    landmarks: np.ndarray  # shape (5, 2), see LANDMARK_NAMES
    score: float

    @property
    def area(self) -> float:
        return self.box[2] * self.box[3]

    @property
    def center(self) -> tuple[float, float]:
        x, y, w, h = self.box
        return x + w / 2, y + h / 2

    def to_dict(self) -> dict:
        return {
            "box": [round(float(v), 2) for v in self.box],
            "landmarks": np.round(self.landmarks, 2).tolist(),
            "score": round(float(self.score), 4),
        }


@dataclass
class FaceCrop:
    """A cropped face image plus where it came from."""

    image: np.ndarray  # BGR, uint8, square
    face: Face
    source: str
    frame_index: int | None = None  # None for still images
    timestamp_s: float | None = None
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "frame_index": self.frame_index,
            "timestamp_s": None if self.timestamp_s is None else round(self.timestamp_s, 3),
            "crop_size": list(self.image.shape[:2]),
            **self.face.to_dict(),
            **self.extra,
        }
