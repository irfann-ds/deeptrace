"""Finding which face in a fake frame was actually changed.

Some FaceForensics++ videos show two people but only one face is fake. Keeping
the largest face can pick the wrong person and label a real face "fake". Fake
frame N was made from frame N of the original video, so comparing the two shows
which face changed.
"""

from __future__ import annotations

import cv2
import numpy as np

from deeptrace.faces.types import Face

# Mean difference (0-255) inside the face. Measured on 240 random fakes per method: the
# changed face scored at least 3 in over 99% of frames. Untouched faces mostly score below 3
# (compression noise), but some reach 6, so always compare the faces in a frame first.
MIN_CHANGE = 3.0


def match_original(fake: np.ndarray, original: np.ndarray) -> np.ndarray:
    """Trim the original to the fake's width.

    Face2Face and NeuralTextures cut equal strips off the left and right.
    """
    extra = original.shape[1] - fake.shape[1]
    trimmed = original[:, extra // 2 : extra // 2 + fake.shape[1]] if extra > 0 else original
    if trimmed.shape != fake.shape:
        raise ValueError(f"Frames don't match: {fake.shape} and {original.shape}")
    return trimmed


def face_change(fake: np.ndarray, original: np.ndarray, face: Face) -> float:
    """Mean difference between two matching frames over the inner part of a face."""
    x, y, w, h = face.box
    x0, x1 = max(0, round(x + 0.2 * w)), max(0, round(x + 0.8 * w))
    y0, y1 = max(0, round(y + 0.25 * h)), max(0, round(y + 0.9 * h))
    a, b = fake[y0:y1, x0:x1], original[y0:y1, x0:x1]
    return float(cv2.absdiff(a, b).mean()) if a.size else 0.0


def changed_face(
    fake: np.ndarray, original: np.ndarray, faces: list[Face], min_change: float = MIN_CHANGE
) -> Face | None:
    """The face that differs most from the original, or None if none really changed."""
    if not faces:
        return None
    original = match_original(fake, original)
    best = max(faces, key=lambda f: face_change(fake, original, f))
    return best if face_change(fake, original, best) >= min_change else None
