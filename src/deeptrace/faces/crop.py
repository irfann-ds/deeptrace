"""Cutting a square face crop out of an image.

The crop is a square around the face box, enlarged by `margin` so it includes
the face boundary (hair line, jaw, cheeks). That boundary matters: face swaps
leave their blending artifacts there. Parts of the square outside the image are
filled with black.

There is deliberately no rotation ("alignment") step yet: YuNet's five landmarks
barely follow head tilt (a face rolled 20 degrees reads as about 2), so aligning
on them would be wrong. Alignment comes back with a dense landmark model.
"""

from __future__ import annotations

import cv2
import numpy as np

from deeptrace.faces.types import Face


def square_box(face: Face, margin: float) -> tuple[float, float, float]:
    """Return (center_x, center_y, side) of the square crop region."""
    if margin <= 0:
        raise ValueError("margin must be positive")
    cx, cy = face.center
    side = max(face.box[2], face.box[3]) * margin
    return cx, cy, side


def crop_face(
    image: np.ndarray,
    face: Face,
    margin: float = 1.3,
    size: int | None = 224,
) -> np.ndarray:
    """Cut out a square face crop.

    Args:
        image: BGR image the face was detected in.
        face: the detection.
        margin: how much larger than the face box the crop is (1.3 = 30% larger).
        size: output side in pixels; None keeps the native resolution.
    """
    cx, cy, side = square_box(face, margin)
    out = size if size is not None else max(1, round(side))

    # Plain integer crop (no resampling), padded where it leaves the image.
    x0 = round(cx - side / 2)
    y0 = round(cy - side / 2)
    s = max(1, round(side))
    h, w = image.shape[:2]
    crop = np.zeros((s, s, image.shape[2]), dtype=image.dtype)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(w, x0 + s), min(h, y0 + s)
    if sx1 > sx0 and sy1 > sy0:
        crop[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = image[sy0:sy1, sx0:sx1]

    if s == out:
        return crop
    # INTER_AREA when shrinking avoids aliasing; INTER_CUBIC when enlarging small faces.
    interpolation = cv2.INTER_AREA if out < s else cv2.INTER_CUBIC
    return cv2.resize(crop, (out, out), interpolation=interpolation)
