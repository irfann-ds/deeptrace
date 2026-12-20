"""Random changes to training images, so the model copes with real-world quality.

Every change is applied to real and fake images alike. Otherwise the model could
learn "compressed means fake" instead of what a fake looks like.
"""

from __future__ import annotations

import cv2
import numpy as np


def augment(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Randomly flip, tilt, recolour, shrink, blur and compress a BGR face crop."""
    h, w = image.shape[:2]
    out = image
    if rng.random() < 0.5:
        out = out[:, ::-1]

    # Heads in FaceForensics++ are tilted up to about 15 degrees.
    move = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-15, 15), rng.uniform(0.95, 1.15))
    move[:, 2] += rng.uniform(-0.04, 0.04, 2) * (w, h)
    out = cv2.warpAffine(out, move, (w, h), flags=cv2.INTER_LINEAR)

    if rng.random() < 0.5:
        out = out * rng.uniform(0.8, 1.2) + rng.uniform(-20, 20) + rng.uniform(-10, 10, 3)
        out = np.clip(out, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        scale = rng.uniform(0.35, 0.9)
        small = cv2.resize(out, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    if rng.random() < 0.15:
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.4, 1.5))
    if rng.random() < 0.5:
        quality = int(rng.integers(40, 96))
        _, data = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, quality])
        out = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return out
