"""Make a fake-looking face out of a single real one.

Face swaps paste a changed face onto a frame. That leaves small mismatches
between the inside and the outside of the pasted area: colour, sharpness,
position, and a soft edge. Here we copy a real face, alter the copy slightly and
paste it back onto itself. A detector trained on these has to learn the pasting
marks, not the look of one deepfake tool.

The idea is from Shiohara and Yamasaki, "Detecting Deepfakes with Self-Blended
Images", CVPR 2022. This is our own implementation with our own steps and
settings, so results will not match the paper exactly.
"""

from __future__ import annotations

import cv2
import numpy as np

# MediaPipe landmark numbers.
_NOSE_BRIDGE = 168
_LIPS = (61, 291, 0, 17, 37, 267, 84, 314)
_EYES_AND_BROWS = (33, 133, 263, 362, 70, 105, 107, 300, 334, 336, 159, 386, 145, 374)
_NOSE = (1, 2, 98, 327, 168)


def _region(landmarks: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Pick which part of the face gets pasted. Returns its outline points."""
    kind = rng.choice(["face", "inner", "lower", "mouth"], p=[0.5, 0.2, 0.2, 0.1])
    if kind == "inner":  # eyes, nose and mouth
        points = landmarks[list(_EYES_AND_BROWS + _NOSE + _LIPS)]
    elif kind == "lower":  # everything below the nose bridge
        points = landmarks[landmarks[:, 1] > landmarks[_NOSE_BRIDGE, 1]]
    elif kind == "mouth":
        lips = landmarks[list(_LIPS)]
        points = lips.mean(axis=0) + (lips - lips.mean(axis=0)) * 1.8
    else:
        points = landmarks
    return cv2.convexHull(points.astype(np.float32))[:, 0]


def paste_mask(
    shape: tuple[int, int], landmarks: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """A soft-edged mask (0 to 1) over part of the face, with an irregular outline."""
    h, w = shape
    outline = _region(landmarks, rng)
    face_size = float(np.ptp(landmarks[:, 1]))

    mask = np.zeros((h, w), np.float32)
    cv2.fillPoly(mask, [np.round(outline).astype(np.int32)], 1.0)

    # Bend the outline by moving pixels along a smooth random pattern.
    bend = rng.uniform(0, 0.05) * face_size
    shifts = rng.uniform(-bend, bend, (2, 5, 5)).astype(np.float32)
    dx, dy = (cv2.resize(s, (w, h), interpolation=cv2.INTER_CUBIC) for s in shifts)
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    mask = cv2.remap(mask, xs + dx, ys + dy, cv2.INTER_LINEAR)

    # Shrink first, so the soft edge stays mostly inside the face. Small areas get a
    # thinner edge, or nothing would be left of them.
    thickness = cv2.distanceTransform((mask > 0.5).astype(np.uint8), cv2.DIST_L2, 5).max()
    softness = max(0.5, rng.uniform(0.03, 0.2) * thickness)
    size = 2 * round(softness) + 1
    mask = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    mask = cv2.GaussianBlur(mask, (0, 0), softness)

    # Half of the pastes are partly see-through.
    return mask * (1.0 if rng.random() < 0.5 else rng.uniform(0.4, 1.0))


def change_look(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Slightly change the colour and sharpness of an image."""
    out = image.astype(np.float32)
    out = out * rng.uniform(0.93, 1.07, 3) + rng.uniform(-8, 8, 3)  # each colour on its own
    middle = out.mean()
    out = (out - middle) * rng.uniform(0.88, 1.12) + middle + rng.uniform(-10, 10)
    grey = out.mean(axis=2, keepdims=True)
    out = grey + (out - grey) * rng.uniform(0.8, 1.2)
    out = np.clip(out, 0, 255).astype(np.uint8)

    # Blur only sometimes and mildly. With strong, frequent blur, a detector learned
    # "blurry face means fake" and missed sharp fakes such as FaceSwap.
    h, w = out.shape[:2]
    detail = rng.random()
    if detail < 0.25:  # lose detail, like a face generated at a low resolution
        scale = rng.uniform(0.5, 0.9)
        small = cv2.resize(out, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    if detail < 0.6:
        soft = cv2.GaussianBlur(out, (0, 0), 1.5)  # sharpen
        amount = rng.uniform(0.2, 0.8)
        return cv2.addWeighted(out, 1 + amount, soft, -amount, 0)
    return out  # colour change only


def self_blend(
    image: np.ndarray, landmarks: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Paste a changed copy of a real face onto itself.

    Args:
        image: BGR face crop.
        landmarks: (478, 2) MediaPipe points in pixels of that crop.

    Returns:
        The blended image, and the mask (0 to 1) that shows where it was pasted.
    """
    h, w = image.shape[:2]
    face, background = image, image
    # Change either side, so "the odd-looking part" is not always the face.
    if rng.random() < 0.5:
        face = change_look(image, rng)
    else:
        background = change_look(image, rng)

    # In half of them, move and resize the copy a little, so its features don't line up
    # perfectly. Moving also softens the image, so do it sharply and not every time.
    if rng.random() < 0.5:
        center = landmarks.mean(axis=0)
        move = cv2.getRotationMatrix2D(
            (float(center[0]), float(center[1])), rng.uniform(-2, 2), rng.uniform(0.96, 1.04)
        )
        move[:, 2] += rng.uniform(-0.02, 0.02, 2) * np.ptp(landmarks[:, 1])
        face = cv2.warpAffine(
            face, move, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT
        )

    mask = paste_mask((h, w), landmarks, rng)
    weight = mask[..., None]
    blended = weight * face + (1 - weight) * background
    return np.clip(np.round(blended), 0, 255).astype(np.uint8), mask
