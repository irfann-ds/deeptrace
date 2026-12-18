"""From a file on disk (image or video) to a list of face crops."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from deeptrace.faces.crop import crop_face
from deeptrace.faces.detector import FaceDetector
from deeptrace.faces.types import FaceCrop
from deeptrace.faces.video import iter_frames

log = logging.getLogger(__name__)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


@dataclass
class CropSettings:
    margin: float = 1.3
    size: int | None = 224
    max_faces: int = 1  # per image or frame, largest first
    num_frames: int = 32  # for videos


def media_kind(path: str | Path) -> str:
    """Return "image" or "video" based on the file extension."""
    ext = Path(path).suffix.lower()
    if ext in IMAGE_EXTS:
        return "image"
    if ext in VIDEO_EXTS:
        return "video"
    raise ValueError(f"Unsupported file type '{ext}' for {path}")


def read_image(path: str | Path) -> np.ndarray:
    """Read an image as BGR, applying EXIF rotation (phone photos)."""
    data = np.fromfile(str(path), dtype=np.uint8)  # works with any characters in the path
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return image


def faces_in_frame(
    frame: np.ndarray,
    detector: FaceDetector,
    settings: CropSettings,
    source: str,
    frame_index: int | None = None,
    timestamp_s: float | None = None,
) -> list[FaceCrop]:
    crops = []
    for rank, face in enumerate(detector.detect(frame)[: settings.max_faces]):
        image = crop_face(frame, face, settings.margin, settings.size)
        crops.append(
            FaceCrop(image, face, source, frame_index, timestamp_s, extra={"face_rank": rank})
        )
    return crops


def extract_faces(
    path: str | Path, detector: FaceDetector, settings: CropSettings | None = None
) -> list[FaceCrop]:
    """Detect and crop faces from an image or video file."""
    settings = settings or CropSettings()
    source = str(path)
    if media_kind(path) == "image":
        crops = faces_in_frame(read_image(path), detector, settings, source)
    else:
        crops = []
        for index, t, frame in iter_frames(path, settings.num_frames):
            crops.extend(faces_in_frame(frame, detector, settings, source, index, t))
    if not crops:
        log.warning("No face found in %s", path)
    return crops
