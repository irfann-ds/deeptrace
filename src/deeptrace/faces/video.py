"""Reading a fixed number of evenly spaced frames from a video."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoInfo:
    frame_count: int
    fps: float
    width: int
    height: int

    @property
    def duration_s(self) -> float:
        return self.frame_count / self.fps if self.fps > 0 else 0.0


def sample_frame_indices(frame_count: int, num_frames: int) -> list[int]:
    """Pick `num_frames` frame indices spread evenly over the video.

    Takes the middle frame of each of `num_frames` equal segments, so the first
    and last frames (often black or a fade) are avoided. Short videos return every frame.
    """
    if frame_count <= 0 or num_frames <= 0:
        return []
    if num_frames >= frame_count:
        return list(range(frame_count))
    edges = np.linspace(0, frame_count, num_frames + 1)
    return [int((a + b) / 2) for a, b in zip(edges[:-1], edges[1:], strict=True)]


def _open(path: str | Path) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {path}")
    return cap


def count_frames(path: str | Path) -> int:
    """Count frames by decoding headers. Slower but exact, unlike the file's metadata."""
    cap = _open(path)
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    return n


def video_info(path: str | Path) -> VideoInfo:
    cap = _open(path)
    info = VideoInfo(
        frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        fps=float(cap.get(cv2.CAP_PROP_FPS)),
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    cap.release()
    if info.frame_count <= 0:  # some containers don't store a frame count
        info = VideoInfo(count_frames(path), info.fps, info.width, info.height)
    return info


def iter_frames(
    path: str | Path, num_frames: int = 32, first: int | None = None
) -> Iterator[tuple[int, float, np.ndarray]]:
    """Yield (frame_index, timestamp_seconds, BGR frame) for evenly spaced frames.

    `first` limits the sampling to the first N frames of the video.

    Reads the video front to back and only decodes the frames we keep. That is
    slower than seeking but exact: seeking lands on the wrong frame in many codecs.
    """
    info = video_info(path)
    count = info.frame_count if first is None else min(first, info.frame_count)
    wanted = sample_frame_indices(count, num_frames)
    if not wanted:
        return
    targets = set(wanted)
    last = wanted[-1]
    cap = _open(path)
    try:
        index = 0
        while index <= last and cap.grab():
            if index in targets:
                ok, frame = cap.retrieve()
                if ok:
                    t = index / info.fps if info.fps > 0 else 0.0
                    yield index, t, frame
            index += 1
    finally:
        cap.release()
