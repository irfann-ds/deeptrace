"""Downloadable model files (weights), cached locally and verified by SHA-256.

Model files are never committed to git. Each one is pinned to an exact URL and
checksum, downloaded on first use, and reused from the cache afterwards.
"""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelAsset:
    """A file we download once and verify before use."""

    filename: str
    url: str
    sha256: str


# YuNet face detector (MIT license), from the OpenCV model zoo, pinned to a commit.
YUNET = ModelAsset(
    filename="face_detection_yunet_2026may.onnx",
    url=(
        "https://github.com/opencv/opencv_zoo/raw/26cc381e4d2594bb9f47a26eb8fd96c94a13660d/"
        "models/face_detection_yunet/face_detection_yunet_2026may.onnx"
    ),
    sha256="ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0",
)

# MediaPipe Face Landmarker (Apache 2.0), version 1.
FACE_LANDMARKER = ModelAsset(
    filename="face_landmarker_v1.task",
    url=(
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/1/face_landmarker.task"
    ),
    sha256="64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
)


def cache_dir() -> Path:
    """Where downloaded models live. Override with the DEEPTRACE_CACHE env variable."""
    root = os.environ.get("DEEPTRACE_CACHE")
    return Path(root) if root else Path.home() / ".cache" / "deeptrace"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(asset: ModelAsset, directory: Path | None = None) -> Path:
    """Return the local path of `asset`, downloading and verifying it if needed.

    Raises:
        ValueError: if the downloaded file's checksum does not match.
    """
    directory = directory or cache_dir()
    target = directory / asset.filename
    if target.is_file() and _sha256(target) == asset.sha256:
        return target

    directory.mkdir(parents=True, exist_ok=True)
    log.info("Downloading %s", asset.url)
    # Download to a temporary file first so a failed download never leaves a broken model.
    fd, tmp_name = tempfile.mkstemp(dir=directory, suffix=".part")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        urllib.request.urlretrieve(asset.url, tmp)
        actual = _sha256(tmp)
        if actual != asset.sha256:
            raise ValueError(
                f"Checksum mismatch for {asset.filename}: expected {asset.sha256}, got {actual}"
            )
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    return target
