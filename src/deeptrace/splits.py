"""Which videos belong to train, val and test, and which are real or fake.

FaceForensics++ uses the official splits (ffpp_splits/*.json, copied from
https://github.com/ondyari/FaceForensics/tree/master/dataset/splits). They list
pairs of video ids that were swapped with each other, so both videos of a pair,
and the fakes made from them, always land in the same split.

Google's DeepFakes Detection videos (DFD) are only ever used for testing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

SPLITS = ("train", "val", "test")
FFPP_METHODS = ("Deepfakes", "Face2Face", "FaceShifter", "FaceSwap", "NeuralTextures")


@dataclass(frozen=True)
class Video:
    path: Path
    split: str
    fake: bool
    method: str  # "real" or the name of the manipulation
    source_ids: tuple[str, ...]  # original videos (FF++) or actors (DFD) it was made from
    # FF++ only: the same video with a different face, to see which person was changed.
    # Fakes are compared with their original, originals with their Deepfakes version.
    compare_to: Path | None = None


def ffpp_pairs(split: str) -> list[tuple[str, str]]:
    """Official pairs of FaceForensics++ video ids for one split."""
    text = (files("deeptrace") / "ffpp_splits" / f"{split}.json").read_text()
    return [(a, b) for a, b in json.loads(text)]


def _video_dir(root: Path, kind: str, name: str) -> Path:
    return root / f"{kind}_sequences" / name / "c23" / "videos"


def ffpp_videos(root: Path, split: str) -> list[Video]:
    """All FaceForensics++ videos of one split: the originals and their fakes."""
    videos = []
    for a, b in ffpp_pairs(split):
        for vid, other in ((a, b), (b, a)):
            path = _video_dir(root, "original", "youtube") / f"{vid}.mp4"
            fake = _video_dir(root, "manipulated", "Deepfakes") / f"{vid}_{other}.mp4"
            videos.append(Video(path, split, False, "real", (vid,), fake))
        for method in FFPP_METHODS:
            for ids in ((a, b), (b, a)):
                path = _video_dir(root, "manipulated", method) / f"{'_'.join(ids)}.mp4"
                original = _video_dir(root, "original", "youtube") / f"{ids[0]}.mp4"
                videos.append(Video(path, split, True, method, ids, original))
    return videos


def dfd_videos(root: Path) -> list[Video]:
    """All DFD videos found on disk. Test only: never train or tune on these."""
    videos = []
    for kind, name, method in (
        ("original", "actors", "real"),
        ("manipulated", "DeepFakeDetection", "DeepFakeDetection"),
    ):
        for path in sorted(_video_dir(root, kind, name).glob("*.mp4")):
            actors = tuple(path.stem.split("__")[0].split("_"))
            videos.append(Video(path, "test", method != "real", method, actors))
    return videos
