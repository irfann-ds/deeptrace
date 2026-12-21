"""PyTorch datasets that read the saved face crops.

TrainPairs gives one real and one fake image of the same person in the same
video. The fake is a FaceForensics++ fake, a self-blended image, or either one
at random ("both"). All options use exactly the same real images, so the ways of
training can be compared fairly.

EvalCrops gives crops unchanged, for measuring results.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, default_collate

from deeptrace.augment import augment
from deeptrace.faces.video import sample_frame_indices
from deeptrace.self_blend import self_blend

# Nearly all FF++ crops smaller than this show a blurry background face, not the changed one.
MIN_FACE_WIDTH = 40
FAKE_KINDS = ("ffpp", "self_blend", "both")


@dataclass(frozen=True)
class Crop:
    name: str  # path inside the crops folder
    video: str
    method: str  # "real" or the name of the manipulation
    source_ids: tuple[str, ...]

    @property
    def fake(self) -> bool:
        return self.method != "real"


def list_crops(root: Path, dataset: str, split: str) -> list[Crop]:
    """The usable crops of one dataset ("ffpp" or "dfd") and split."""
    crops = []
    with (root / "videos.jsonl").open() as lines:
        for row in map(json.loads, lines):
            if (row["dataset"], row["split"]) != (dataset, split):
                continue
            for c in row["crops"]:
                # DFD is a test set, so nothing is left out there.
                if dataset == "dfd" or c["box"][2] >= MIN_FACE_WIDTH:
                    ids = tuple(row["source_ids"])
                    crops.append(Crop(c["crop"], row["video"], row["method"], ids))
    return sorted(crops, key=lambda c: c.name)


def wilddeepfake_crops(root: Path, frames: int = 32) -> list[Crop]:
    """Up to `frames` evenly spread faces from every WildDeepfake test clip.

    Expects the unpacked test archives: <archive>/<real or fake>/<clip>/<frame>.png
    """
    crops = []
    for clip in sorted(p for p in root.glob("*/*/*") if p.is_dir()):
        images = sorted(clip.glob("*.png"), key=lambda p: int(p.stem))
        method = {"real": "real", "fake": "WildDeepfake"}[clip.parent.name]
        video = str(clip.relative_to(root))
        for i in sample_frame_indices(len(images), frames):
            crops.append(Crop(str(images[i].relative_to(root)), video, method, ()))
    return crops


def _read(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise OSError(f"Could not read {path}")
    return image


def to_tensor(image: np.ndarray) -> torch.Tensor:
    """BGR uint8 image to an RGB float tensor (3, H, W) between 0 and 1."""
    rgb = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1))
    return torch.from_numpy(rgb).float() / 255


class TrainPairs(Dataset):
    """One (real, fake) pair per real training crop. Use with collate_fn=collate_pairs."""

    def __init__(self, root: str | Path, fakes: str) -> None:
        if fakes not in FAKE_KINDS:
            raise ValueError(f"fakes must be one of {FAKE_KINDS}, got {fakes!r}")
        self.root = Path(root)
        self.fakes = fakes
        crops = list_crops(self.root, "ffpp", "train")

        # video id -> method -> its fake crops
        self._fakes_of: dict[str, dict[str, list[Crop]]] = defaultdict(lambda: defaultdict(list))
        for c in crops:
            if c.fake:
                self._fakes_of[c.source_ids[0]][c.method].append(c)
        self._fakes_of = {vid: dict(methods) for vid, methods in self._fakes_of.items()}

        names = (self.root / "landmarks.txt").read_text().splitlines()
        row_of = {name: i for i, name in enumerate(names)}
        landmarks = np.load(self.root / "landmarks.npy", mmap_mode="r")
        if len(names) != len(landmarks):
            raise ValueError("landmarks.txt and landmarks.npy don't belong together")
        reals = [c for c in crops if not c.fake]
        points = np.array(landmarks[[row_of[c.name] for c in reals]])
        found = ~np.isnan(points[:, 0, 0])
        self.reals = [c for c, ok in zip(reals, found, strict=True) if ok]
        self._landmarks = points[found]

    def __len__(self) -> int:
        return len(self.reals)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        # Seeding from torch gives every worker and every epoch different random numbers.
        rng = np.random.default_rng(int(torch.randint(2**62, ()).item()))
        crop = self.reals[i]
        real = _read(self.root / crop.name)
        kind = self.fakes
        if kind == "both":
            kind = "self_blend" if rng.random() < 0.5 else "ffpp"
        if kind == "self_blend":
            fake, _ = self_blend(real, self._landmarks[i].astype(np.float32), rng)
        else:
            methods = self._fakes_of[crop.source_ids[0]]
            options = methods[str(rng.choice(sorted(methods)))]
            fake = _read(self.root / options[rng.integers(len(options))].name)
        # The same random changes for both, so only the manipulation differs.
        seed = int(rng.integers(2**62))
        return tuple(to_tensor(augment(x, np.random.default_rng(seed))) for x in (real, fake))


def collate_pairs(
    pairs: list[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Turn N pairs into a batch of 2N images and labels (0 = real, 1 = fake)."""
    real, fake = default_collate(pairs)
    labels = torch.cat([torch.zeros(len(real)), torch.ones(len(fake))])
    return torch.cat([real, fake]), labels


class EvalCrops(Dataset):
    """Unchanged crops as (image, label, index). `crops[index]` tells the video."""

    def __init__(self, root: str | Path, crops: list[Crop]) -> None:
        self.root = Path(root)
        self.crops = crops

    def __len__(self) -> int:
        return len(self.crops)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, float, int]:
        crop = self.crops[i]
        return to_tensor(_read(self.root / crop.name)), float(crop.fake), i
