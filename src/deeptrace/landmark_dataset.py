"""Find the landmarks of every FaceForensics++ face crop.

uv run python -m deeptrace.landmark_dataset data/crops

Writes two files that belong together:
- landmarks.npy: one (478, 2) row of pixel positions per crop, NaN if no face was found
- landmarks.txt: the crop each row belongs to

DFD is left out: landmarks are for making training images, and DFD is test only.
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from deeptrace.faces.landmarks import NUM_LANDMARKS, LandmarkFinder

_finder: LandmarkFinder


def _init_worker() -> None:
    global _finder
    cv2.setNumThreads(1)
    _finder = LandmarkFinder()


def _find(path: Path) -> np.ndarray | None:
    crop = cv2.imread(str(path))
    if crop is None:
        raise OSError(f"Could not read {path}")
    return _finder.find(crop)


def main() -> None:
    parser = argparse.ArgumentParser(description="Find landmarks of the FF++ face crops")
    parser.add_argument("crops", type=Path, help="Folder written by deeptrace.crop_dataset")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    rows = [json.loads(line) for line in (args.crops / "videos.jsonl").read_text().splitlines()]
    names = sorted(c["crop"] for r in rows if r["dataset"] == "ffpp" for c in r["crops"])
    # Half precision is exact to about 0.1 pixel here and halves the file size.
    landmarks = np.full((len(names), NUM_LANDMARKS, 2), np.nan, np.float16)
    paths = [args.crops / name for name in names]
    with Pool(args.workers, _init_worker) as pool:
        for i, points in enumerate(pool.imap(_find, paths, chunksize=64)):
            if points is not None:
                landmarks[i] = points
            if (i + 1) % 20000 == 0:
                print(f"{i + 1}/{len(names)}", flush=True)

    np.save(args.crops / "landmarks.npy", landmarks)
    (args.crops / "landmarks.txt").write_text("\n".join(names) + "\n")
    missing = int(np.isnan(landmarks[:, 0, 0]).sum())
    print(f"{len(names)} crops, no face found in {missing}")


if __name__ == "__main__":
    main()
