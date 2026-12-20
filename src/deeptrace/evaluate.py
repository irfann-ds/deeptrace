"""Test a trained detector on FaceForensics++ and on datasets it has never seen.

uv run python -m deeptrace.evaluate data/runs/ffpp/best.pt data/crops data/wilddeepfake_test

All results are per video. Next to the model it writes results.json, and
scores.json with the score of every video.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from deeptrace.dataset import EvalCrops, list_crops, wilddeepfake_crops
from deeptrace.model import Detector, best_device
from deeptrace.train import score_images, score_videos, video_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Test a trained deepfake detector")
    parser.add_argument("model", type=Path, help="best.pt of a training run")
    parser.add_argument("crops", type=Path, help="Folder with the FF++ and DFD crops")
    parser.add_argument("wilddeepfake", type=Path, help="Folder with the unpacked test images")
    args = parser.parse_args()

    device = best_device()
    model = Detector(pretrained=False).to(device)
    model.load_state_dict(torch.load(args.model, map_location=device)["model"])
    sets = {
        "FaceForensics++ test": (args.crops, list_crops(args.crops, "ffpp", "test")),
        "DFD (unseen)": (args.crops, list_crops(args.crops, "dfd", "test")),
        "WildDeepfake (unseen)": (args.wilddeepfake, wilddeepfake_crops(args.wilddeepfake)),
    }
    results, scores = {}, {}
    for name, (root, crops) in sets.items():
        image_scores = score_images(model, EvalCrops(root, crops), device)
        results[name] = video_results(image_scores, crops)
        scores[name] = score_videos(image_scores, crops)
        print(name, json.dumps(results[name], indent=2), flush=True)
    (args.model.parent / "results.json").write_text(json.dumps(results, indent=2))
    (args.model.parent / "scores.json").write_text(json.dumps(scores))


if __name__ == "__main__":
    main()
