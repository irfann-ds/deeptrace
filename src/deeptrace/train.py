"""Train the baseline detector.

uv run python -m deeptrace.train data/crops data/runs/ffpp --fakes ffpp

Writes to the run folder:
- log.jsonl: one line per epoch (one pass over the training data)
- best.pt: the model with the highest validation AUC
- last.pt: everything needed to continue. Running the same command again continues.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from deeptrace.dataset import FAKE_KINDS, Crop, EvalCrops, TrainPairs, collate_pairs, list_crops
from deeptrace.metrics import auc, tpr_at_fpr, video_scores
from deeptrace.model import Detector, best_device


def score_images(model: nn.Module, data: Dataset, device: str) -> list[float]:
    """The model's fake probability for every image, in order."""
    model.eval()
    scores = []
    with torch.inference_mode():
        # No helper processes: on a Mac, starting them takes longer than they save here.
        for images, *_ in DataLoader(data, batch_size=64):
            scores += torch.sigmoid(model(images.to(device))).tolist()
    return scores


def score_videos(scores: list[float], crops: list[Crop]) -> dict[str, float]:
    frames = [c.name.rsplit("_face", 1)[0] for c in crops]
    return video_scores(scores, [c.video for c in crops], frames)


def video_results(scores: list[float], crops: list[Crop]) -> dict[str, dict[str, float]]:
    """Results per video for all fakes together ("all") and for each method against the reals."""
    by_video = score_videos(scores, crops)
    method = {c.video: c.method for c in crops}
    results = {}
    for name in ["all", *sorted(set(method.values()) - {"real"})]:
        used = [v for v in by_video if name == "all" or method[v] in ("real", name)]
        values, fake = [by_video[v] for v in used], [method[v] != "real" for v in used]
        results[name] = {
            "auc": round(auc(values, fake), 4),
            "caught_at_1pct_false_alarms": round(tpr_at_fpr(values, fake, 0.01), 4),
            "real_videos": fake.count(False),
            "fake_videos": fake.count(True),
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the baseline deepfake detector")
    parser.add_argument("crops", type=Path, help="Folder with crops and landmarks")
    parser.add_argument("out", type=Path, help="Run folder")
    parser.add_argument("--fakes", choices=FAKE_KINDS, required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--pairs", type=int, default=16, help="Real/fake pairs per step")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-steps", type=int, help="Stop each epoch early, for a quick check")
    args = parser.parse_args()

    device = best_device()
    torch.manual_seed(0)
    train = DataLoader(
        TrainPairs(args.crops, args.fakes),
        batch_size=args.pairs,
        shuffle=True,
        drop_last=True,
        collate_fn=collate_pairs,
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
    )
    val = EvalCrops(args.crops, list_crops(args.crops, "ffpp", "val"))
    steps = min(len(train), args.max_steps or len(train))

    model = Detector().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    # Learning rate: a short warm-up, then slowly down to zero.
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, args.lr, total_steps=steps * args.epochs, pct_start=0.1
    )
    loss_of = nn.BCEWithLogitsLoss()

    args.out.mkdir(parents=True, exist_ok=True)
    last, best_auc, first_epoch = args.out / "last.pt", 0.0, 1
    settings = {k: str(v) for k, v in vars(args).items() if k != "workers"}
    if last.exists():
        state = torch.load(last, map_location=device)
        if state["settings"] != settings:
            raise ValueError(f"{args.out} holds a run with other settings: {state['settings']}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        best_auc, first_epoch = state["best_auc"], state["epoch"] + 1
        torch.manual_seed(first_epoch)
        print(f"Continuing at epoch {first_epoch}", flush=True)

    for epoch in range(first_epoch, args.epochs + 1):
        start = time.time()
        model.train()
        losses, correct = [], []
        for step, (images, labels) in enumerate(train, 1):
            labels = labels.to(device)
            outputs = model(images.to(device))
            loss = loss_of(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            losses.append(loss.detach())
            correct.append(((outputs.detach() > 0) == (labels > 0)).float().mean())
            if step % 200 == 0:
                recent = torch.stack(losses[-200:]).mean().item()
                print(f"epoch {epoch} step {step}/{steps} loss {recent:.4f}", flush=True)
            if step == steps:
                break

        results = video_results(score_images(model, val, device), val.crops)
        aucs = {name: r["auc"] for name, r in results.items()}
        row = {
            "epoch": epoch,
            "train_loss": round(torch.stack(losses).mean().item(), 4),
            "train_accuracy": round(torch.stack(correct).mean().item(), 4),
            "val_auc": aucs,
            "minutes": round((time.time() - start) / 60, 1),
        }
        print(json.dumps(row), flush=True)
        with (args.out / "log.jsonl").open("a") as log:
            log.write(json.dumps(row) + "\n")
        if aucs["all"] > best_auc:
            best_auc = aucs["all"]
            torch.save(
                {"model": model.state_dict(), "fakes": args.fakes, **row}, args.out / "best.pt"
            )
        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "schedule": schedule.state_dict(),
            "best_auc": best_auc,
            "epoch": epoch,
            "settings": settings,
        }
        torch.save(state, last.with_suffix(".tmp"))  # a crash here can't ruin last.pt
        last.with_suffix(".tmp").replace(last)


if __name__ == "__main__":
    main()
