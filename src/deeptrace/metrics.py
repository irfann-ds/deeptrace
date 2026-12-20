"""How well scores separate fake from real. Higher scores mean "more fake"."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import numpy as np


def auc(scores: Sequence[float], fake: Sequence[bool]) -> float:
    """Chance that a random fake scores higher than a random real (0.5 = guessing, 1 = perfect)."""
    scores, fake = np.asarray(scores, float), np.asarray(fake, bool)
    real_scores = np.sort(scores[~fake])
    if not len(real_scores) or not fake.any():
        raise ValueError("Need both real and fake examples")
    below = np.searchsorted(real_scores, scores[fake], side="left")
    up_to = np.searchsorted(real_scores, scores[fake], side="right")
    return float((below + up_to).mean() / 2 / len(real_scores))  # ties count half


def tpr_at_fpr(scores: Sequence[float], fake: Sequence[bool], max_fpr: float = 0.01) -> float:
    """Share of fakes caught when at most `max_fpr` of the reals are wrongly flagged."""
    scores, fake = np.asarray(scores, float), np.asarray(fake, bool)
    real_scores = np.sort(scores[~fake])[::-1]
    if not len(real_scores) or not fake.any():
        raise ValueError("Need both real and fake examples")
    allowed = int(max_fpr * len(real_scores))  # how many reals may be flagged
    return float((scores[fake] > real_scores[allowed]).mean())


def video_scores(
    scores: Sequence[float], videos: Sequence[str], frames: Sequence[str]
) -> dict[str, float]:
    """One score per video: the most fake-looking face in each frame, averaged over frames."""
    per_frame: dict[str, dict[str, float]] = defaultdict(dict)
    for score, video, frame in zip(scores, videos, frames, strict=True):
        per_frame[video][frame] = max(score, per_frame[video].get(frame, -np.inf))
    return {video: float(np.mean(list(by.values()))) for video, by in per_frame.items()}
