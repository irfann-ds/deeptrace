"""The baseline detector: a small image network that answers "how fake does this look?"."""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0


class Detector(nn.Module):
    """EfficientNet-B0 with one output. Above 0 means fake, below 0 means real.

    Takes RGB images (N, 3, 224, 224) between 0 and 1.
    """

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        # Starting from a network that knows everyday photos learns much faster.
        self.net = efficientnet_b0(
            weights=EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        )
        self.net.classifier[1] = nn.Linear(self.net.classifier[1].in_features, 1)
        # The colour scaling the starting network was trained with.
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.net((images - self.mean) / self.std)[:, 0]


def best_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"
