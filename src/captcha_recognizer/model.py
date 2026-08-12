"""Compact multi-head convolutional network."""

import torch
from torch import nn

from .config import MAX_LEN, NUM_CLASSES


class CaptchaCNN(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES, num_chars: int = MAX_LEN):
        super().__init__()
        self.layer1 = self._block(3, 16)
        self.layer2 = self._block(16, 32)
        self.layer3 = self._block(32, 64)
        self.layer4 = self._block(64, 128)
        self.fc = nn.Sequential(
            nn.Linear(128 * 2 * 8, 128), nn.ReLU(), nn.Dropout(0.3)
        )
        self.heads = nn.ModuleList(
            nn.Linear(128, num_classes) for _ in range(num_chars)
        )

    @staticmethod
    def _block(in_channels: int, out_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.layer1(inputs)
        features = self.layer2(features)
        features = self.layer3(features)
        features = self.layer4(features)
        features = self.fc(features.reshape(features.size(0), -1))
        return torch.stack([head(features) for head in self.heads], dim=1)

