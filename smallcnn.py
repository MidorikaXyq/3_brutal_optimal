from typing import List

import torch
import torch.nn as nn


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, s: int = 1, p: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class SmallCNN(nn.Module):
    """
    3-layer CNN with configurable widths, default: [64, 64, 128]
      stem:  conv-bn-relu (3 -> c1)
      layer2: conv-bn-relu (c1 -> c2) + maxpool
      layer3: conv-bn-relu (c2 -> c3) + maxpool
      head: GAP + Linear(c3 -> num_classes)

    Note: It's intentionally simple for brute-force optimality experiments.
    """
    def __init__(self, widths: List[int], num_classes: int = 10):
        super().__init__()
        assert len(widths) == 3, f"Expected 3 widths, got {widths}"
        c1, c2, c3 = widths

        self.widths = [int(c1), int(c2), int(c3)]

        self.layer1 = ConvBNReLU(3, c1, 3, 1, 1)
        self.layer2 = nn.Sequential(
            ConvBNReLU(c1, c2, 3, 1, 1),
            nn.MaxPool2d(2),  # 32->16
        )
        self.layer3 = nn.Sequential(
            ConvBNReLU(c2, c3, 3, 1, 1),
            nn.MaxPool2d(2),  # 16->8
        )

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(1),
            nn.Linear(c3, num_classes),
        )

        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.head(x)
        return x
