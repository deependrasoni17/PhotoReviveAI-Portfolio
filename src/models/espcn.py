import torch
import torch.nn as nn
import torch.nn.functional as F


class ESPCN(nn.Module):

    def __init__(self, scale=4):

        super().__init__()

        self.scale = scale

        self.network = nn.Sequential(

            nn.Conv2d(3, 64, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                32,
                3 * scale**2,
                kernel_size=3,
                padding=1
            )
        )

        self.shuffle = nn.PixelShuffle(scale)

        # Initialize from bicubic baseline
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, x):

        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError("Expected shape (B, 3, H, W)")

        features = self.network(x)

        residual = self.shuffle(features)

        bicubic = F.interpolate(
            x,
            scale_factor=self.scale,
            mode="bicubic",
            align_corners=False
        ).clamp(0, 1)

        return bicubic + residual
