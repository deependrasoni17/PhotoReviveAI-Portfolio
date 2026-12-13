import torch
import torch.nn as nn
import torch.nn.functional as F


class SRCNN(nn.Module):

    def __init__(self, scale=4):

        super().__init__()

        self.scale = scale

        self.network = nn.Sequential(

            # Patch extraction
            nn.Conv2d(
                3, 64,
                kernel_size=9,
                padding=4
            ),

            nn.ReLU(inplace=True),

            # Nonlinear feature mapping
            nn.Conv2d(
                64, 32,
                kernel_size=1
            ),

            nn.ReLU(inplace=True),

            # Reconstruction
            nn.Conv2d(
                32, 3,
                kernel_size=5,
                padding=2
            )
        )

        # Start from bicubic interpolation
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, x):

        if x.ndim != 4 or x.shape[1] != 3:

            raise ValueError(
                "Expected shape (B, 3, H, W)"
            )

        # Upsample low-resolution image
        bicubic = F.interpolate(
            x,
            scale_factor=self.scale,
            mode="bicubic",
            align_corners=False
        ).clamp(0, 1)

        # Learn missing details
        residual = self.network(bicubic)

        # Global residual connection
        restored = bicubic + residual

        return restored
