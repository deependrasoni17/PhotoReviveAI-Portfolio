import torch
import torch.nn as nn


class PatchDiscriminator(nn.Module):

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(

            # Block 1: 256 -> 128
            nn.Conv2d(3, 64, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),

            # Block 2: 128 -> 64
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.InstanceNorm2d(128, affine=True),
            nn.LeakyReLU(0.2, inplace=True),

            # Block 3: 64 -> 32
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.InstanceNorm2d(256, affine=True),
            nn.LeakyReLU(0.2, inplace=True),

            # Block 4: 32 -> 31
            nn.Conv2d(256, 512, 4, 1, 1),
            nn.InstanceNorm2d(512, affine=True),
            nn.LeakyReLU(0.2, inplace=True),

            # Output: 31 -> 30
            nn.Conv2d(512, 1, 4, 1, 1)
        )

    def forward(self, L, ab):

        if L.ndim != 4 or L.shape[1] != 1:
            raise ValueError(
                "Expected L shape (B, 1, H, W)"
            )

        if ab.ndim != 4 or ab.shape[1] != 2:
            raise ValueError(
                "Expected ab shape (B, 2, H, W)"
            )

        if L.shape[0] != ab.shape[0]:
            raise ValueError("Batch size mismatch")

        if L.shape[-2:] != ab.shape[-2:]:
            raise ValueError("Spatial shape mismatch")

        # Concatenate grayscale and colour information
        x = torch.cat([L, ab], dim=1)

        return self.network(x)
