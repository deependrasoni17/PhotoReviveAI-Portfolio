import torch
import torch.nn as nn


# ==================================================
# 1. Decoder building block
# ==================================================

class UpsampleBlock(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.block = nn.Sequential(

            nn.Upsample(
                scale_factor=2,
                mode="bilinear",
                align_corners=False
            ),

            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=1,
                padding=1
            ),

            nn.ReLU(inplace=True)
        )

    def forward(self, x):

        return self.block(x)


# ==================================================
# 2. CNN colorization autoencoder
# ==================================================

class ColorizationAutoencoder(nn.Module):

    def __init__(self):

        super().__init__()

        # Encoder
        self.encoder = nn.Sequential(

            # 1 x 256 x 256
            # -> 32 x 128 x 128
            nn.Conv2d(
                1, 32,
                kernel_size=3,
                stride=2,
                padding=1
            ),

            nn.ReLU(inplace=True),

            # 32 x 128 x 128
            # -> 64 x 64 x 64
            nn.Conv2d(
                32, 64,
                kernel_size=3,
                stride=2,
                padding=1
            ),

            nn.ReLU(inplace=True),

            # 64 x 64 x 64
            # -> 128 x 32 x 32
            nn.Conv2d(
                64, 128,
                kernel_size=3,
                stride=2,
                padding=1
            ),

            nn.ReLU(inplace=True)
        )

        # Bottleneck
        self.bottleneck = nn.Sequential(

            nn.Conv2d(
                128, 128,
                kernel_size=3,
                stride=1,
                padding=1
            ),

            nn.ReLU(inplace=True)
        )

        # Decoder
        self.decoder = nn.Sequential(

            UpsampleBlock(128, 64),

            UpsampleBlock(64, 32),

            UpsampleBlock(32, 16)
        )

        # Predict normalized a and b channels
        self.output_layer = nn.Sequential(

            nn.Conv2d(
                16, 2,
                kernel_size=3,
                stride=1,
                padding=1
            ),

            nn.Tanh()
        )

    # ==============================================
    # 3. Forward propagation
    # ==============================================

    def forward(self, x):

        if x.ndim != 4 or x.shape[1] != 1:

            raise ValueError(
                "Expected input shape (B, 1, H, W)"
            )

        if x.shape[-2] % 8 or x.shape[-1] % 8:

            raise ValueError(
                "Height and width must be divisible by 8"
            )

        encoded = self.encoder(x)

        latent = self.bottleneck(encoded)

        decoded = self.decoder(latent)

        output = self.output_layer(decoded)

        return output