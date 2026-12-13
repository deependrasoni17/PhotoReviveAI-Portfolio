import torch
import torch.nn as nn
import torch.nn.functional as F


# Double convolution block
class DoubleConv(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(inplace=True)
        )

    def forward(self, x):

        return self.block(x)


# Decoder block with skip connection
class UpBlock(nn.Module):

    def __init__(
        self,
        in_channels,
        skip_channels,
        out_channels
    ):

        super().__init__()

        self.conv = DoubleConv(
            in_channels + skip_channels,
            out_channels
        )

    def forward(self, x, skip):

        # Upsample to encoder feature dimensions
        x = F.interpolate(
            x,
            size=skip.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        # Channel-wise concatenation
        x = torch.cat(
            [x, skip],
            dim=1
        )

        return self.conv(x)


# Complete colorization U-Net
class ColorizationUNet(nn.Module):

    def __init__(self):

        super().__init__()

        # Encoder
        self.encoder1 = DoubleConv(1, 32)

        self.encoder2 = DoubleConv(32, 64)

        self.encoder3 = DoubleConv(64, 128)

        # Downsampling
        self.pool = nn.MaxPool2d(
            kernel_size=2,
            stride=2
        )

        # Bottleneck
        self.bottleneck = DoubleConv(128, 256)

        # Decoder
        self.decoder3 = UpBlock(
            256, 128, 128
        )

        self.decoder2 = UpBlock(
            128, 64, 64
        )

        self.decoder1 = UpBlock(
            64, 32, 32
        )

        # Predict normalized LAB ab channels
        self.output = nn.Sequential(

            nn.Conv2d(
                32,
                2,
                kernel_size=1
            ),

            nn.Tanh()
        )

    def forward(self, x):

        if x.ndim != 4 or x.shape[1] != 1:

            raise ValueError(
                "Expected input shape (B, 1, H, W)"
            )

        if min(x.shape[-2:]) < 8:

            raise ValueError(
                "Image dimensions must be at least 8"
            )

        # Encoder
        e1 = self.encoder1(x)

        e2 = self.encoder2(
            self.pool(e1)
        )

        e3 = self.encoder3(
            self.pool(e2)
        )

        # Bottleneck
        b = self.bottleneck(
            self.pool(e3)
        )

        # Decoder with skip connections
        d3 = self.decoder3(b, e3)

        d2 = self.decoder2(d3, e2)

        d1 = self.decoder1(d2, e1)

        # Final prediction
        return self.output(d1)