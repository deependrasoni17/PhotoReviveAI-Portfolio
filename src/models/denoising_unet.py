import torch
import torch.nn as nn

from src.models.colorization_unet import DoubleConv, UpBlock


class DenoisingUNet(nn.Module):

    def __init__(self):

        super().__init__()

        # Encoder
        self.enc1 = DoubleConv(3, 32)
        self.enc2 = DoubleConv(32, 64)
        self.enc3 = DoubleConv(64, 128)

        self.pool = nn.MaxPool2d(2)

        # Bottleneck
        self.bottleneck = DoubleConv(128, 256)

        # Decoder with skip connections
        self.up1 = UpBlock(256, 128, 128)
        self.up2 = UpBlock(128, 64, 64)
        self.up3 = UpBlock(64, 32, 32)

        # Predict noise residual
        self.output = nn.Conv2d(
            32, 3, kernel_size=1
        )

    def predict_noise(self, x):

        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(
                "Expected shape (B, 3, H, W)"
            )

        if min(x.shape[-2:]) < 8:
            raise ValueError("Image is too small.")

        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))

        # Bottleneck
        b = self.bottleneck(self.pool(e3))

        # Decoder
        d1 = self.up1(b, e3)
        d2 = self.up2(d1, e2)
        d3 = self.up3(d2, e1)

        return self.output(d3)

    def forward(self, x):

        noise = self.predict_noise(x)

        return x - noise
