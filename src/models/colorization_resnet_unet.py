import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.models import resnet18, ResNet18_Weights

from src.models.colorization_unet import DoubleConv, UpBlock


class ColorizationResNetUNet(nn.Module):

    def __init__(self, pretrained=False):

        super().__init__()

        # 1. ResNet18 encoder
        weights = (
            ResNet18_Weights.DEFAULT
            if pretrained else None
        )

        self.encoder = resnet18(weights=weights)

        # Remove classification components
        self.encoder.fc = nn.Identity()
        self.encoder.avgpool = nn.Identity()

        # 2. ImageNet normalization
        self.register_buffer(
            "mean",
            torch.tensor(
                [0.485, 0.456, 0.406]
            ).view(1, 3, 1, 1)
        )

        self.register_buffer(
            "std",
            torch.tensor(
                [0.229, 0.224, 0.225]
            ).view(1, 3, 1, 1)
        )

        # 3. Decoder with skip connections
        self.up1 = UpBlock(512, 256, 256)
        self.up2 = UpBlock(256, 128, 128)
        self.up3 = UpBlock(128, 64, 64)
        self.up4 = UpBlock(64, 64, 32)

        # 4. Final refinement
        self.refine = DoubleConv(32, 16)

        self.output = nn.Sequential(
            nn.Conv2d(16, 2, kernel_size=1),
            nn.Tanh()
        )

        self.encoder_frozen = False

    # Freeze or unfreeze pretrained encoder
    def set_encoder_trainable(self, trainable):

        self.encoder_frozen = not trainable

        for parameter in self.encoder.parameters():
            parameter.requires_grad_(trainable)

        self.encoder.train(
            self.training and trainable
        )

    # Keep frozen BatchNorm layers in evaluation mode
    def train(self, mode=True):

        super().train(mode)

        if self.encoder_frozen:
            self.encoder.eval()

        return self

    def forward(self, L):

        if L.ndim != 4 or L.shape[1] != 1:
            raise ValueError(
                "Expected input shape (B, 1, H, W)"
            )

        input_size = L.shape[-2:]

        # Replicate grayscale into three channels
        x = L.repeat(1, 3, 1, 1)

        # ImageNet normalization
        x = (x - self.mean) / self.std

        # Encoder feature maps
        e0 = self.encoder.conv1(x)
        e0 = self.encoder.bn1(e0)
        e0 = self.encoder.relu(e0)

        e1 = self.encoder.layer1(
            self.encoder.maxpool(e0)
        )

        e2 = self.encoder.layer2(e1)
        e3 = self.encoder.layer3(e2)
        e4 = self.encoder.layer4(e3)

        # Decoder
        d1 = self.up1(e4, e3)
        d2 = self.up2(d1, e2)
        d3 = self.up3(d2, e1)
        d4 = self.up4(d3, e0)

        # Restore original spatial resolution
        x = F.interpolate(
            d4,
            size=input_size,
            mode="bilinear",
            align_corners=False
        )

        x = self.refine(x)

        return self.output(x)
