import torch
import torch.nn as nn


class ResidualBlock(nn.Module):

    def __init__(self, channels, dilation=1):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=dilation,
                dilation=dilation
            ),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=dilation,
                dilation=dilation
            )
        )

    def forward(self, x):

        return x + self.block(x)


class DeblurringResCNN(nn.Module):

    def __init__(self, features=32):

        super().__init__()

        self.input_layer = nn.Sequential(

            nn.Conv2d(
                3, features,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(inplace=True)
        )

        dilation_rates = [1, 2, 3, 1, 2, 3]

        self.residual_blocks = nn.Sequential(

            *[
                ResidualBlock(
                    features,
                    dilation=d
                )
                for d in dilation_rates
            ]
        )

        self.output_layer = nn.Conv2d(
            features, 3,
            kernel_size=3,
            padding=1
        )

    def predict_correction(self, x):

        if x.ndim != 4 or x.shape[1] != 3:

            raise ValueError(
                "Expected shape (B, 3, H, W)"
            )

        features = self.input_layer(x)

        features = self.residual_blocks(features)

        correction = self.output_layer(features)

        return correction

    def forward(self, x):

        return x + self.predict_correction(x)
