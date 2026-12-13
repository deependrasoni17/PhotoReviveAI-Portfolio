import torch
import torch.nn as nn


class DnCNN(nn.Module):

    def __init__(
        self,
        channels=3,
        features=48,
        depth=10
    ):

        super().__init__()

        if depth < 3:
            raise ValueError("Depth must be at least 3.")

        layers = [

            nn.Conv2d(
                channels, features,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(inplace=True)
        ]

        # Intermediate convolution blocks
        for _ in range(depth - 2):

            layers.extend([

                nn.Conv2d(
                    features, features,
                    kernel_size=3,
                    padding=1,
                    bias=False
                ),

                nn.BatchNorm2d(features),

                nn.ReLU(inplace=True)
            ])

        # Predict positive and negative noise residuals
        layers.append(

            nn.Conv2d(
                features, channels,
                kernel_size=3,
                padding=1
            )
        )

        self.network = nn.Sequential(*layers)

        self.channels = channels

    def predict_noise(self, x):

        if x.ndim != 4 or x.shape[1] != self.channels:
            raise ValueError("Invalid input shape.")

        return self.network(x)

    def forward(self, x):

        predicted_noise = self.predict_noise(x)

        restored = x - predicted_noise

        return restored
