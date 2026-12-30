
import torch
import torch.nn as nn


class EuroSAT_CNN(nn.Module):

    def __init__(self, num_classes=10):

        super(EuroSAT_CNN, self).__init__()

        # Convolution Block 1
        self.conv1 = nn.Conv2d(
            in_channels=3,
            out_channels=32,
            kernel_size=3,
            padding=1
        )

        self.bn1 = nn.BatchNorm2d(32)


        # Convolution Block 2
        self.conv2 = nn.Conv2d(
            in_channels=32,
            out_channels=64,
            kernel_size=3,
            padding=1
        )

        self.bn2 = nn.BatchNorm2d(64)


        # Convolution Block 3
        self.conv3 = nn.Conv2d(
            in_channels=64,
            out_channels=128,
            kernel_size=3,
            padding=1
        )

        self.bn3 = nn.BatchNorm2d(128)


        # Max Pooling
        self.pool = nn.MaxPool2d(
            kernel_size=2,
            stride=2
        )


        # Adaptive Average Pooling
        self.global_pool = nn.AdaptiveAvgPool2d((4, 4))


        # Fully Connected Layers
        self.fc1 = nn.Linear(128 * 4 * 4, 256)

        self.dropout = nn.Dropout(0.4)

        self.fc2 = nn.Linear(256, num_classes)


    def forward(self, x):

        # Block 1
        x = self.conv1(x)
        x = self.bn1(x)
        x = torch.relu(x)
        x = self.pool(x)


        # Block 2
        x = self.conv2(x)
        x = self.bn2(x)
        x = torch.relu(x)
        x = self.pool(x)


        # Block 3
        x = self.conv3(x)
        x = self.bn3(x)
        x = torch.relu(x)
        x = self.pool(x)


        # Adaptive Pooling
        x = self.global_pool(x)


        # Flatten
        x = torch.flatten(x, start_dim=1)


        # Fully Connected Layer
        x = self.fc1(x)
        x = torch.relu(x)

        x = self.dropout(x)


        # Output Layer
        x = self.fc2(x)

        return x
