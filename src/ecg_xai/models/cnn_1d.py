import torch
import torch.nn as nn


class CNN1D(nn.Module):
    def __init__(self, in_channels: int = 12, dropout: float = 0.2) -> None:
        super().__init__()

        self.block1 = nn.Sequential(
            nn.Conv1d(in_channels=in_channels, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(num_features=64),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Dropout(p=dropout),
        )

        self.block2 = nn.Sequential(
            nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(num_features=128),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Dropout(p=dropout),
        )

        self.block3 = nn.Sequential(
            nn.Conv1d(in_channels=128, out_channels=256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(num_features=256),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Dropout(p=dropout),
        )

        self.gap = nn.AdaptiveAvgPool1d(output_size=1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=256, out_features=128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(in_features=128, out_features=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: input tensor with shape (batch_size, in_channels, seq_len)
        Returns:
            tensor with shape (batch_size, 1)
        """
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.gap(x)
        output = self.classifier(x)
        return output