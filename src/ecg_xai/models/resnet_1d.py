import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.Conv1d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm1d(num_features=out_channels),
            nn.ReLU(inplace=True),
        )

        self.conv2 = nn.Sequential(
            nn.Conv1d(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm1d(num_features=out_channels),
        )

        self.relu = nn.ReLU(inplace=True)
        self.shortcut = nn.Identity()

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm1d(num_features=out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        output = self.conv1(x)
        output = self.conv2(output)

        output += identity
        output = self.relu(output)

        return output


def make_residual_stage(
    in_channels: int,
    out_channels: int,
    num_blocks: int = 2,
    first_stride: int = 1,
) -> nn.Sequential:
    layers = [
        ResidualBlock(
            in_channels=in_channels,
            out_channels=out_channels,
            stride=first_stride,
        )
    ]
    for _ in range(1, num_blocks):
        layers.append(
            ResidualBlock(
                in_channels=out_channels,
                out_channels=out_channels,
                stride=1,
            )
        )

    return nn.Sequential(*layers)


class ResNet1D(nn.Module):
    def __init__(self, in_channels: int = 12, dropout: float = 0.2) -> None:
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv1d(
                in_channels=in_channels,
                out_channels=64,
                kernel_size=7,
                stride=2,
                padding=3,
                bias=False,
            ),
            nn.BatchNorm1d(num_features=64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )

        self.stage_1 = make_residual_stage(
            in_channels=64, out_channels=64, num_blocks=2, first_stride=1
        )
        self.stage_2 = make_residual_stage(
            in_channels=64, out_channels=128, num_blocks=2, first_stride=2
        )
        self.stage_3 = make_residual_stage(
            in_channels=128, out_channels=256, num_blocks=2, first_stride=2
        )
        self.stage_4 = make_residual_stage(
            in_channels=256, out_channels=512, num_blocks=2, first_stride=2
        )

        self.gap = nn.AdaptiveAvgPool1d(output_size=1)
        self.dropout = nn.Dropout(p=dropout)
        self.fully_connected = nn.Linear(in_features=512, out_features=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: input tensor (batch_size, in_channels, seq_len)
        Returns:
            a tensor with shape (batch_size, 1)
        """
        x = self.stem(x)
        x = self.stage_1(x)
        x = self.stage_2(x)
        x = self.stage_3(x)
        x = self.stage_4(x)

        x = self.gap(x).flatten(start_dim=1)
        x = self.dropout(x)
        output = self.sigmoid(self.fully_connected(x))

        return output