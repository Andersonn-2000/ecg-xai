from typing import Sequence

import torch
import torch.nn as nn


class InceptionModule(nn.Module):
    def __init__(
        self,
        in_channels: int,
        branch_channels: int = 32,
        bottleneck_channels: int = 32,
        kernels_size: Sequence[int] = (10, 20, 40),
    ) -> None:
        super().__init__()

        use_bottleneck = in_channels > 1
        self.bottleneck = (
            nn.Conv1d(in_channels=in_channels,
                out_channels=bottleneck_channels,
                kernel_size=1,
                bias=False,
            )
            if use_bottleneck
            else nn.Identity()
        )

        conv_in_channels = bottleneck_channels if use_bottleneck else in_channels
        self.conv_branches = nn.ModuleList(
            [
                nn.Conv1d(
                    in_channels=conv_in_channels,
                    out_channels=branch_channels,
                    kernel_size=k,
                    padding="same",
                    bias=False,
                )
                for k in kernels_size
            ]
        )

        self.pool_branch = nn.Sequential(
            nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
            nn.Conv1d(
                in_channels=in_channels,
                out_channels=branch_channels,
                kernel_size=1,
                bias=False,
            ),
        )

        total_channels = branch_channels * (len(kernels_size) + 1)
        self.bn = nn.BatchNorm1d(num_features=total_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_bn = self.bottleneck(x)
        outputs = [conv(x_bn) for conv in self.conv_branches]
        outputs.append(self.pool_branch(x))

        result = torch.cat(outputs, dim=1)
        return self.relu(self.bn(result))


class InceptionResidualBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 128,
        branch_channels: int = 32,
        bottleneck_channels: int = 32,
        kernels_size: Sequence[int] = (10, 20, 40),
    ) -> None:
        super().__init__()

        self.inc1 = InceptionModule(
            in_channels=in_channels,
            branch_channels=branch_channels,
            bottleneck_channels=bottleneck_channels,
            kernels_size=kernels_size,
        )
        self.inc2 = InceptionModule(
            in_channels=hidden_channels,
            branch_channels=branch_channels,
            bottleneck_channels=bottleneck_channels,
            kernels_size=kernels_size,
        )
        self.inc3 = InceptionModule(
            in_channels=hidden_channels,
            branch_channels=branch_channels,
            bottleneck_channels=bottleneck_channels,
            kernels_size=kernels_size,
        )

        self.shortcut = nn.Sequential(
            nn.Conv1d(
                in_channels=in_channels,
                out_channels=hidden_channels,
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm1d(num_features=hidden_channels),
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.inc1(x)
        out = self.inc2(out)
        out = self.inc3(out)

        return self.relu(out + residual)


class InceptionTime(nn.Module):
    def __init__(
        self,
        in_channels: int = 12,
        dropout: float = 0.2,
        branch_channels: int = 32,
        bottleneck_channels: int = 32,
        kernels_size: Sequence[int] = (10, 20, 40),
    ) -> None:
        super().__init__()

        hidden_channels = branch_channels * (len(kernels_size) + 1)

        self.res_block_1 = InceptionResidualBlock(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            branch_channels=branch_channels,
            bottleneck_channels=bottleneck_channels,
            kernels_size=kernels_size,
        )
        self.res_block_2 = InceptionResidualBlock(
            in_channels=hidden_channels,
            hidden_channels=hidden_channels,
            branch_channels=branch_channels,
            bottleneck_channels=bottleneck_channels,
            kernels_size=kernels_size,
        )

        self.gap = nn.AdaptiveAvgPool1d(output_size=1)
        self.dropout = nn.Dropout(p=dropout)
        self.fully_connected = nn.Linear(in_features=hidden_channels, out_features=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.res_block_1(x)
        x = self.res_block_2(x)
        x = self.gap(x).flatten(start_dim=1)
        x = self.dropout(x)
        output = self.sigmoid(self.fully_connected(x))

        return output