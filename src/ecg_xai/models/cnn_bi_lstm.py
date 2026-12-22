import torch
import torch.nn as nn

class CNNBiLSTM(nn.Module):
    def __init__(self, in_channels: int = 12, dropout: float = 0.2) -> None:
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.Conv1d(in_channels=in_channels, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(num_features=64),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Dropout(p=dropout)
        )

        self.conv2 = nn.Sequential(
            nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(num_features=128),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Dropout(p=dropout)
        )

        self.conv3 = nn.Sequential(
            nn.Conv1d(in_channels=128, out_channels=256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(num_features=256),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Dropout(p=dropout)
        )

        self.bilstm = nn.LSTM(input_size=256, hidden_size=128, num_layers=1, batch_first=True,
                              bidirectional=True)

        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features=256, out_features=1),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)

        x = x.transpose(1, 2)
        lstm_out, _ = self.bilstm(x)
        lstm_step = lstm_out[:, -1, :]

        output = self.head(lstm_step)
        return output