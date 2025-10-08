
from __future__ import annotations
import torch
import torch.nn as nn


class CNN_LSTM(nn.Module):
    def __init__(self, n_classes: int, hidden: int = 128, num_layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d((2, 2)),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d((2, 2)),
        )
        self.lstm = nn.LSTM(32, hidden, num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.cnn(x)           # B,32,F',T'
        z = z.mean(dim=2)         # avg pool sobre frecuencia → B,32,T'
        z = z.transpose(1, 2)     # B,T',32
        out, _ = self.lstm(z)
        out = out[:, -1]
        return self.fc(out)
