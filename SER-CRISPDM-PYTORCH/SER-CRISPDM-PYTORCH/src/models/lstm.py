
from __future__ import annotations
import torch
import torch.nn as nn


class LSTM(nn.Module):
    def __init__(self, n_feats: int, n_classes: int, hidden: int = 128, num_layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.lstm = nn.LSTM(n_feats, hidden, num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.squeeze(1).transpose(1, 2)
        out, _ = self.lstm(x)
        out = out[:, -1]
        return self.fc(out)
