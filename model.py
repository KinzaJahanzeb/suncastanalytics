import torch
from torch import nn

class SolarMLP(nn.Module):
    """[batch, 15] -> [batch, units] (repeated per layer) -> [batch, 1] in W/m2."""
    def __init__(self, mean, std, layers=2, units=64, dropout=0.1):
        super().__init__()
        # scaling statistics travel inside the saved model
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        blocks, size = [], len(mean)
        for _ in range(layers):
            blocks += [nn.Linear(size, units), nn.ReLU(), nn.Dropout(dropout)]
            size = units
        blocks.append(nn.Linear(size, 1))
        self.net = nn.Sequential(*blocks)

    def forward(self, x):
        return self.net((x - self.mean) / self.std) * 1000
