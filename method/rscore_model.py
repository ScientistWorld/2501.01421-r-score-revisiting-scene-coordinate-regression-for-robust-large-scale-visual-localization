from __future__ import annotations

import math

import torch
from torch import nn


class RScoreMLP(nn.Module):
    """Coarse/refinement scene-coordinate regressor used by the reproduction."""

    def __init__(self, local_dim: int, global_dim: int, width: int = 192):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(local_dim + global_dim, width),
            nn.ReLU(inplace=True),
            nn.Linear(width, width),
            nn.ReLU(inplace=True),
            nn.Linear(width, width),
            nn.ReLU(inplace=True),
        )
        self.coarse = nn.Linear(width, 3)
        self.refine = nn.Sequential(
            nn.Linear(width + 3 * 16, width),
            nn.ReLU(inplace=True),
            nn.Linear(width, width // 2),
            nn.ReLU(inplace=True),
            nn.Linear(width // 2, 3),
        )

    @staticmethod
    def position_encoding(y: torch.Tensor) -> torch.Tensor:
        periods = torch.tensor([0.5, 1.0, 2.0, 8.0, 32.0, 128.0, 512.0, 2048.0], device=y.device, dtype=y.dtype)
        angles = 2 * math.pi * y[..., None] / periods
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1).flatten(start_dim=-2)

    def forward(self, local: torch.Tensor, global_code: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(torch.cat([local, global_code], dim=-1))
        y0 = self.coarse(h)
        y = y0 + self.refine(torch.cat([h, self.position_encoding(y0)], dim=-1))
        return y0, y
