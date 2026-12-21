import numpy as np
import torch
from torch import nn

from .london_attention import D

PHYSICS_WIDTH = 48


class ControlCritic(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.public = nn.Sequential(nn.Linear(D, width), nn.SiLU(), nn.RMSNorm(width))
        self.physical = nn.Sequential(
            nn.Linear(PHYSICS_WIDTH, width), nn.SiLU(), nn.Linear(width, width), nn.RMSNorm(width)
        )
        self.state = nn.Sequential(nn.Linear(4 * width, width), nn.SiLU(), nn.RMSNorm(width))

    def forward(self, raw, physics):
        entities = self.public(raw.detach())
        valid = raw[:, :, :4].sum(-1, keepdim=True)
        overview = (entities * valid).sum(1) / valid.sum(1).clamp_min(1)
        mean = peak = torch.zeros_like(overview)
        if physics is not None:
            if len(physics) != len(raw):
                raise ValueError("one critic state per active city required")
            rows = np.zeros((len(raw), max(1, max(map(len, physics))), PHYSICS_WIDTH), np.float32)
            for i, city in enumerate(physics):
                rows[i, : len(city)] = city
            packed = torch.from_numpy(rows)
            mask = packed[:, :, :2].sum(-1, keepdim=True).bool()
            physical = self.physical(packed)
            mean = (physical * mask).sum(1) / mask.sum(1).clamp_min(1)
            peak = physical.masked_fill(~mask, -torch.inf).amax(1)
            peak = torch.where(mask.any(1), peak, 0.0)
        return self.state(torch.cat((entities[:, 0], overview, mean, peak), -1))
