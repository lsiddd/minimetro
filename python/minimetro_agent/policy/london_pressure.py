"""A spatial Transformer with a learned forecast of each station's public pressure."""

import torch
from torch import nn

from .london_attention import LondonAttention


class LondonPressureAttention(LondonAttention):
    def __init__(self, width=64, heads=4, depth=2, legality=False):
        super().__init__(width, heads, depth, legality)
        self.config["forecast"] = True
        self.pressure_head = nn.Sequential(
            nn.Linear(width, width // 2), nn.GELU(), nn.Linear(width // 2, 1)
        )
        self.pressure_gate = nn.Parameter(torch.zeros(width))

    def _apply_pressure(self, z, raw):
        pressure = self.pressure_head(z).squeeze(-1)
        z = z + self.pressure_gate.tanh() * pressure.sigmoid()[:, :, None] * raw[:, :, 1:2]
        return z, pressure

    def transfer_spatial_weights(self, state):
        missing, extra = self.load_state_dict(state, strict=False)
        if extra or not missing or any(not key.startswith("pressure_") for key in missing):
            raise ValueError("incomplete parent or unexpected forecast weights")
