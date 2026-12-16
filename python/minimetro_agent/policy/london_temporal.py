"""Public order memory queried by the spatial Transformer at every decision."""

import numpy as np
import torch
from torch import nn

from .london_attention import LondonAttention


class LondonTemporalAttention(LondonAttention):
    def __init__(self, width=64, heads=4, depth=2, legality=False):
        super().__init__(width, heads, depth, legality)
        self.config["temporal"] = True
        d = width
        self.order_input = nn.Linear(12, d)
        self.order_operand = nn.ModuleList(nn.Linear(d, d, bias=False) for _ in range(4))
        self.order_norm = nn.LayerNorm(d)
        self.order_attention = nn.MultiheadAttention(d, heads, batch_first=True, dropout=0.0)
        self.order_gate = nn.Parameter(torch.zeros(d))

    def transfer_spatial_weights(self, state):
        missing, extra = self.load_state_dict(state, strict=False)
        if extra or not missing or any(not k.startswith("order_") for k in missing):
            raise ValueError("incomplete spatial policy or unexpected history weights")

    def encode(self, fs):
        z, raw = super().encode(fs)
        B = len(fs)
        K = 1 + max(len(f.orders) for f in fs)
        indices = np.zeros((B, K, 4), np.int64)
        present = np.zeros((B, K, 4), bool)
        data = np.zeros((B, K, 12), np.float32)
        pad = np.ones((B, K), bool)
        pad[:, 0] = False
        # The null entry is visible in empty histories. IDs are only used as
        # pointers to current public objects and never as numerical features.
        for i, f in enumerate(fs):
            stations = {s["id"]: 1 + k for k, s in enumerate(f.public["stations"])}
            trains = {t["id"]: 1 + f.ns + f.nl + k for k, t in enumerate(f.public["trains"])}
            for j, (tick, role, ok, line, a, b, train, stops) in enumerate(f.orders, 1):
                age = max(0, f.public["tick"] - tick)
                data[i, j, role] = 1.0
                data[i, j, 7:] = [
                    ok,
                    min(1.0, age / 180.0),
                    min(1.0, age / 900.0),
                    stops / 12.0,
                    1 / (1 + age / 100.0),
                ]
                ids = [
                    stations.get(a),
                    stations.get(b),
                    1 + f.ns + line if line is not None and 0 <= line < f.nl else None,
                    trains.get(train),
                ]
                for k, slot in enumerate(ids):
                    if slot is not None:
                        indices[i, j, k] = slot
                        present[i, j, k] = True
                pad[i, j] = False
        ix = torch.from_numpy(indices)
        has = torch.from_numpy(present)
        order = self.order_input(torch.from_numpy(data))
        rows = torch.arange(B)
        for k, p in enumerate(self.order_operand):
            order = order + p(z[rows[:, None], ix[:, :, k]]) * has[:, :, k, None]
        order = self.order_norm(order)
        addition = self.order_attention(
            z, order, order, key_padding_mask=torch.from_numpy(pad), need_weights=False
        )[0]
        return z + self.order_gate.tanh() * addition, raw
