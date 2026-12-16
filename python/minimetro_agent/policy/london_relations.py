"""Relation-aware attention using rail topology and the visible passenger destinations."""

import numpy as np
import torch
from torch import nn

from .london_attention import LondonAttention


def public_relations(frames, raw):
    """One directed feature vector for every query-key pair of public entities."""
    batch, count = raw.shape[:2]
    # The caller may reorder station tokens. Resolve rails through the frame's
    # public station indices; neither station IDs nor seed numbers are features.
    rails = np.zeros((batch, count, count, 2), np.float32)
    for i, f in enumerate(frames):
        for j, route in enumerate(f.routes):
            if len(route.positions) < 2:
                continue
            closed = f.public["lines"][j]["closed"]
            for _, a, b in route.segments(closed):
                rails[i, a + 1, b + 1, 0] = rails[i, b + 1, a + 1, 0] = 1
            if not closed and route.ends:
                line = 1 + f.ns + j
                ends = 1 + np.asarray(route.ends)
                rails[i, line, ends, 1] = rails[i, ends, line, 1] = 1
    travelers = raw[:, :, 1] + raw[:, :, 3]
    physical = travelers[:, :, None] * travelers[:, None, :]
    coordinates = raw[:, :, 24:26]
    delta = (coordinates[:, None, :, :] - coordinates[:, :, None, :]) * physical[..., None]
    demand = (raw[:, :, 14:24] * travelers[..., None]) @ (
        raw[:, :, 4:14] * raw[:, :, 1:2]
    ).transpose(1, 2)
    membership = raw[:, :, 34:41]
    common_line = (membership @ membership.transpose(1, 2)).clamp_max(1)
    return torch.cat(
        (
            delta,
            delta.norm(dim=-1, keepdim=True),
            demand[..., None],
            demand.transpose(1, 2)[..., None],
            common_line[..., None],
            torch.from_numpy(rails).to(raw.device),
        ),
        dim=-1,
    )


class LondonRelationAttention(LondonAttention):
    def __init__(self, width=64, heads=4, depth=2, legality=False):
        super().__init__(width, heads, depth, legality)
        self.config["relations"] = True
        self.relation_bias = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, heads))
        self.relation_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.relation_readout = nn.Linear(width, 1, bias=False)
        self.relation_summary = nn.Linear(width, width, bias=False)
        self.relation_gate = nn.Parameter(torch.zeros(width))

    def transfer_spatial_weights(self, weights):
        missing, extra = self.load_state_dict(weights, strict=False)
        if extra or not missing or any(not k.startswith("relation_") for k in missing):
            raise ValueError("incomplete spatial parent or unexpected relation weights")

    def encode(self, frames):
        z, raw = super().encode(frames)
        bias = self.relation_bias(public_relations(frames, raw)).permute(0, 3, 1, 2)
        padding = raw[:, :, :4].sum(-1) == 0
        bias = bias.masked_fill(padding[:, None, None, :], float("-inf"))
        extra = self.relation_attention(z, z, z, attn_mask=bias.flatten(0, 1), need_weights=False)[
            0
        ]
        weights = self.relation_readout(z + extra).squeeze(-1)
        stations = raw[:, :, 1].bool()
        weights = weights.masked_fill(~stations, float("-inf"))
        weights = weights.masked_fill(~stations.any(dim=1, keepdim=True), 0.0)
        weights = weights.softmax(dim=1) * stations
        summary = self.relation_summary((weights[..., None] * extra).sum(1))
        extra = extra + raw[:, :, :1] * summary[:, None, :]
        return z + self.relation_gate.tanh() * extra, raw
