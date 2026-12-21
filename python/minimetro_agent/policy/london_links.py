"""Neural attention over public consecutive rail segments, in either travel direction."""

import numpy as np
import torch
from torch import nn

from .london_attention import LondonAttention


def _segments(f, ordered):
    if f.link_features is not None and f.link_features[0] == ordered:
        return f.link_features[1:]
    ids, shapes = [], []
    for j, route in enumerate(f.routes):
        closed = f.public["lines"][j]["closed"]
        count = len(route.positions) - (not closed)
        for k, a, b in route.segments(closed):
            pa, pb = f.x[1 + a, 24:26], f.x[1 + b, 24:26]
            position = k if ordered else (0 if closed else min(k, count - 1 - k))
            ids.append((1 + a, 1 + b, 1 + f.ns + j))
            shapes.append((float(np.linalg.norm(pa - pb)), closed, position / count, count / 12))
    indices = np.asarray(ids, np.int64).reshape(-1, 3)
    geometry = np.asarray(shapes, np.float32).reshape(-1, 4)
    f.link_features = ordered, indices, geometry
    return indices, geometry


class LondonLinkAttention(LondonAttention):
    def __init__(self, width=64, heads=4, depth=2, legality=False):
        super().__init__(width, heads, depth, legality)
        self.config["links"] = True
        self.edge_ends = nn.Linear(2 * width, width)
        self.edge_line = nn.Linear(width, width, bias=False)
        self.edge_shape: nn.Module = nn.Linear(4, width, bias=False)
        self.edge_norm: nn.Module = nn.LayerNorm(width)
        self.edge_attention = nn.MultiheadAttention(width, heads, dropout=0.0, batch_first=True)
        self.edge_gate = nn.Parameter(torch.zeros(width))

    def transfer_spatial_weights(self, weights):
        missing, extra = self.load_state_dict(weights, strict=False)
        if extra or not missing or any(not k.startswith("edge_") for k in missing):
            raise ValueError("incomplete spatial policy or unexpected edge weights")

    def encode(self, frames):
        z, raw = self._spatial_tokens(frames)
        z = z.cpu()
        # The residual starts disabled. Its first gradient still needs the full branch.
        if (
            torch.is_inference_mode_enabled()
            and not self.edge_gate.count_nonzero()
            and not self.edge_attention._forward_hooks
            and not self.edge_attention._forward_pre_hooks
        ):
            return z, raw
        ordered = self.config.get("controls", False)
        segments = [_segments(f, ordered) for f in frames]
        B, E = len(frames), 1 + max(len(ids) for ids, _ in segments)
        ids = np.zeros((B, E, 3), np.int64)
        geometry = np.zeros((B, E, 4), np.float32)
        pad = np.ones((B, E), bool)
        for i, (indices, shapes) in enumerate(segments):
            end = 1 + len(indices)
            ids[i, 1:end] = indices
            geometry[i, 1:end] = shapes
            pad[i, :end] = False
        ix = torch.from_numpy(ids)
        rows = torch.arange(B)[:, None]
        a, b, ln = (z[rows, ix[:, :, k]] for k in range(3))
        pair = torch.cat(((a + b) / 2, a - b if ordered else (a - b).abs()), dim=-1)
        links = self.edge_norm(
            self.edge_ends(pair) + self.edge_line(ln) + self.edge_shape(torch.from_numpy(geometry))
        )
        addition = self.edge_attention(
            z, links, links, key_padding_mask=torch.from_numpy(pad), need_weights=False
        )[0]
        return z + self.edge_gate.tanh() * addition, raw
