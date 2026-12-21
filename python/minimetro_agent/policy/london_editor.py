"""Link attention with additional pointers for editing routes and serving existing tracks."""

import torch
from torch import nn

from .london_attention import EXTEND, MOVE, PIVOT, STOCK, WAIT
from .london_links import LondonLinkAttention


class LondonEditorAttention(LondonLinkAttention):
    def __init__(self, width=64, heads=4, depth=2, legality=False):
        super().__init__(width, heads, depth, legality)
        self.config["edits"] = True
        self.family = nn.Linear(width, 13)
        self.kinds = nn.Embedding(13, width)

    @torch.no_grad()
    def transfer_parent(self, weights):
        current = self.state_dict()
        for key, value in current.items():
            if key in ("family.weight", "family.bias", "kinds.weight"):
                old = weights[key]
                if old.shape[0] != 8 or old.shape[1:] != value.shape[1:]:
                    raise ValueError("expected the eight-family parent")
                value[:8] = old
                for row, (source, offset) in enumerate(
                    zip((STOCK, MOVE, EXTEND, WAIT, PIVOT), (1.2, 0.9, 0.8, 1.5, 1.4)), 8
                ):
                    value[row] = old[source] - (offset if key == "family.bias" else 0.0)
            elif key in weights:
                value.copy_(weights[key])
            elif not key.startswith("edge_"):
                raise ValueError(f"missing parent weight {key}")
        if set(weights) - set(current):
            raise ValueError("incompatible parent")
        self.load_state_dict(current)
