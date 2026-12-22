import numpy as np
import torch
from torch import nn

from .london_attention import D
from .london_control_actions import FIRST_CONTROL, WITH_DESTINATION, WITH_LINE, WITH_SOURCE, Control

PHYSICS_WIDTH = 48


class ControlCritic(nn.Module):
    def __init__(self, width, *, public_only=False):
        super().__init__()
        self.public_only = public_only
        if public_only:
            self.public = nn.Sequential(nn.Linear(D, width), nn.SiLU(), nn.RMSNorm(width))
            self.state = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.RMSNorm(width))
            return
        self.family = nn.Embedding(len(Control), width)
        self.stock = nn.Parameter(torch.zeros(width))
        self.role = nn.Embedding(5, width)
        self.prefix = nn.GRUCell(width, width)
        self.public = nn.Sequential(nn.Linear(D, width), nn.SiLU(), nn.RMSNorm(width))
        self.physical = nn.Sequential(
            nn.Linear(PHYSICS_WIDTH, width), nn.SiLU(), nn.Linear(width, width), nn.RMSNorm(width)
        )
        self.state = nn.Sequential(nn.Linear(4 * width, width), nn.SiLU(), nn.RMSNorm(width))

    def forward(self, raw, physics, frames, actions=None):
        entities = self.public(raw.detach())
        valid = raw[:, :, :4].sum(-1, keepdim=True)
        overview = (entities * valid).sum(1) / valid.sum(1).clamp_min(1)
        if self.public_only:
            if physics is not None or actions is not None:
                raise ValueError(
                    "the self-play critic requires a public state without action prefixes"
                )
            return self.state(torch.cat((entities[:, 0], overview), -1))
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
        state = self.state(torch.cat((entities[:, 0], overview, mean, peak), -1))
        if actions is None:
            return state
        kind, line, src, dst, vehicle, _ = actions.unbind(1)
        selected = kind.tolist()
        stations = torch.tensor([f.ns for f in frames])
        trains = 1 + stations + torch.tensor([f.nl for f in frames])
        offset = torch.where(kind == Control.CARRIAGE, trains, 1)
        batch = torch.arange(len(raw))

        def entity(index):
            return entities[batch, index.clamp(0, entities.size(1) - 1)]

        def uses(kinds):
            return torch.tensor([k in kinds for k in selected])

        allocation = kind == Control.ALLOCATE
        train = entity(trains + vehicle - allocation.long())
        train = torch.where((allocation & (vehicle == 0))[:, None], self.stock, train)
        inputs = (
            (self.family(kind - FIRST_CONTROL), torch.ones_like(kind, dtype=torch.bool)),
            (entity(offset + src), uses(WITH_SOURCE)),
            (entity(offset + dst), uses(WITH_DESTINATION)),
            (entity(1 + stations + line), uses(WITH_LINE)),
            (train, allocation | (kind == Control.ATTACH)),
        )
        contexts = [state]
        for k, (token, enabled) in enumerate(inputs):
            updated = self.prefix(token + self.role.weight[k], state)
            state = torch.where(enabled[:, None], updated, state)
            contexts.append(state)
        return torch.stack(contexts, dim=1)
