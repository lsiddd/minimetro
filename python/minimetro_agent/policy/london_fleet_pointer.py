"""A spatial PPO actor with a pointer to a directed segment and vehicle on a long route."""

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from .london_attention import LondonAttention, select_operand
from .london_mixed_controls import _split_family_uniform
from .london_route_edits import MOVE_ON_ROUTE, STOCK_ON_ROUTE


def fleet_commands(f):
    """Construct commands from consecutive visible stops of public routes, in both directions."""
    cache_key = "long-route-fleet"
    if cache_key in f.legal:
        return f.legal[cache_key]
    actions = []
    index = {s["id"]: i for i, s in enumerate(f.public["stations"])}
    if not f.offers:
        for line, route in enumerate(f.public["lines"]):
            stops = route["stops"]
            if len(stops) < 3:
                continue
            count = f.sources.count(line)
            donors = [i for i, source in enumerate(f.sources) if count < 4 or source == line]
            following = stops[1:] + (stops[:1] if route["closed"] else [])
            for a, b in zip(stops, following):
                if a not in index or b not in index:
                    continue
                for src, dst in ((index[a], index[b]), (index[b], index[a])):
                    if f.locomotives and count < 4:
                        actions.append((STOCK_ON_ROUTE, line, src, dst, 0, 0))
                    actions.extend((MOVE_ON_ROUTE, line, src, dst, donor, 0) for donor in donors)
    values = np.asarray(actions, dtype=np.int64).reshape(-1, 6)
    values.flags.writeable = False
    f.legal[cache_key] = values
    return values


class LondonFleetPointer(LondonAttention):
    """A shared state encoder and critic, with distinct labels for the two decoding paths."""

    def __init__(self, width=64, heads=4, depth=2, legality=False):
        super().__init__(width, heads, depth, legality)
        self.config["fleet_pointer"] = True
        self.fleet_gate = nn.Linear(width, 1)
        nn.init.zeros_(self.fleet_gate.weight)
        nn.init.constant_(self.fleet_gate.bias, -0.55)
        self.fleet_query = nn.Linear(width, width, bias=False)
        self.fleet_inputs = nn.Linear(4 * width, width)
        self.fleet_stock = nn.Parameter(torch.randn(width) / width**0.5)

    def transfer_parent(self, weights):
        missing, unexpected = self.load_state_dict(weights, strict=False)
        if unexpected or not missing or any(not k.startswith("fleet_") for k in missing):
            raise ValueError("expected a complete spatial actor")

    def _sample_commands(self, frames, z, catalogs, fixed, greedy, uniforms, temperature, behavior):
        n = max(map(len, catalogs))
        padded = np.zeros((len(frames), n, 6), dtype=np.int64)
        for i, catalog in enumerate(catalogs):
            padded[i, : len(catalog)] = catalog
        table = torch.from_numpy(padded)
        rows = torch.arange(len(frames))[:, None]
        family, line, src, dst, train = table[:, :, :5].unbind(-1)
        ns = torch.tensor([f.ns for f in frames])[:, None]
        nl = torch.tensor([f.nl for f in frames])[:, None]
        # A stock token replaces a missing vehicle. Padded indices are never sampled.
        fleet_index = (1 + ns + nl + train).clamp_max(z.shape[1] - 1)
        vehicle = torch.where(
            (family == MOVE_ON_ROUTE)[:, :, None], z[rows, fleet_index], self.fleet_stock
        )
        parts = torch.cat((z[rows, 1 + ns + line], z[rows, 1 + src], z[rows, 1 + dst], vehicle), -1)
        keys = self.fleet_inputs(parts).tanh()
        logits = (self.fleet_query(z[:, :1]) * keys).sum(-1) / keys.shape[-1] ** 0.5
        support = torch.arange(n)[None] < torch.tensor(list(map(len, catalogs)))[:, None]
        dist = Categorical(logits=(logits / behavior).masked_fill(~support, -1.0e9))
        if fixed is None:
            index = select_operand(dist, greedy, uniforms, 0, temperature)
        else:
            match = (table == fixed[:, None]).all(-1) & support
            if not (match.sum(-1) == 1).all():
                raise ValueError("unsupported directed segment or vehicle")
            index = match.to(torch.long).argmax(-1)
        return table[rows[:, 0], index], dist.log_prob(index), dist.entropy()

    def decide(
        self,
        fs,
        actions=None,
        greedy=False,
        uniforms=None,
        temperature=1.0,
        behavior_temperature=1.0,
        actions_only=False,
        return_forecast=False,
    ):
        if not fs or return_forecast or temperature <= 0 or behavior_temperature <= 0:
            raise ValueError("expected public frames and positive temperatures")
        fixed = None if actions is None else torch.as_tensor(actions, dtype=torch.long)
        if fixed is not None and fixed.shape != (len(fs), 6):
            raise ValueError("expected six operands")
        z, raw = self.encode(fs)
        catalogs = [fleet_commands(f) for f in fs]
        available = torch.tensor([len(a) > 0 for a in catalogs])
        log_odds = self.fleet_gate(z[:, 0]).squeeze(-1) / behavior_temperature
        gate = Categorical(
            logits=torch.stack(
                (torch.zeros_like(log_odds), log_odds.masked_fill(~available, -1.0e9)), -1
            )
        )
        local = None
        if fixed is not None:
            direct = (fixed[:, 0] == STOCK_ON_ROUTE) | (fixed[:, 0] == MOVE_ON_ROUTE)
            if (direct & ~available).any() or not (
                direct | ((fixed[:, 0] >= 0) & (fixed[:, 0] < 8))
            ).all():
                raise ValueError("unavailable London command family")
        elif greedy:
            direct = gate.logits.argmax(-1).bool()
        else:
            if uniforms is None:
                uniforms = torch.rand((len(fs), 6), dtype=torch.float64).numpy()
            direct, local = _split_family_uniform(gate, uniforms, temperature)
        indices, choices, logps, entropies = [], [], [], []
        for use_fleet in (False, True):
            ix = (direct == use_fleet).nonzero().flatten()
            if not len(ix):
                continue
            pick = ix.tolist()
            order = None if fixed is None else fixed[ix]
            u = None if local is None else local[pick]
            frames = [fs[i] for i in pick]
            if use_fleet:
                a, lp, ent = self._sample_commands(
                    frames,
                    z[ix],
                    [catalogs[i] for i in pick],
                    order,
                    greedy,
                    u,
                    temperature,
                    behavior_temperature,
                )
            else:
                out = super()._decide_encoded(
                    frames,
                    z[ix],
                    raw[ix],
                    actions=order,
                    greedy=greedy,
                    uniforms=u,
                    temperature=temperature,
                    behavior_temperature=behavior_temperature,
                    actions_only=actions_only,
                )
                a = out[0]
                if not actions_only:
                    lp, ent = out[1], out[3]
            indices.append(ix)
            choices.append(a)
            if not actions_only:
                logps.append(lp)
                entropies.append(ent)
        restore = torch.cat(indices).argsort()
        chosen = torch.cat(choices)[restore]
        if actions_only:
            return (chosen,)
        return (
            chosen,
            gate.log_prob(direct.to(torch.long)) + torch.cat(logps)[restore],
            self.value(z[:, 0]).squeeze(-1),
            gate.entropy() + torch.cat(entropies)[restore],
        )
