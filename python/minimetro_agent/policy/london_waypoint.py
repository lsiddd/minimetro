"""An optional learned station pointer when a train is placed on a route."""

import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F

from .london_attention import MOVE, STOCK, LondonAttention, select_operand


class LondonWaypointAttention(LondonAttention):
    def __init__(self, width=64, heads=4, depth=2, legality=False):
        if legality:
            raise ValueError("the two-stop geometry mask does not validate a three-stop proposal")
        super().__init__(width, heads, depth)
        self.config["waypoint"] = True
        self.waypoint_query = nn.Sequential(nn.Linear(4 * width, width), nn.Tanh())
        self.waypoint_keys = nn.Linear(width, width, bias=False)
        self.waypoint_continue = nn.Linear(width, 1)
        nn.init.zeros_(self.waypoint_continue.weight)
        nn.init.constant_(self.waypoint_continue.bias, -0.5)

    def transfer_spatial_weights(self, weights):
        missing, extra = self.load_state_dict(weights, strict=False)
        if extra or not missing or any(not k.startswith("waypoint_") for k in missing):
            raise ValueError("expected the complete spatial parent")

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
        z, raw = self.encode(fs)
        fixed = None if actions is None else torch.as_tensor(actions, dtype=torch.long)
        if fixed is not None and fixed.shape != (len(fs), 7):
            raise ValueError("expected a seven-operand waypoint action")
        out = super()._decide_encoded(
            fs,
            z,
            raw,
            actions=None if fixed is None else fixed[:, :6],
            greedy=greedy,
            uniforms=uniforms,
            temperature=temperature,
            behavior_temperature=behavior_temperature,
            actions_only=actions_only,
            return_forecast=return_forecast,
        )
        base = out[0]
        kind, line, src, dst = base[:, :4].T
        counts = torch.as_tensor([f.ns for f in fs])
        has_choice = ((kind == STOCK) | (kind == MOVE)) & (src != dst) & (counts >= 3)
        take = has_choice.nonzero().flatten()
        extra = torch.zeros_like(kind)
        if fixed is not None and (fixed[~has_choice, 6] != 0).any():
            raise ValueError("unavailable waypoint")
        if len(take):
            n = int(counts[take].max())
            c = self.waypoint_query(
                torch.cat(
                    (
                        z[take, 0],
                        z[take, 1 + counts[take] + line[take]],
                        z[take, 1 + src[take]],
                        z[take, 1 + dst[take]],
                    ),
                    dim=-1,
                )
            )
            logits = (self.waypoint_keys(z[take, 1 : n + 1]) * c[:, None]).sum(-1) / c.shape[
                -1
            ] ** 0.5
            stations = torch.arange(n)[None]
            ok = (
                (stations < counts[take, None])
                & (stations != src[take, None])
                & (stations != dst[take, None])
            )
            lp_station = logits.masked_fill(~ok, float("-inf")).log_softmax(-1)
            gate = self.waypoint_continue(c)
            logits = torch.cat((F.logsigmoid(-gate), F.logsigmoid(gate) + lp_station), dim=1)
            # Keep Categorical's entropy finite and exactly the same support during PPO replay.
            dist = Categorical(
                logits=(logits / behavior_temperature).masked_fill(~logits.isfinite(), -1.0e9)
            )
            if fixed is None:
                # This head is available only for fleet commands. Those never use the upgrade uniform.
                u = None if uniforms is None else uniforms[take.tolist()]
                a = select_operand(dist, greedy, u, 5, temperature)
            else:
                a = fixed[take, 6]
            if (
                (a < 0).any()
                or (a > n).any()
                or not torch.isfinite(logits[torch.arange(len(a)), a]).all()
            ):
                raise ValueError("unsupported stored waypoint")
            extra[take] = a
        result = torch.cat((base, extra[:, None]), dim=1)
        if actions_only:
            return (result,)
        _, logp, value, entropy = out
        if len(take):
            logp = logp.index_add(0, take, dist.log_prob(a))
            entropy = entropy.index_add(0, take, dist.entropy())
        return result, logp, value, entropy
