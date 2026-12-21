"""Choose a physical drop position after the spatial actor selects a directed train segment."""

import torch
from torch import nn
from torch.distributions import Categorical

from .london_attention import MOVE, STOCK, LondonAttention, select_operand, to_plan

DROP_STOCK, DROP_MOVE = 27, 28
# Zero retains the incumbent action representation and its placement at the destination.
FRACTIONS = (1.0, 0.75, 0.5, 0.25, 0.0)


def drop_plan(observation, action):
    kind, line, origin, dest, train, position = map(int, action)
    if kind not in (DROP_STOCK, DROP_MOVE) or not 0 < position < len(FRACTIONS) or origin == dest:
        raise ValueError("invalid train drop action")
    base = STOCK if kind == DROP_STOCK else MOVE
    plan = to_plan(observation, [base, line, origin, dest, train, 0])
    plan["actions"][-1]["fraction"] = FRACTIONS[position]
    return plan


class LondonTrainDropAttention(LondonAttention):
    def __init__(self, width=64, heads=4, depth=2, legality=False):
        super().__init__(width, heads, depth, legality)
        self.config["train_drop"] = True
        self.drop_position = nn.Sequential(
            nn.Linear(4 * width, width), nn.Tanh(), nn.Linear(width, len(FRACTIONS))
        )
        # The endpoint learned by the parent remains the most probable initial choice.
        nn.init.zeros_(self.drop_position[-1].weight)
        with torch.no_grad():
            self.drop_position[-1].bias.zero_()
            self.drop_position[-1].bias[0] = 1.5

    def transfer_parent(self, weights):
        missing, unexpected = self.load_state_dict(weights, strict=False)
        if (
            set(missing) != {k for k in self.state_dict() if k.startswith("drop_position.")}
            or unexpected
        ):
            raise ValueError("expected a full spatial policy")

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
        if return_forecast:
            raise ValueError("train drop policy has no pressure predictor")
        fixed = None if actions is None else torch.as_tensor(actions, dtype=torch.long)
        base = None
        if fixed is not None:
            if fixed.shape != (len(fs), 6):
                raise ValueError("expected six action operands")
            ordinary_fleet = (fixed[:, 0] == STOCK) | (fixed[:, 0] == MOVE)
            if (fixed[ordinary_fleet, 5] != 0).any():
                raise ValueError("the endpoint uses its original action family")
            base = fixed.clone()
            alternate = (base[:, 0] == DROP_STOCK) | (base[:, 0] == DROP_MOVE)
            if (
                (base[alternate, 5] <= 0)
                | (base[alternate, 5] >= len(FRACTIONS))
                | (base[alternate, 2] == base[alternate, 3])
            ).any():
                raise ValueError("invalid stored train drop")
            base[alternate, 0] = torch.where(base[alternate, 0] == DROP_STOCK, STOCK, MOVE)
            base[alternate, 5] = 0
        z, raw = self.encode(fs)
        result = super().decide(
            fs,
            actions=base,
            greedy=greedy,
            uniforms=uniforms,
            temperature=temperature,
            behavior_temperature=behavior_temperature,
            actions_only=actions_only,
            _encoded=(z, raw),
        )
        chosen = result[0].clone()
        kind, _, source, destination, vehicle, _ = chosen.T
        active = (((kind == STOCK) | (kind == MOVE)) & (source != destination)).nonzero().flatten()
        if not len(active):
            return result
        ns = torch.tensor([fs[i].ns for i in active])
        nl = torch.tensor([fs[i].nl for i in active])
        train_token = (1 + ns + nl + vehicle[active]).clamp_max(z.shape[1] - 1)
        context = torch.cat(
            (
                z[active, 0],
                z[active, 1 + source[active]],
                z[active, 1 + destination[active]],
                torch.where(
                    (kind[active] == MOVE)[:, None],
                    z[active, train_token],
                    self.kinds(kind[active]),
                ),
            ),
            dim=-1,
        )
        dist = Categorical(logits=self.drop_position(context) / behavior_temperature)
        if fixed is None:
            u = None if uniforms is None else uniforms[active.tolist()]
            fraction = select_operand(dist, greedy, u, 5, temperature)
        else:
            fraction = fixed[active, 5]
        change = active[fraction != 0]
        chosen[change, 0] = torch.where(kind[change] == STOCK, DROP_STOCK, DROP_MOVE)
        chosen[active, 5] = fraction
        if actions_only:
            return (chosen,)
        _, logp, value, entropy = result
        return (
            chosen,
            logp.index_add(0, active, dist.log_prob(fraction)),
            value,
            entropy.index_add(0, active, dist.entropy()),
        )
