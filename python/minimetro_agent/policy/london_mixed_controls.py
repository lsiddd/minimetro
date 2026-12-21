"""A learned mixture of the spatial actor and the actor for individual controls."""

import math

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from .london_attention import LondonAttention, to_plan
from .london_control_actions import FIRST_CONTROL, Control
from .london_controls import LondonControlAttention


def _split_family_uniform(gate, uniforms, temperature):
    """Partition uniform 0 and reuse its position within the sampled branch."""
    mass = torch.softmax(gate.logits.detach() / temperature, -1).double()
    boundary = (mass[:, 0] / mass.sum(-1)).cpu().numpy()
    local = np.array(uniforms, dtype=np.float64, copy=True)
    if (
        local.shape != (len(boundary), 6)
        or not np.isfinite(local).all()
        or (local < 0).any()
        or (local >= 1).any()
    ):
        raise ValueError("expected six uniforms in [0, 1) per city")
    u = local[:, 0]
    use_controls = u >= boundary
    start = np.where(use_controls, boundary, 0.0)
    width = np.where(use_controls, 1.0 - boundary, boundary)
    # The selected interval always has positive width, including exact gate probabilities 0/1.
    local[:, 0] = np.minimum((u - start) / width, np.nextafter(1.0, 0.0))
    return torch.from_numpy(use_controls), local


class LondonMixedControlAttention(LondonAttention):
    """The saved action family identifies the sampled branch, including distinct wait actions."""

    to_plan = staticmethod(to_plan)

    def __init__(self, width=64, heads=4, depth=2, legality=False):
        super().__init__(width, heads, depth, legality)
        self.config["mixed_controls"] = True
        self.controls = LondonControlAttention(width, heads, depth, legality, control_version=1)
        # There is one critic for both branches. Keep the imported independent checkpoint intact.
        self.controls.value.requires_grad_(False)
        self.control_gate = nn.Linear(width, 1)
        nn.init.zeros_(self.control_gate.weight)
        nn.init.constant_(self.control_gate.bias, math.log(0.1 / 0.9))

    @torch.no_grad()
    def transfer_parent(self, weights, independent_weights=None):
        """Start the incumbent branch exactly at an eight-family spatial RL checkpoint."""
        old = self.state_dict()
        expected = {k for k in old if not k.startswith(("controls.", "control_gate."))}
        if set(weights) != expected or weights["family.bias"].numel() != 8:
            raise ValueError("expected a complete eight-family spatial actor")
        self.load_state_dict(weights, strict=False)
        if independent_weights is None:
            self.controls.transfer_parent(weights)
        else:
            self.controls.load_state_dict(independent_weights, strict=True)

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
        if not fs or return_forecast or not behavior_temperature > 0 or not temperature > 0:
            raise ValueError("expected public frames, positive temperatures and no forecast")
        if actions_only and (
            len(fs) != 1 or actions is not None or not (greedy or uniforms is not None)
        ):
            raise ValueError("fast decisions require one city and a fixed decoder")
        fixed = None if actions is None else torch.as_tensor(actions, dtype=torch.long)
        if fixed is not None and fixed.shape != (len(fs), 6):
            raise ValueError("expected six stored operands")
        z, raw = self.encode(fs)
        global_token = z[:, 0]
        log_odds = self.control_gate(global_token).squeeze(-1)
        gate = Categorical(
            logits=torch.stack((torch.zeros_like(log_odds), log_odds), -1) / behavior_temperature
        )
        local = None
        if fixed is not None:
            family = fixed[:, 0]
            use_controls = (family >= FIRST_CONTROL) & (family <= int(Control.CLOSE))
            if not (((family >= 0) & (family < 8)) | use_controls).all():
                raise ValueError("unrecognized stored branch family")
        elif greedy:
            use_controls = gate.logits.argmax(-1).bool()
        else:
            # A single six-draw table serves both the gate and all operand heads.
            if uniforms is None:
                uniforms = torch.rand((len(fs), 6), dtype=torch.float64).numpy()
            use_controls, local = _split_family_uniform(gate, uniforms, temperature)

        parts = []
        indices = []
        for independent in (False, True):
            ix = (use_controls == independent).nonzero().flatten()
            if not len(ix):
                continue
            which = ix.tolist()
            kwargs = dict(
                actions=None if fixed is None else fixed[ix],
                greedy=greedy,
                uniforms=None if local is None else local[which],
                temperature=temperature,
                behavior_temperature=behavior_temperature,
                actions_only=actions_only,
            )
            group = [fs[i] for i in which]
            if independent:
                result = self.controls.decide(group, **kwargs)
            else:
                # The gate has already encoded these cities with the incumbent encoder.
                result = super()._decide_encoded(group, z[ix], raw[ix], **kwargs)
            parts.append(result)
            indices.append(ix)
        original_order = torch.cat(indices).argsort()

        def ordered(column):
            return torch.cat([p[column] for p in parts], 0)[original_order]

        chosen = ordered(0)
        if actions_only:
            return (chosen,)
        # This is the trajectory estimator H(gate) + H(heads on the sampled branch/prefix).
        # It avoids a second conditional rollout. Both branches use this same state-only value.
        return (
            chosen,
            gate.log_prob(use_controls.long()) + ordered(1),
            self.value(global_token).squeeze(-1),
            gate.entropy() + ordered(3),
        )
