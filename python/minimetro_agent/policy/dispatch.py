"""Learn when to dispatch a vehicle to visible passengers and how to serve their trip."""

from dataclasses import dataclass

import torch
from torch import nn

from minimetro_agent.contracts import Decision, plan, public_observation
from minimetro_agent.engine.native import native_module
from minimetro_agent.policy.options import PlanSession

DISPATCH_WIDTHS = {11: 33, 12: 48, 13: 74, 14: 76}


@dataclass(frozen=True)
class DispatchConfig:
    architecture_version: int = 11
    occupied_tunnels: bool = False

    def __post_init__(self):
        if self.architecture_version not in DISPATCH_WIDTHS:
            raise ValueError(
                f"unsupported service dispatch architecture {self.architecture_version}"
            )
        if type(self.occupied_tunnels) is not bool:
            raise ValueError("occupied_tunnels must be a boolean")


class DispatchModel(nn.Module):
    weights: torch.Tensor

    def __init__(self, config):
        super().__init__()
        self.config = config
        width = DISPATCH_WIDTHS[config.architecture_version]
        self.register_buffer("weights", torch.zeros(width, dtype=torch.float64))


class DispatchPolicy(PlanSession):
    def reset(self):
        super().reset()
        options = {"occupied_tunnels": True} if self.model.config.occupied_tunnels else {}
        self.dispatch = native_module().DispatchSession(
            self.model.weights.tolist(), self.decision_ticks, **options
        )

    def act(self, observation, *, deterministic=True):
        observation = public_observation(observation, copy=False)
        if observation["terminal"] or (
            observation["tick"] < self.hold_until and not observation["upgrade_offers"]
        ):
            return Decision(plan(), {"holding": True, "hold_until": self.hold_until})
        proposal = self.dispatch.choose(observation)
        self.remember_choice(observation, {"duration": 1}, proposal)
        return Decision(proposal, {"family": proposal["actions"][-1]["type"], "duration": 1})

    def remember_rejection(self, observation, proposal, feedback_tick):
        self.dispatch.feedback(observation["tick"], proposal, False)

    def observe_transition(self, before, decision, following, outcomes, executed_ticks):
        if decision.diagnostics.get("holding"):
            return
        super().observe_transition(before, decision, following, outcomes, executed_ticks)
        if self.confirmed_action:
            self.dispatch.feedback(before["tick"], decision.plan, True)

    def confirm_previous(self, observation, previous_plan, previous_outcome=None):
        pending = self.confirmed_action is None and self.last_observation is not None
        super().confirm_previous(observation, previous_plan, previous_outcome)
        if pending and self.confirmed_action and self.last_observation is not None:
            self.dispatch.feedback(self.last_observation["tick"], self.last_proposal, True)
