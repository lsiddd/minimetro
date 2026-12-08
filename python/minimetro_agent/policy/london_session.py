"""Deploy a frozen attention actor through the public episode and desktop interfaces."""

from dataclasses import dataclass

import numpy as np
import torch

from minimetro_agent.contracts import Decision, plan, public_observation

from .london_attention import History, LondonAttention, frame, frozen_decisions, to_plan
from .options import PlanSession


@dataclass(frozen=True)
class LondonAttentionConfig:
    architecture_version: int = 15
    width: int = 64
    heads: int = 4
    depth: int = 2
    legality: bool = False

    def __post_init__(self):
        if (
            self.architecture_version != 15
            or any(type(k) is not int or k < 1 for k in (self.width, self.heads, self.depth))
            or self.width < 4
            or self.width % self.heads
            or type(self.legality) is not bool
        ):
            raise ValueError("invalid London attention architecture")

    def model(self):
        return LondonAttention(self.width, self.heads, self.depth, self.legality)


class LondonAttentionSession(PlanSession):
    def reset(self):
        super().reset()
        self.history = History()
        self.temperature = getattr(self.model, "evaluation_temperature", 0.0)
        self.policy_rng = np.random.default_rng(getattr(self.model, "evaluation_rng", 362983))
        self.uniforms = self.policy_rng.random(6)

    def outcome(self, t, proposal, ok):
        self.history.observe(t, proposal, ok)
        if self.temperature:
            self.uniforms = self.policy_rng.random(6)

    def act(self, observation, *, deterministic=True):
        return self.act_batch([self], [observation], deterministic=deterministic)[0]

    @staticmethod
    @torch.no_grad()
    def act_batch(policies, observations, *, deterministic=True):
        if len(policies) != len(observations):
            raise ValueError("one observation per policy required")
        if not policies:
            return []
        model = policies[0].model
        if any(p.model is not model for p in policies) or len({id(p) for p in policies}) != len(
            policies
        ):
            raise ValueError("batch requires shared weights and independent episode histories")
        work = []
        frames = []
        result = [None] * len(policies)
        for i, (p, o) in enumerate(zip(policies, observations)):
            o = public_observation(o, copy=False)
            if o["terminal"] or (o["tick"] < p.hold_until and not o["upgrade_offers"]):
                result[i] = Decision(plan(), {"holding": True, "hold_until": p.hold_until})
                continue
            work.append((i, p, o))
            frames.append(frame(o, p.history))
        if work:
            if deterministic:
                temp = work[0][1].temperature
                u = np.asarray([p.uniforms for _, p, _ in work]) if temp else None
                actions = frozen_decisions(model, frames, u, temp, actions_only=True)[0].tolist()
            else:
                actions = model.decide(frames)[0].tolist()
            for (i, p, o), a in zip(work, actions):
                cmd = to_plan(o, a)
                p.remember_choice(o, {"duration": 1}, cmd)
                result[i] = Decision(cmd, {"family": cmd["actions"][-1]["type"], "duration": 1})
        return result

    def remember_rejection(self, observation, proposal, feedback_tick):
        self.outcome(observation["tick"], proposal, False)

    def observe_transition(self, before, decision, following, outcomes, executed_ticks):
        if decision.diagnostics.get("holding"):
            return
        super().observe_transition(before, decision, following, outcomes, executed_ticks)
        if self.confirmed_action:
            self.outcome(before["tick"], decision.plan, True)

    def confirm_previous(self, observation, previous_plan, previous_outcome=None):
        pending = self.confirmed_action is None and self.last_observation is not None
        super().confirm_previous(observation, previous_plan, previous_outcome)
        if pending and self.confirmed_action:
            self.outcome(self.last_observation["tick"], self.last_proposal, True)
