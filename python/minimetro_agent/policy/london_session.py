"""Deploy a frozen attention actor through the public episode and desktop interfaces."""

from dataclasses import dataclass

import numpy as np
import torch

from minimetro_agent.contracts import Decision, plan, public_observation

from .london_attention import History, LondonAttention, frame, frozen_decisions, to_plan
from .london_control_actions import control_ticks
from .london_search import public_search_rng, search_control
from .options import PlanSession


@dataclass(frozen=True)
class LondonAttentionConfig:
    architecture_version: int = 15
    width: int = 192
    heads: int = 4
    depth: int = 4
    control_version: int = 2
    legality: bool = False
    temporal: bool = False
    links: bool = False
    edits: bool = False
    controls: bool | None = None
    mixed_controls: bool = False
    move_acceptance: bool = False
    fleet_pointer: bool = False
    train_drop: bool = False
    forecast: bool = False
    relations: bool = False
    waypoint: bool = False
    endgame_score: int = 0
    self_play: bool = False

    def __post_init__(self):
        if self.controls is None:
            default = not any(
                (
                    self.links,
                    self.edits,
                    self.temporal,
                    self.forecast,
                    self.relations,
                    self.waypoint,
                    self.train_drop,
                    self.endgame_score,
                    self.mixed_controls,
                    self.fleet_pointer,
                    self.move_acceptance,
                )
            )
            object.__setattr__(self, "controls", default)
            if default:
                object.__setattr__(self, "links", True)
                object.__setattr__(self, "legality", True)
        if (
            self.architecture_version != 15
            or type(self.control_version) is not int
            or self.control_version not in (1, 2)
            or any(type(k) is not int or k < 1 for k in (self.width, self.heads, self.depth))
            or self.width < 4
            or self.width % self.heads
            or type(self.self_play) is not bool
            or (self.self_play and (not self.controls or self.control_version != 2))
            or type(self.temporal) is not bool
            or type(self.links) is not bool
            or type(self.mixed_controls) is not bool
            or type(self.train_drop) is not bool
            or type(self.move_acceptance) is not bool
            or type(self.fleet_pointer) is not bool
            or type(self.controls) is not bool
            or (self.controls and (not self.links or self.edits))
            or type(self.edits) is not bool
            or type(self.forecast) is not bool
            or type(self.relations) is not bool
            or type(self.waypoint) is not bool
            or type(self.endgame_score) is not int
            or self.endgame_score < 0
            or sum(
                (
                    self.forecast,
                    self.links,
                    self.temporal,
                    self.relations,
                    self.waypoint,
                    bool(self.endgame_score),
                    self.mixed_controls,
                    self.move_acceptance,
                    self.fleet_pointer,
                    self.train_drop,
                )
            )
            > 1
            or (self.waypoint and self.legality)
            or (self.edits and not self.links)
            or type(self.legality) is not bool
        ):
            raise ValueError("invalid London attention architecture")

    def model(self):
        if self.move_acceptance:
            from .london_move_acceptance import LondonMoveAcceptanceAttention

            return LondonMoveAcceptanceAttention(self.width, self.heads, self.depth, self.legality)
        if self.train_drop:
            from .london_train_drop import LondonTrainDropAttention

            return LondonTrainDropAttention(self.width, self.heads, self.depth, self.legality)
        if self.fleet_pointer:
            from .london_fleet_pointer import LondonFleetPointer

            return LondonFleetPointer(self.width, self.heads, self.depth, self.legality)
        if self.mixed_controls:
            from .london_mixed_controls import LondonMixedControlAttention

            return LondonMixedControlAttention(self.width, self.heads, self.depth, self.legality)
        if self.controls:
            from .london_controls import LondonControlAttention

            return LondonControlAttention(
                self.width,
                self.heads,
                self.depth,
                self.legality,
                control_version=self.control_version,
                self_play=self.self_play,
            )
        if self.endgame_score:
            from .london_endgame import LondonEndgameAttention

            return LondonEndgameAttention(
                self.width, self.heads, self.depth, self.legality, self.endgame_score
            )
        if self.waypoint:
            from .london_waypoint import LondonWaypointAttention

            return LondonWaypointAttention(self.width, self.heads, self.depth, self.legality)
        if self.relations:
            from .london_relations import LondonRelationAttention

            return LondonRelationAttention(self.width, self.heads, self.depth, self.legality)
        if self.forecast:
            from .london_pressure import LondonPressureAttention

            return LondonPressureAttention(self.width, self.heads, self.depth, self.legality)
        if self.edits:
            from .london_editor import LondonEditorAttention

            return LondonEditorAttention(self.width, self.heads, self.depth, self.legality)
        if self.links:
            from .london_links import LondonLinkAttention

            return LondonLinkAttention(self.width, self.heads, self.depth, self.legality)
        if self.temporal:
            from .london_temporal import LondonTemporalAttention

            return LondonTemporalAttention(self.width, self.heads, self.depth, self.legality)
        return LondonAttention(self.width, self.heads, self.depth, self.legality)


class LondonAttentionSession(PlanSession):
    def reset(self):
        super().reset()
        self.history = getattr(self.model, "new_history", History)()
        self.event_clock = self.model.config.get("controls", False)
        self.temperature = self.model.evaluation_temperature
        self.policy_rng = np.random.default_rng(self.model.evaluation_rng)
        self.uniforms = self.policy_rng.random(6)
        self.search_step = 0

    def outcome(self, t, proposal, ok):
        self.history.observe(t, proposal, ok)
        self.search_step += 1
        if self.temperature:
            self.uniforms = self.policy_rng.random(6)

    def act(self, observation, *, deterministic=True):
        return self.act_batch([self], [observation], deterministic=deterministic)[0]

    @staticmethod
    @torch.inference_mode()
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
        result: dict[int, Decision] = {}
        for i, (p, o) in enumerate(zip(policies, observations)):
            o = public_observation(o, copy=False)
            if o["terminal"] or (o["tick"] < p.hold_until and not o["upgrade_offers"]):
                result[i] = Decision(plan(), {"holding": True, "hold_until": p.hold_until})
                continue
            work.append((i, p, o))
            frames.append(frame(o, p.history))
        if work:
            search = getattr(model, "evaluation_search", None)
            if search is not None:
                choices = [
                    search_control(
                        model,
                        f,
                        p.history,
                        public_search_rng(model.evaluation_rng, p.search_step),
                        search,
                        temperature=p.temperature or 1.0,
                    )
                    for (_, p, _), f in zip(work, frames, strict=True)
                ]
                actions = [choice.action.tolist() for choice in choices]
            elif deterministic:
                temp = work[0][1].temperature
                u = np.asarray([p.uniforms for _, p, _ in work]) if temp else None
                actions = frozen_decisions(model, frames, u, temp, actions_only=True)[0].tolist()
            else:
                actions = model.decide(frames)[0].tolist()
            for j, ((i, p, o), a) in enumerate(zip(work, actions, strict=True)):
                cmd = to_plan(o, a)
                p.remember_choice(o, {"duration": 1}, cmd)
                diagnostics = {"family": cmd["actions"][-1]["type"], "duration": 1}
                if search is not None:
                    diagnostics["search_simulations"] = int(choices[j].tree.visits.sum())
                if p.event_clock:
                    diagnostics["advance_ticks"] = control_ticks(a)
                    # The event-aware engine returns only when another decision is due.
                    p.hold_until = o["tick"]
                result[i] = Decision(cmd, diagnostics)
        return [result[i] for i in range(len(policies))]

    def remember_rejection(self, observation, proposal, feedback_tick):
        self.outcome(observation["tick"], proposal, False)

    def observe_transition(self, before, decision, following, outcomes, executed_ticks):
        if decision.diagnostics.get("holding") or self.confirmed_action is not None:
            return
        super().observe_transition(before, decision, following, outcomes, executed_ticks)
        if self.confirmed_action:
            self.outcome(before["tick"], decision.plan, True)

    def confirm_previous(self, observation, previous_plan, previous_outcome=None):
        pending = self.last_observation if self.confirmed_action is None else None
        super().confirm_previous(observation, previous_plan, previous_outcome)
        if pending is not None and self.confirmed_action:
            self.outcome(pending["tick"], self.last_proposal, True)
