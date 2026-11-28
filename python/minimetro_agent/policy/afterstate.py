"""Score public service-network edits using a fitted rollout critic and a population-trained actor."""

import random
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from minimetro_agent.contracts import Decision, plan, public_observation
from minimetro_agent.engine.native import native_module
from minimetro_agent.features.plans import as_plan
from minimetro_agent.features.service_plans import service_plans
from minimetro_agent.policy.options import PlanSession

# Relative columns of the native afterstate descriptor, in checkpoint order.
GRAPH_COLUMNS = (0, 1, 2, 4, 5, 6, 11, 13, 19, 20, 22, 25, 29, 37, 41)
UPGRADE_COLUMNS = (61, 62, 63, 64)
FAMILY_COLUMNS = (45, 46, 47, 48, 49, 51, 52, 53, 56, 57, 54, 58)
ACTOR_COLUMNS = (*GRAPH_COLUMNS, *UPGRADE_COLUMNS, *FAMILY_COLUMNS)
FEATURE_COUNT = 68
CATALOG_SEED = 53911057


@dataclass(frozen=True)
class AfterstateConfig:
    architecture_version: int = 10
    catalog_limit: int = 384
    verify_occupied_tracks: bool = False
    occupancy_shortlist: int = 4

    def __post_init__(self):
        if self.architecture_version != 10:
            raise ValueError("the afterstate policy requires architecture 10")
        if type(self.catalog_limit) is not int or not 3 <= self.catalog_limit <= 65536:
            raise ValueError("catalog_limit must be an integer in 3..65536")
        if type(self.verify_occupied_tracks) is not bool:
            raise ValueError("verify_occupied_tracks must be a boolean")
        if type(self.occupancy_shortlist) is not int or not 0 <= self.occupancy_shortlist <= 65536:
            raise ValueError("occupancy_shortlist must be an integer in 0..65536")


def afterstate_features(observation, candidates):
    raw = native_module().afterstate_features(observation, candidates)
    return np.frombuffer(raw, dtype="<f8").reshape(len(candidates), FEATURE_COUNT)


class AfterstateModel(nn.Module):
    critic: torch.Tensor
    weights: torch.Tensor
    candidate_plan = staticmethod(as_plan)

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.register_buffer("critic", torch.zeros(FEATURE_COUNT, dtype=torch.float64))
        self.register_buffer("weights", torch.zeros(1 + len(ACTOR_COLUMNS), dtype=torch.float64))
        self.weights[0] = 1  # The first actor uses only the fitted counterfactual critic.

    def forward(self, observation, candidates):
        descriptors = afterstate_features(observation, candidates)
        critic = descriptors @ self.critic.detach().cpu().numpy()
        inputs = np.column_stack((critic, descriptors[:, ACTOR_COLUMNS]))
        normalized = (inputs - inputs.mean(axis=0)) / np.maximum(0.01, inputs.std(axis=0))
        return normalized @ self.weights.detach().cpu().numpy()


class AfterstatePolicy(PlanSession):
    def reset(self):
        super().reset()
        # Independent of the city's seed. Replays regenerate the same proposal sequence.
        self.proposal_rng = random.Random(CATALOG_SEED)

    def candidates(self, observation):
        return service_plans(
            observation,
            limit=self.model.config.catalog_limit,
            seed=self.proposal_rng.randrange(2**32),
        )

    def ranked(self, observation, candidates):
        scores = self.model(observation, candidates)
        return np.argsort(-scores, kind="stable"), {}

    def act(self, observation, *, deterministic=True):
        observation = public_observation(observation, copy=False)
        if self.holding(observation):
            return Decision(plan(), {"holding": True, "hold_until": self.hold_until})
        candidates = self.filter_candidates(observation, self.candidates(observation))
        ranking, diagnostics = self.ranked(observation, candidates)
        ranked = [candidates[i] for i in ranking]
        plans = [as_plan(c) for c in ranked]
        check_rails = self.model.config.verify_occupied_tracks and not observation["upgrade_offers"]
        depth = self.model.config.occupancy_shortlist
        if check_rails and depth == 0:
            # The game validator in this public reconstruction checks geometry and resources too.
            choice = native_module().public_scenario_choice(observation, plans, 285747)
        else:
            allowed = native_module().public_route_choices(
                observation, plans, limit=depth if check_rails else 1
            )
            choice = allowed[0] if allowed else None
            if check_rails and allowed:
                # A moving train can still occupy a tunnel on the route it just left.
                # One public reconstruction checks every alternative at this tick.
                preview = native_module().public_scenario_choice(
                    observation, [plans[i] for i in allowed], 285747
                )
                choice = allowed[preview] if preview is not None else None
        if choice is None:
            choice = next((i for i, c in enumerate(ranked) if c["family"] == "wait"), 0)
        index = int(ranking[choice])
        selected = candidates[index]
        decision = as_plan(selected)
        self.remember_choice(observation, selected, decision)
        return Decision(
            decision,
            {
                "family": selected["family"],
                "duration": 1,
                "grammar_version": 1,
                "catalog_size": len(candidates),
                **diagnostics,
            },
            {"catalog": candidates, "action_index": index, "log_probability": 0.0},
        )
