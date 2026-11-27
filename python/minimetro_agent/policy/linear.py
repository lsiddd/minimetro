"""A deterministic linear policy over the public plan grammar."""

from dataclasses import dataclass

import torch
from torch import nn

from minimetro_agent.contracts import Decision, plan, public_observation
from minimetro_agent.features.plan_features import plan_features
from minimetro_agent.features.plans import FAMILIES, as_plan, plan_catalog
from minimetro_agent.policy.options import PlanSession

# Public command descriptors: fleet on the line, route length, coverage and
# available locomotives. A separate coefficient per operation lets the same
# resource have different effects on e.g. move_train and extend.
STATE_COLUMNS = (20, 21, 28, 33)
FAMILY_INDEX = {name: index for index, name in enumerate(FAMILIES)}
BASE_FEATURE_COUNT = 36 + 4 + 3 + len(FAMILIES) * (1 + len(STATE_COLUMNS))


@dataclass(frozen=True)
class LinearConfig:
    architecture_version: int = 9
    catalog_limit: int = 96
    route_context: bool = False

    def __post_init__(self):
        if self.architecture_version != 9:
            raise ValueError("linear plan policy requires architecture 9")
        if type(self.catalog_limit) is not int or not 3 <= self.catalog_limit <= 65536:
            raise ValueError("catalog_limit must be an integer in 3..65536")
        if type(self.route_context) is not bool:
            raise ValueError("route_context must be a boolean")


class LinearPlanModel(nn.Module):
    weights: torch.Tensor
    candidate_plan = staticmethod(as_plan)

    def __init__(self, config):
        super().__init__()
        self.config = config
        width = BASE_FEATURE_COUNT + (4 if config.route_context else 0)
        self.register_buffer("weights", torch.zeros(width, dtype=torch.float64))

    def candidates(self, observation):
        return plan_catalog(observation, limit=self.config.catalog_limit)

    def forward(self, observation, candidates):
        # The linear policy consumes descriptors only. Graph node indices are
        # unnecessary, so the sole global node suffices for feature preparation.
        features = plan_features(
            observation, candidates, {("global", 0): 0}, route_context=self.config.route_context
        )
        descriptors = self.weights.new_zeros(len(candidates), 36)
        descriptors.index_add_(0, features["command_plan"], features["descriptors"].to(descriptors))
        indices = [FAMILY_INDEX[candidate["family"]] for candidate in candidates]
        families = nn.functional.one_hot(torch.tensor(indices), len(FAMILIES)).to(descriptors)
        interactions = families.unsqueeze(2) * descriptors[:, None, STATE_COLUMNS]
        columns = [
            descriptors,
            features["costs"],
            features["durations"],
            families,
            interactions.flatten(1),
        ]
        if self.config.route_context:
            columns.append(features["route_context"])
        inputs = torch.cat(columns, dim=1)
        # All plans see the same state. Standardize across its actual support
        # so a route count and a rare categorical feature use comparable units.
        centered = inputs - inputs.mean(dim=0)
        return (centered / inputs.std(dim=0, unbiased=False).clamp_min(0.05)) @ self.weights


class LinearPlanPolicy(PlanSession):
    def act(self, observation, *, deterministic=True):
        observation = public_observation(observation, copy=False)
        if self.holding(observation):
            return Decision(plan(), {"holding": True, "hold_until": self.hold_until})
        candidates = self.available_candidates(observation)
        with torch.no_grad():
            index = int(self.model(observation, candidates).argmax())
        selected = candidates[index]
        proposal = as_plan(selected)
        self.remember_choice(observation, selected, proposal)
        return Decision(
            proposal,
            {
                "family": selected["family"],
                "duration": selected["duration"],
                "grammar_version": 1,
                "catalog_size": len(candidates),
            },
            {"catalog": candidates, "action_index": index, "log_probability": 0.0},
        )
