"""Population search for passenger dispatch with equally weighted training maps."""

from dataclasses import dataclass

from minimetro_agent.learning.cem import CemLearner, PopulationTrainConfig
from minimetro_agent.policy.dispatch import DispatchModel, DispatchPolicy


@dataclass(frozen=True)
class DispatchTrainConfig(PopulationTrainConfig):
    algorithm: str = "dispatch"
    seed: int = 53
    population_size: int = 24
    decision_ticks: int = 180
    max_ticks: int = 1_000_000
    queue_urgency: bool = False
    occupied_tunnels: bool = False
    adaptive_dispatch: bool = False
    rail_placement: bool = False

    def __post_init__(self):
        super().__post_init__()
        if self.algorithm != "dispatch":
            raise ValueError("dispatch training requires algorithm dispatch")
        if not all(
            type(v) is bool
            for v in (
                self.queue_urgency,
                self.occupied_tunnels,
                self.adaptive_dispatch,
                self.rail_placement,
            )
        ):
            raise ValueError("dispatch feature flags must be boolean")


class DispatchLearner(CemLearner):
    mean_rate = 0.75
    spread_rate = 0.25
    minimum_spread = 0.10

    def scenario_seeds(self):
        return self.rng.integers(
            4_000_000, 2**40, size=self.config.scenarios_per_candidate
        ).tolist()

    def candidate_ranking(self, scenario_scores):
        centered = scenario_scores - scenario_scores.mean(dim=1, keepdim=True)
        scale = scenario_scores.std(dim=1, keepdim=True, unbiased=False).clamp_min(5)
        return (centered / scale).mean(0)

    def candidate_policy(self, weights):
        model = DispatchModel(self.model.config)
        model.weights.copy_(weights)
        return DispatchPolicy(model)
