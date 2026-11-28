"""Cross-entropy policy search on complete game scores with common random numbers."""

import math
from dataclasses import dataclass

import numpy as np
import torch

from minimetro_agent.learning.config import RunConfig
from minimetro_agent.policy.linear import LinearConfig, LinearPlanModel, LinearPlanPolicy


@dataclass(frozen=True)
class PopulationTrainConfig(RunConfig):
    episodes: int = 1600
    decision_ticks: int = 300
    validation_every: int = 160
    validation_episodes: int = 12
    population_size: int = 20
    scenarios_per_candidate: int = 2
    elite_fraction: float = 0.25
    catalog_limit: int = 96

    def __post_init__(self):
        super().__post_init__()
        if (
            type(self.population_size) is not int
            or not 2 <= self.population_size <= 256
            or self.population_size % 2
        ):
            raise ValueError("population_size must be an even integer in 2..256")
        if (
            type(self.scenarios_per_candidate) is not int
            or not 1 <= self.scenarios_per_candidate <= 256
        ):
            raise ValueError("scenarios_per_candidate must be in 1..256")
        if not 0 < self.elite_fraction < 1:
            raise ValueError("elite_fraction must be in (0, 1)")
        if self.validation_mode != "deterministic":
            raise ValueError("CEM explores during training and has a deterministic deployed policy")


@dataclass(frozen=True)
class CemTrainConfig(PopulationTrainConfig):
    algorithm: str = "cem"
    route_context: bool = True

    def __post_init__(self):
        super().__post_init__()
        if self.algorithm != "cem":
            raise ValueError("CEM configuration requires algorithm cem")
        LinearConfig(catalog_limit=self.catalog_limit, route_context=self.route_context)


class CemLearner:
    initial_spread = 1.0
    mean_rate = 0.8
    spread_rate = 0.3
    minimum_spread = 0.15

    def __init__(self, model, config):
        self.model, self.config = model, config
        self.rng = np.random.default_rng(config.seed)
        self.spread = torch.full_like(model.weights, self.initial_spread)
        self.generations = 0
        self.discard_generation()

    def discard_generation(self):
        size = self.config.population_size
        noise = torch.from_numpy(self.rng.standard_normal((size // 2, self.spread.numel())))
        self.population = self.model.weights + torch.cat((noise, -noise)) * self.spread
        self.seeds = self.scenario_seeds()
        self.scores: list[float] = []

    def scenario_seeds(self):
        return self.rng.integers(1, 2**62, size=self.config.scenarios_per_candidate).tolist()

    def candidate_policy(self, weights):
        model = LinearPlanModel(self.model.config)
        model.weights.copy_(weights)
        return LinearPlanPolicy(model)

    def elite_count(self, size):
        return math.ceil(size * self.config.elite_fraction)

    def candidate_ranking(self, scenario_scores):
        return scenario_scores.mean(0)

    @property
    def remaining_candidates(self):
        return len(self.seeds) * len(self.population) - len(self.scores)

    def propose(self, count):
        if not 1 <= count <= self.remaining_candidates:
            raise ValueError("requested batch exceeds the remaining CEM generation")
        policies, seeds = [], []
        for slot in range(len(self.scores), len(self.scores) + count):
            scenario, candidate = divmod(slot, len(self.population))
            policies.append(self.candidate_policy(self.population[candidate]))
            seeds.append(self.seeds[scenario])
        return policies, seeds

    def fit(self, traces, metrics):
        if len(metrics) > self.remaining_candidates:
            raise ValueError("too many scores for the current generation")
        scores = []
        for slot, metric in enumerate(metrics, start=len(self.scores)):
            if metric["seed"] != self.seeds[slot // len(self.population)]:
                raise ValueError("CEM score came from a different scenario")
            if not metric["terminal"] and metric["ticks"] != self.config.max_ticks:
                raise ValueError("CEM requires complete games or the common score horizon")
            if not math.isfinite(metric["score"]):
                raise ValueError("CEM scores must be finite")
            scores.append(float(metric["score"]))
        self.scores.extend(scores)
        if self.remaining_candidates:
            return {
                "algorithm": self.config.algorithm,
                "optimizer_steps": 0,
                "generations": self.generations,
            }

        scenario_scores = torch.tensor(self.scores, dtype=self.spread.dtype).view(
            -1, len(self.population)
        )
        ranking = self.candidate_ranking(scenario_scores)
        elite_count = self.elite_count(len(ranking))
        cutoff = ranking.topk(elite_count).values[-1]
        above, ties = ranking > cutoff, ranking == cutoff
        # Split boundary ties equally. If everyone tied, the episode supplies
        # no ranking signal and must not collapse the search distribution.
        changed = bool(ranking.max() != ranking.min())
        if changed:
            weights = (
                above.to(self.spread) + ties * ((elite_count - int(above.sum())) / int(ties.sum()))
            ) / elite_count
            mean = weights @ self.population
            variance = weights @ (self.population - mean).square()
            self.model.weights.lerp_(mean, self.mean_rate)
            self.spread.lerp_(variance.sqrt(), self.spread_rate).clamp_(min=self.minimum_spread)
        self.generations += 1
        report = {
            "algorithm": self.config.algorithm,
            "optimizer_steps": int(changed),
            "generations": self.generations,
            "population_mean_score": float(scenario_scores.mean()),
            "elite_cutoff_score": float(scenario_scores.mean(0)[above | ties].min()),
        }
        self.discard_generation()
        return report

    def state_dict(self):
        return {
            "schema_version": 1,
            "rng": self.rng.bit_generator.state,
            "spread": self.spread,
            "population": self.population,
            "scores": self.scores,
            "seeds": self.seeds,
            "generations": self.generations,
        }

    def load_state_dict(self, state):
        if state.get("schema_version") != 1:
            raise ValueError("unsupported CEM checkpoint")
        population, spread = state["population"], state["spread"]
        if population.shape != self.population.shape or spread.shape != self.spread.shape:
            raise ValueError("CEM checkpoint population shape differs from configuration")
        if (
            not torch.isfinite(population).all()
            or not torch.isfinite(spread).all()
            or (spread <= 0).any()
        ):
            raise ValueError("invalid CEM search distribution")
        seeds, scores = state["seeds"], state["scores"]
        if (
            len(seeds) != len(self.seeds)
            or len(scores) >= len(seeds) * len(population)
            or not all(math.isfinite(value) for value in scores)
        ):
            raise ValueError("invalid partial CEM generation")
        self.population, self.spread = population.clone(), spread.clone()
        self.scores, self.seeds = list(scores), list(seeds)
        self.generations = state["generations"]
        self.rng.bit_generator.state = state["rng"]
