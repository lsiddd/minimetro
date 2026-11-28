"""Learn a public branch-return critic and then optimize its actor on complete game scores."""

from dataclasses import dataclass

import numpy as np
import torch

from minimetro_agent.contracts import plan
from minimetro_agent.engine.native import ScenarioPool
from minimetro_agent.features.plans import as_plan, plan_catalog
from minimetro_agent.learning.cem import CemLearner, PopulationTrainConfig
from minimetro_agent.policy.afterstate import (
    FEATURE_COUNT,
    AfterstateConfig,
    AfterstateModel,
    AfterstatePolicy,
    afterstate_features,
)


@dataclass(frozen=True)
class AfterstateTrainConfig(PopulationTrainConfig):
    algorithm: str = "afterstate"
    seed: int = 508
    training_seed_start: int = 3_000_001
    population_size: int = 14
    catalog_limit: int = 384
    verify_occupied_tracks: bool = False
    occupancy_shortlist: int = 4
    max_ticks: int = 1_000_000
    bootstrap_episodes: int = 12
    bootstrap_catalog: int = 96
    branch_width: int = 12
    branch_ticks: int = 1800

    def __post_init__(self):
        super().__post_init__()
        if self.algorithm != "afterstate":
            raise ValueError("afterstate configuration requires algorithm afterstate")
        AfterstateConfig(
            catalog_limit=self.catalog_limit,
            verify_occupied_tracks=self.verify_occupied_tracks,
            occupancy_shortlist=self.occupancy_shortlist,
        )
        AfterstateConfig(catalog_limit=self.bootstrap_catalog)
        if type(self.bootstrap_episodes) is not int or self.bootstrap_episodes < 0:
            raise ValueError("bootstrap_episodes must be nonnegative")
        if type(self.branch_width) is not int or not 1 <= self.branch_width <= 256:
            raise ValueError("branch_width must be in 1..256")
        if type(self.branch_ticks) is not int or not 1 <= self.branch_ticks <= 1_000_000:
            raise ValueError("branch_ticks must be in 1..1000000")
        if type(
            self.training_seed_start
        ) is not int or not 0 <= self.training_seed_start < 2**62 - max(
            5_009_700, self.bootstrap_episodes
        ):
            raise ValueError("invalid training seed range")


def congestion_return(observation):
    stations = observation["stations"]
    excess = sum(max(0, len(s["queue"]) - 4) for s in stations)
    pressure = max(s["pressure"] for s in stations)
    return observation["score"] - 1.5 * excess - 25 * pressure - 40 * observation["terminal"]


class BranchPolicy(AfterstatePolicy):
    """A training-only policy with private working copies of its regression statistics."""

    def __init__(self, model, config, precision, target):
        super().__init__(model)
        self.config = config
        self.precision = precision.copy()
        self.target = target.copy()
        self.coefficients = model.critic.detach().cpu().numpy().copy()

    def candidates(self, observation):
        options = plan_catalog(
            observation,
            limit=self.config.bootstrap_catalog,
            seed=self.proposal_rng.randrange(2**32),
        )
        return [option for option in options if option["duration"] == 1]

    def targets(self, observation, candidates):
        # All counterfactuals share a new random future drawn independently of the game seed.
        seed = self.proposal_rng.randrange(2**63)
        pool = ScenarioPool(min(len(candidates), self.config.simulation_workers))
        try:
            batch = pool(observation, [seed] * len(candidates))
            result = batch.step([as_plan(c) for c in candidates], self.config.branch_ticks)
            simulated = result["observations"]
            while True:
                remaining = [
                    0
                    if s["terminal"]
                    else max(0, self.config.branch_ticks - (s["tick"] - observation["tick"]))
                    for s in simulated
                ]
                if not any(remaining):
                    break
                # Waiting resumes after a mandatory resource choice interrupts a branch.
                actions = [
                    plan([{"type": "choose_upgrade", "index": 0}])
                    if s["upgrade_offers"]
                    else plan()
                    for s in simulated
                ]
                previous = simulated
                simulated = batch.step(actions, remaining)["observations"]
                if all(before == after for before, after in zip(previous, simulated)):
                    raise RuntimeError("public counterfactual scenarios made no progress")
        finally:
            pool.close()
        accepted = [i for i, o in enumerate(result["outcomes"]) if o["accepted"]]
        values = np.array([congestion_return(simulated[i]) for i in accepted])
        ticks = sum(s["tick"] - observation["tick"] for s in simulated)
        return accepted, values, ticks

    def ranked(self, observation, candidates):
        x = afterstate_features(observation, candidates)
        predicted = x @ self.coefficients
        order = np.argsort(-predicted, kind="stable").tolist()
        limit = min(self.config.branch_width, len(candidates))
        search = [i for i, c in enumerate(candidates) if c["family"] == "wait"][:1]
        top = max(1, limit // 2) if self.coefficients.any() else 0
        search.extend(i for i in order[:top] if i not in search and len(search) < limit)
        search.extend(
            self.proposal_rng.sample(
                [i for i in range(len(candidates)) if i not in search], limit - len(search)
            )
        )
        accepted, values, ticks = self.targets(observation, [candidates[i] for i in search])
        indices = [search[i] for i in accepted]
        if len(values) > 1 and values.max() != values.min():
            subset = x[indices]
            centered = subset - subset.mean(axis=0)
            self.precision += centered.T @ centered
            self.target += centered.T @ (values - values.mean())
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                self.coefficients = np.linalg.solve(self.precision, self.target)
        ranked = np.argsort(-(values + 0.2 * predicted[indices]), kind="stable")
        order = [indices[i] for i in ranked] + [i for i in order if i not in indices]
        return order, {"simulated_ticks": ticks}


class AfterstateLearner(CemLearner):
    initial_spread = 0.8
    mean_rate = 0.7
    spread_rate = 0.35
    minimum_spread = 0.12

    def __init__(self, model, config):
        self.bootstrap_games = 0
        self.precision = 5.0 * np.eye(FEATURE_COUNT)
        self.target = np.zeros(FEATURE_COUNT)
        self.branch: BranchPolicy | None = None
        super().__init__(model, config)

    def scenario_seeds(self):
        start = self.config.training_seed_start + 9700
        return self.rng.integers(
            start, start + 5_000_000, size=self.config.scenarios_per_candidate
        ).tolist()

    def elite_count(self, size):
        return max(1, int(size * self.config.elite_fraction))

    @property
    def remaining_candidates(self):
        if self.bootstrap_games < self.config.bootstrap_episodes:
            return 1
        return super().remaining_candidates

    def candidate_policy(self, weights):
        model = AfterstateModel(self.model.config)
        model.weights.copy_(weights)
        model.critic.copy_(self.model.critic)
        return AfterstatePolicy(model)

    def propose(self, count):
        if self.bootstrap_games >= self.config.bootstrap_episodes:
            return super().propose(count)
        if count != 1:
            raise ValueError("each bootstrap episode updates the next episode's critic")
        self.branch = BranchPolicy(self.model, self.config, self.precision, self.target)
        return [self.branch], [self.config.training_seed_start + self.bootstrap_games]

    def fit(self, traces, metrics):
        if self.bootstrap_games >= self.config.bootstrap_episodes:
            return super().fit(traces, metrics)
        if len(metrics) != 1 or self.branch is None:
            raise ValueError("missing bootstrap episode")
        metric = metrics[0]
        if metric["seed"] != self.config.training_seed_start + self.bootstrap_games:
            raise ValueError("bootstrap score came from a different scenario")
        if not metric["terminal"] and metric["ticks"] != self.config.max_ticks:
            raise ValueError("incomplete bootstrap episode")
        self.precision, self.target = self.branch.precision, self.branch.target
        changed = not np.array_equal(self.model.critic.numpy(), self.branch.coefficients)
        self.model.critic.copy_(torch.from_numpy(self.branch.coefficients))
        self.branch = None
        self.bootstrap_games += 1
        return {
            "algorithm": self.config.algorithm,
            "optimizer_steps": int(changed),
            "bootstrap_games": self.bootstrap_games,
            "generations": 0,
        }

    def state_dict(self):
        return {
            **super().state_dict(),
            "bootstrap_games": self.bootstrap_games,
            "precision": torch.from_numpy(self.precision),
            "target": torch.from_numpy(self.target),
        }

    def load_state_dict(self, state):
        super().load_state_dict(state)
        count = state["bootstrap_games"]
        precision, target = state["precision"], state["target"]
        if type(count) is not int or not 0 <= count <= self.config.bootstrap_episodes:
            raise ValueError("invalid bootstrap progress")
        if (
            precision.shape != (FEATURE_COUNT, FEATURE_COUNT)
            or target.shape != (FEATURE_COUNT,)
            or not torch.isfinite(precision).all()
            or not torch.isfinite(target).all()
        ):
            raise ValueError("invalid bootstrap regression state")
        self.precision, self.target = precision.numpy().copy(), target.numpy().copy()
        self.bootstrap_games = count
