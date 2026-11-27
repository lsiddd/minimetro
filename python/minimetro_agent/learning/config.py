"""One configuration shared by the library, CLI and experiment runner."""

import math
from dataclasses import asdict, dataclass, field

from minimetro_agent.contracts import validate_episode_horizon
from minimetro_agent.engine.native import default_worker_count
from minimetro_agent.policy.config import ARCHITECTURE_VERSION

EXECUTION_FIELDS = frozenset(
    {
        "threads",
        "workers",
        "simulation_workers",
        "catalog_workers",
        "compile_model",
        "lazy_inference",
        "selected_group_likelihood",
        "episodes",
        "forever",
        "checkpoint_retention",
        "episode_retention",
        "record_behavior",
        "validation_every",
        "wall_seconds",
        "device",
    }
)


@dataclass(frozen=True)
class RunConfig:
    algorithm: str
    episodes: int = 50
    forever: bool = False
    training_tick_budget: int | None = None
    seed: int = 42
    decision_ticks: int = 60
    max_ticks: int = 36000
    threads: int = 1
    workers: int = field(default_factory=lambda: 4 * default_worker_count())
    simulation_workers: int = field(default_factory=default_worker_count)
    catalog_workers: int = 1
    validation_every: int = 128
    validation_episodes: int = 8
    validation_mode: str = "deterministic"
    checkpoint_retention: int = 5
    episode_retention: int = 100
    record_behavior: bool = False
    wall_seconds: float | None = None

    def __post_init__(self):
        if self.wall_seconds is not None and (
            not math.isfinite(self.wall_seconds) or self.wall_seconds <= 0
        ):
            raise ValueError("wall_seconds must be positive and finite")
        validate_episode_horizon(self.decision_ticks, self.max_ticks)
        positive = (
            "episodes",
            "threads",
            "workers",
            "simulation_workers",
            "catalog_workers",
            "validation_episodes",
            "checkpoint_retention",
            "episode_retention",
        )
        nonnegative = ("seed", "validation_every")
        for key in positive + nonnegative:
            value = getattr(self, key)
            if type(value) is not int or value < (1 if key in positive else 0):
                raise ValueError(f"{key} has an invalid integer value")
        if self.seed >= 2**64:
            raise ValueError("seed must fit u64")
        if max(self.workers, self.simulation_workers) > 256:
            raise ValueError("workers and simulation_workers must not exceed 256")
        if self.training_tick_budget is not None:
            if type(self.training_tick_budget) is not int or self.training_tick_budget < 1:
                raise ValueError("training_tick_budget must be positive")
            if self.forever:
                raise ValueError("choose forever or a training_tick_budget")
        if self.validation_mode not in {"stochastic", "deterministic", "both"}:
            raise ValueError("invalid validation_mode")

    def resume_changes(self, previous):
        previous = {**asdict(type(self)(algorithm=self.algorithm)), **previous}
        changes = {}
        for key, value in asdict(self).items():
            before = previous[key]
            if value == before:
                continue
            if key in {"max_ticks", "training_tick_budget"}:
                if before is not None and value is not None and value < before:
                    raise ValueError(f"{key} cannot be reduced on resume")
            elif key not in EXECUTION_FIELDS:
                raise ValueError(f"resume config differs at {key}; start a new run")
            changes[key] = {"before": before, "after": value}
        return changes


@dataclass(frozen=True)
class TrainConfig(RunConfig):
    algorithm: str = "recurrent_ppo"
    learning_rate: float = 0.0003
    width: int = 64
    graph_layers: int = 2
    compile_model: bool = False
    lazy_inference: bool = True
    selected_group_likelihood: bool = True
    ppo_epochs: int = 4
    sequence_length: int = 32
    minibatch_size: int = 128
    gamma: float = 1.0
    gae_lambda: float = 0.97
    clip_ratio: float = 0.2
    target_kl: float = 0.02
    value_coefficient: float = 0.5
    entropy_coefficient: float = 0.005
    initial_checkpoint: str | None = None

    def __post_init__(self):
        super().__post_init__()
        expected = "world_model" if self.resolved_architecture_version == 8 else "recurrent_ppo"
        if self.algorithm != expected:
            raise ValueError("algorithm and configuration type disagree")
        for key in ("width", "ppo_epochs", "sequence_length", "minibatch_size", "graph_layers"):
            value = getattr(self, key)
            if type(value) is not int or value < (0 if key == "graph_layers" else 1):
                raise ValueError(f"{key} has an invalid integer value")
        for key in (
            "learning_rate",
            "gamma",
            "gae_lambda",
            "clip_ratio",
            "target_kl",
            "value_coefficient",
            "entropy_coefficient",
        ):
            if not math.isfinite(getattr(self, key)):
                raise ValueError(f"{key} must be finite")
        if (
            self.learning_rate <= 0
            or self.gamma != 1
            or not 0 <= self.gae_lambda <= 1
            or not 0 < self.clip_ratio < 1
            or self.target_kl <= 0
            or min(self.value_coefficient, self.entropy_coefficient) < 0
        ):
            raise ValueError("invalid raw-score PPO coefficients (gamma must equal 1)")

    @property
    def resolved_architecture_version(self):
        return ARCHITECTURE_VERSION
