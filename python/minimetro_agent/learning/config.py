"""One configuration shared by the library, CLI and experiment runner."""

import math
from dataclasses import asdict, dataclass, field

from minimetro_agent.contracts import CITIES, validate_episode_horizon
from minimetro_agent.engine.native import default_worker_count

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


def stored_config(values):
    """Recover the training semantics of older checkpoints before applying defaults."""
    values = dict(values)
    values.pop("burn_in", None)
    if values.get("algorithm") == "cem":
        values.setdefault("route_context", False)
    elif values.get("algorithm") == "world_model":
        # Early world-model checkpoints serialized unused PPO optimizer settings.
        for name in (
            "ppo_epochs",
            "minibatch_size",
            "clip_ratio",
            "target_kl",
            "selected_group_likelihood",
        ):
            values.pop(name, None)
    return values


@dataclass(frozen=True)
class RunConfig:
    algorithm: str
    city: str = field(default="London", kw_only=True)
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
        if self.city not in CITIES:
            raise ValueError(f"unknown city: {self.city}")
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
        previous = {**asdict(type(self)(algorithm=self.algorithm)), **stored_config(previous)}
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
class NeuralTrainConfig(RunConfig):
    learning_rate: float = 0.0003
    width: int = 64
    graph_layers: int = 2
    lazy_inference: bool = True
    sequence_length: int = 32
    gamma: float = 1.0
    gae_lambda: float = 0.97
    value_coefficient: float = 0.5
    entropy_coefficient: float = 0.005
    initial_checkpoint: str | None = None
    compile_model: bool = False

    def __post_init__(self):
        super().__post_init__()
        for key in ("width", "sequence_length", "graph_layers"):
            value = getattr(self, key)
            if type(value) is not int or value < (0 if key == "graph_layers" else 1):
                raise ValueError(f"{key} has an invalid integer value")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if self.gamma != 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError("gamma must equal 1 and gae_lambda must be in [0, 1]")
        for key in ("value_coefficient", "entropy_coefficient"):
            value = getattr(self, key)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and nonnegative")


@dataclass(frozen=True)
class TrainConfig(NeuralTrainConfig):
    algorithm: str = "recurrent_ppo"
    selected_group_likelihood: bool = True
    ppo_epochs: int = 4
    minibatch_size: int = 128
    clip_ratio: float = 0.2
    target_kl: float = 0.02

    def __post_init__(self):
        super().__post_init__()
        if self.algorithm != "recurrent_ppo":
            raise ValueError("PPO configuration requires algorithm recurrent_ppo")
        for key in ("ppo_epochs", "minibatch_size"):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        if not 0 < self.clip_ratio < 1 or not math.isfinite(self.target_kl) or self.target_kl <= 0:
            raise ValueError(
                "clip_ratio must be in (0, 1) and target_kl must be finite and positive"
            )
