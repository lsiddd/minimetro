"""Configuration for recurrent model-based policy learning (architecture 8)."""

import math
from dataclasses import dataclass

from .config import NeuralTrainConfig


@dataclass(frozen=True)
class WorldTrainConfig(NeuralTrainConfig):
    algorithm: str = "world_model"
    workers: int = 8
    device: str = "cpu"
    memory_width: int = 128
    ensemble_size: int = 3
    replay_capacity: int = 50000
    replay_bytes: int = 1024**3
    batch_sequences: int = 8
    update_every: int = 64
    imagination_warmup: int = 5000
    imagination_actions: int = 8
    imagination_roots: int = 32
    imagination_weight: float = 0.5
    imagination_ramp: int = 500
    uncertainty_penalty: float = 1.0
    target_tau: float = 0.01

    def __post_init__(self):
        super().__post_init__()
        if self.algorithm != "world_model":
            raise ValueError("world model configuration requires algorithm world_model")
        for name in (
            "memory_width",
            "ensemble_size",
            "replay_capacity",
            "replay_bytes",
            "batch_sequences",
            "update_every",
            "imagination_actions",
            "imagination_roots",
            "imagination_ramp",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.imagination_warmup) is not int or self.imagination_warmup < 0:
            raise ValueError("imagination_warmup must be a nonnegative integer")
        for name in ("imagination_weight", "uncertainty_penalty", "target_tau"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not 0 < self.target_tau <= 1:
            raise ValueError("target_tau must be in (0, 1]")
        if self.device not in {"cpu", "mps"}:
            raise ValueError("device must be cpu or mps")
        if self.initial_checkpoint is not None:
            raise ValueError("world_model starts from scratch; use resume for its own checkpoints")
        if self.compile_model:
            raise ValueError("world_model does not support compile_model")
