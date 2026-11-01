"""Resolve CLI/API overrides against one committed configuration."""

from dataclasses import asdict

from minimetro_agent.learning.config import TrainConfig


def resolve_config(overrides=None, *, resume=None, continuous_default=False):
    values = asdict(TrainConfig())
    if resume:
        from minimetro_agent.artifacts.checkpoints import CheckpointStore

        payload, _ = CheckpointStore(resume).read()
        values = payload["train_config"].copy()
    overrides = overrides or {}
    unknown = overrides.keys() - values.keys()
    if unknown:
        raise ValueError(f"unsupported configuration fields: {sorted(unknown)}")
    values.update(overrides)
    if "training_tick_budget" in overrides:
        values["forever"] = False
    elif "episodes" in overrides:
        values.update(training_tick_budget=None, forever=False)
    elif "forever" in overrides:
        values["training_tick_budget"] = None
    elif continuous_default and values["training_tick_budget"] is None:
        values["forever"] = True
    return TrainConfig(**values)
