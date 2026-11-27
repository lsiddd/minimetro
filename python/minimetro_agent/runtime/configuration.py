"""Resolve CLI/API overrides against one committed configuration."""

from dataclasses import asdict

from minimetro_agent.learning.config import TrainConfig


def resolve_config(overrides=None, *, resume=None, continuous_default=False):
    from minimetro_agent.learning.world_config import WorldTrainConfig

    overrides = overrides or {}
    previous = {}
    if resume:
        from minimetro_agent.artifacts.checkpoints import CheckpointStore

        payload, _ = CheckpointStore(resume).read()
        previous = payload["train_config"].copy()
        # Older checkpoints stored an unused truncation length for recurrent prefixes.
        previous.pop("burn_in", None)
    algorithm = overrides.get("algorithm", previous.get("algorithm", "recurrent_ppo"))
    if algorithm not in {"recurrent_ppo", "world_model"}:
        raise ValueError("unknown training algorithm")
    config_type = WorldTrainConfig if algorithm == "world_model" else TrainConfig
    values = {**asdict(config_type()), **previous}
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
    return config_type(**values)
