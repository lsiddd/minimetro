"""Resolve CLI/API overrides against one committed configuration."""

from dataclasses import asdict

from minimetro_agent.learning.config import RunConfig, TrainConfig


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
    if previous and algorithm != previous.get("algorithm", "recurrent_ppo"):
        raise ValueError("resume config differs at algorithm; start a new run")
    config_type: type[RunConfig]
    if algorithm == "cem":
        from minimetro_agent.learning.cem import CemTrainConfig

        config_type = CemTrainConfig
    elif algorithm == "world_model":
        # Earlier world-model runs serialized inactive PPO optimizer settings.
        for key in (
            "ppo_epochs",
            "minibatch_size",
            "clip_ratio",
            "target_kl",
            "selected_group_likelihood",
        ):
            previous.pop(key, None)
        config_type = WorldTrainConfig
    elif algorithm == "recurrent_ppo":
        config_type = TrainConfig
    else:
        raise ValueError("unknown training algorithm")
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
