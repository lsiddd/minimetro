"""Load exactly one supported model and its frozen metadata."""

from dataclasses import asdict

import torch

from minimetro_agent.engine.native import RULES_VERSION

from .config import ModelConfig as ModelConfig
from .network import PlanPolicyValue
from .session import NeuralPolicy

CHECKPOINT_SCHEMA = 2


def model_payload(model):
    return {
        "rules_version": RULES_VERSION,
        "model_config": asdict(model.config),
        "model_state": model.state_dict(),
    }


def build_model(config):
    if config.architecture_version == 8:
        from .world_model import GraphWorldModel

        return GraphWorldModel(config)
    return PlanPolicyValue(config)


def model_config(value):
    if value.get("architecture_version") == 8:
        from .world_model import WorldModelConfig

        return WorldModelConfig(**value)
    return ModelConfig.from_checkpoint(value)


def training_model_config(config):
    if config.algorithm == "world_model":
        from .world_model import WorldModelConfig

        return WorldModelConfig(
            width=config.width,
            graph_layers=config.graph_layers,
            memory_width=config.memory_width,
            ensemble_size=config.ensemble_size,
        )
    return ModelConfig(width=config.width, graph_layers=config.graph_layers)


def policy_for_model(model, *, seed=0, exploration=0.0, retain_inputs=False):
    return NeuralPolicy(model, seed=seed, exploration=exploration, retain_inputs=retain_inputs)


def load_policy(checkpoint, *, seed=0):
    from pathlib import Path

    from minimetro_agent.artifacts.checkpoints import CheckpointStore

    payload = (
        CheckpointStore(checkpoint).read()[0]
        if isinstance(checkpoint, (str, Path)) and Path(checkpoint).is_dir()
        else torch.load(checkpoint, map_location="cpu", weights_only=True)
    )
    if payload.get("schema_version") != CHECKPOINT_SCHEMA or "model_state" not in payload:
        raise ValueError("unsupported policy checkpoint; use the archived runtime for schema 1")
    if payload.get("rules_version", 1) != RULES_VERSION:
        payload["value_calibration"] = {
            "validated": False,
            "reason": "different_simulation_rules",
            "trained_rules_version": payload.get("rules_version", 1),
        }
    model = build_model(model_config(payload["model_config"]))
    model.load_state_dict(payload["model_state"])
    model.eval()
    return policy_for_model(model, seed=seed), payload
