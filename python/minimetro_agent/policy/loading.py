"""Construct the model and episode policy declared by each checkpoint."""

import hashlib
import io
import math
from dataclasses import asdict
from pathlib import Path

import torch

from minimetro_agent.engine.native import RULES_VERSION

from .afterstate import AfterstateConfig, AfterstateModel, AfterstatePolicy
from .config import ModelConfig as ModelConfig
from .dispatch import DISPATCH_WIDTHS, DispatchConfig, DispatchModel, DispatchPolicy
from .linear import LinearConfig, LinearPlanModel, LinearPlanPolicy
from .london_attention import LondonAttention
from .london_search import SearchConfig
from .london_session import LondonAttentionConfig, LondonAttentionSession
from .network import PlanPolicyValue
from .session import NeuralPolicy

CHECKPOINT_SCHEMA = 2


def model_payload(model):
    return {
        "rules_version": RULES_VERSION,
        "model_config": (
            {"architecture_version": 15, **model.config}
            if isinstance(model, LondonAttention)
            else asdict(model.config)
        ),
        "model_state": model.state_dict(),
    }


def build_model(config):
    if isinstance(config, LondonAttentionConfig):
        return config.model()
    if isinstance(config, DispatchConfig):
        return DispatchModel(config)
    if isinstance(config, AfterstateConfig):
        return AfterstateModel(config)
    if isinstance(config, LinearConfig):
        return LinearPlanModel(config)
    if config.architecture_version == 8:
        from .world_model import GraphWorldModel

        return GraphWorldModel(config)
    return PlanPolicyValue(config)


def model_config(value):
    if value.get("architecture_version") == 15:
        # Original spatial checkpoints predate explicit controls.
        return LondonAttentionConfig(
            **{"controls": False, "control_version": 1, "width": 64, "depth": 2, **value}
        )
    if value.get("architecture_version") in DISPATCH_WIDTHS:
        return DispatchConfig(**value)
    if value.get("architecture_version") == 10:
        return AfterstateConfig(**value)
    if value.get("architecture_version") == 9:
        return LinearConfig(**value)
    if value.get("architecture_version") == 8:
        from .world_model import WorldModelConfig

        return WorldModelConfig(**value)
    return ModelConfig.from_checkpoint(value)


def training_model_config(config):
    if config.algorithm == "dispatch":
        version = 12 if config.queue_urgency else 11
        if config.adaptive_dispatch:
            version = 13
        if config.rail_placement:
            version = 14
        return DispatchConfig(
            architecture_version=version, occupied_tunnels=config.occupied_tunnels
        )
    if config.algorithm == "afterstate":
        return AfterstateConfig(
            catalog_limit=config.catalog_limit,
            verify_occupied_tracks=config.verify_occupied_tracks,
            occupancy_shortlist=config.occupancy_shortlist,
        )
    if config.algorithm == "cem":
        return LinearConfig(catalog_limit=config.catalog_limit, route_context=config.route_context)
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
    if isinstance(model, LondonAttention):
        return LondonAttentionSession(model)
    if isinstance(model, DispatchModel):
        return DispatchPolicy(model)
    if isinstance(model, AfterstateModel):
        return AfterstatePolicy(model)
    if isinstance(model, LinearPlanModel):
        return LinearPlanPolicy(model)
    return NeuralPolicy(model, seed=seed, exploration=exploration, retain_inputs=retain_inputs)


def load_policy(checkpoint, *, seed=0):
    from minimetro_agent.artifacts.checkpoints import checkpoint_reference

    reference = checkpoint_reference(checkpoint) if isinstance(checkpoint, (str, Path)) else None
    if reference:
        store, best = reference
        payload, _ = store.read(best=best)
    else:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload.get("architecture") == "london_attention_v1" and "schema_version" not in payload:
        payload = {
            "schema_version": CHECKPOINT_SCHEMA,
            "rules_version": payload["rules"],
            "model_config": {"architecture_version": 15, **payload["config"]},
            "model_state": payload["model"],
            "train_config": {"city": "London", "decision_ticks": payload["interval"]},
            "training_update": payload["iteration"],
            "evaluation_policy": {
                "temperature": payload.get(
                    "evaluation_temperature", LondonAttention.evaluation_temperature
                ),
                "rng": payload.get("evaluation_rng", LondonAttention.evaluation_rng),
                "search": payload.get("evaluation_search"),
            },
        }
    if payload.get("schema_version") != CHECKPOINT_SCHEMA or "model_state" not in payload:
        raise ValueError(f"policy checkpoint requires schema {CHECKPOINT_SCHEMA} and model weights")
    if payload.get("rules_version") != RULES_VERSION:
        raise ValueError(f"policy checkpoint requires simulation rules {RULES_VERSION}")
    model = build_model(model_config(payload["model_config"]))
    model.load_state_dict(payload["model_state"])
    model.eval()
    if isinstance(model, LondonAttention):
        ev = payload.get("evaluation_policy", {})
        if not isinstance(ev, dict):
            raise ValueError("invalid evaluation policy")
        temp = ev.get("temperature", model.evaluation_temperature)
        prng = ev.get("rng", model.evaluation_rng)
        if (
            type(temp) not in (float, int)
            or not math.isfinite(temp)
            or temp < 0
            or type(prng) is not int
            or not 0 <= prng < 2**64
        ):
            raise ValueError("invalid evaluation sampling configuration")
        model.evaluation_temperature = float(temp)
        model.evaluation_rng = prng
        search = ev.get("search")
        if search is not None:
            if model.config.get("control_version") != 2 or not isinstance(search, dict):
                raise ValueError("public search requires London graph controls and a configuration")
            try:
                setattr(model, "evaluation_search", SearchConfig(**search))
            except TypeError as exc:
                raise ValueError("invalid public search configuration") from exc
    policy = policy_for_model(model, seed=seed)
    # A duration in the action catalog counts policy intervals, even when a
    # desktop host polls more frequently. Model-only exports retain 60 ticks.
    interval = payload.get("train_config", {}).get("decision_ticks", policy.decision_ticks)
    if type(interval) is not int or interval < 1:
        raise ValueError("checkpoint decision_ticks must be a positive integer")
    policy.reset_for_interval(interval)
    return policy, payload


def export_policy(source, destination):
    """Publish a standalone inference checkpoint with its evaluation conditions."""
    from minimetro_agent.artifacts.atomic import atomic_bytes
    from minimetro_agent.artifacts.checkpoints import checkpoint_bytes

    raw = checkpoint_bytes(source)
    policy, payload = load_policy(io.BytesIO(raw))
    exported = {
        "schema_version": CHECKPOINT_SCHEMA,
        **model_payload(policy.model),
        "train_config": {
            "city": payload.get("train_config", {}).get("city", "London"),
            "decision_ticks": policy.decision_ticks,
        },
        "source_checkpoint_sha256": hashlib.sha256(raw).hexdigest(),
    }
    for key in ("completed_episodes", "value_calibration", "evaluation_policy"):
        if key in payload:
            exported[key] = payload[key]
    buffer = io.BytesIO()
    torch.save(exported, buffer)
    atomic_bytes(destination, buffer.getvalue(), replace=False)
    return Path(destination)
