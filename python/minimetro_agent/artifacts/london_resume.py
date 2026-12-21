"""Portable PPO recovery state, separate from public inference checkpoints."""

import hashlib
import io
import random
from pathlib import Path

import numpy as np
import torch

from minimetro_agent.artifacts.atomic import atomic_bytes

FORMAT = "london_ppo_training_v1"
RUN_ARGUMENTS = {"output", "resume", "save_training_state", "load", "eval"}


def training_settings(config):
    return {name: value for name, value in vars(config).items() if name not in RUN_ARGUMENTS}


def read_training_state(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or state.get("format") != FORMAT:
        raise ValueError("expected a London PPO training.pt written with --save-training-state")
    return state, digest


def check_resume_settings(config, state):
    settings = training_settings(config)
    changes = sorted(
        name
        for name in settings
        if name != "iterations" and settings[name] != state["settings"][name]
    )
    if changes:
        raise ValueError(f"resume changes training settings: {', '.join(changes)}")
    if settings["iterations"] <= state["policy"]["iteration"]:
        raise ValueError("--iterations must exceed the saved update number")


def write_training_state(directory, config, policy, optimizer, rng, best, root_cursor, runtime):
    state = dict(
        format=FORMAT,
        settings=training_settings(config),
        policy=policy,
        optimizer=optimizer.state_dict(),
        numpy_rng=rng.bit_generator.state,
        python_rng=random.getstate(),
        torch_rng=torch.get_rng_state(),
        mps_rng=torch.mps.get_rng_state() if config.ppo_mps_encoder else None,
        best_mean=best,
        best_policy=(directory / "best.pt").read_bytes(),
        root_cursor=root_cursor,
        runtime=runtime,
    )
    data = io.BytesIO()
    torch.save(state, data)
    atomic_bytes(directory / "training.pt", data.getvalue(), replace=True)


def restore_training_state(directory, state, optimizer, rng):
    optimizer.load_state_dict(state["optimizer"])
    rng.bit_generator.state = state["numpy_rng"]
    random.setstate(state["python_rng"])
    torch.set_rng_state(state["torch_rng"])
    if state.get("mps_rng") is not None:
        torch.mps.set_rng_state(state["mps_rng"])
    atomic_bytes(Path(directory) / "best.pt", state["best_policy"], replace=False)


def runtime_versions(protocol):
    return dict(
        rules=protocol["rules"],
        binding_sha256=protocol["binding_sha256"],
        torch=str(protocol["torch"]),
        numpy=str(np.__version__),
    )
