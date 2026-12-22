"""Portable recovery state, separate from public inference checkpoints."""

import hashlib
import random
from pathlib import Path

import numpy as np
import torch

from minimetro_agent.artifacts.atomic import atomic_bytes, atomic_writer

FORMAT = "london_ppo_training_v1"
SEARCH_FORMAT = "london_self_play_v1"
RUN_ARGUMENTS = {"output", "resume", "live", "save_training_state", "load", "eval"}


def training_settings(config):
    return {name: value for name, value in vars(config).items() if name not in RUN_ARGUMENTS}


def read_training_state(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or state.get("format") not in (FORMAT, SEARCH_FORMAT):
        raise ValueError("expected a London training.pt written with --save-training-state")
    if state["settings"].get("search") and state["format"] != SEARCH_FORMAT:
        raise ValueError(
            "legacy search state has no replay or averaged weights. Use --load with the policy checkpoint"
        )
    return state, digest


def check_resume_settings(config, state):
    settings = training_settings(config)
    budget = "decisions" if state["settings"].get("decisions") is not None else "iterations"
    changes = sorted(
        name for name in settings if name != budget and settings[name] != state["settings"][name]
    )
    if changes:
        raise ValueError(f"resume changes training settings: {', '.join(changes)}")
    if budget == "decisions":
        if settings[budget] <= state["main_decisions"]:
            raise ValueError("--decisions must exceed the saved main decision count")
    elif settings["iterations"] <= state["policy"]["iteration"]:
        raise ValueError("--iterations must exceed the saved update number")


def write_training_state(
    directory,
    config,
    policy,
    optimizer,
    rng,
    best,
    root_cursor,
    runtime,
    *,
    main_decisions=0,
    branch_decisions=0,
    search_totals=None,
    replay=None,
    average=None,
):
    device = getattr(config, "encoder_device", None) or ("mps" if config.ppo_mps_encoder else "cpu")
    state = dict(
        format=SEARCH_FORMAT if average is not None else FORMAT,
        average=average,
        replay=replay,
        settings=training_settings(config),
        policy=policy,
        optimizer=optimizer.state_dict(),
        numpy_rng=rng.bit_generator.state,
        python_rng=random.getstate(),
        torch_rng=torch.get_rng_state(),
        mps_rng=torch.mps.get_rng_state() if device == "mps" else None,
        cuda_rng=torch.cuda.get_rng_state() if device == "cuda" else None,
        best_mean=best,
        best_policy=(directory / "best.pt").read_bytes(),
        root_cursor=root_cursor,
        main_decisions=main_decisions,
        branch_decisions=branch_decisions,
        search_totals=dict(search_totals or {}),
        runtime=runtime,
    )
    with atomic_writer(directory / "training.pt", replace=True) as stream:
        torch.save(state, stream)


def restore_training_state(directory, state, optimizer, rng):
    optimizer.load_state_dict(state["optimizer"])
    rng.bit_generator.state = state["numpy_rng"]
    random.setstate(state["python_rng"])
    torch.set_rng_state(state["torch_rng"])
    if state.get("mps_rng") is not None:
        torch.mps.set_rng_state(state["mps_rng"])
    if state.get("cuda_rng") is not None:
        torch.cuda.set_rng_state(state["cuda_rng"])
    atomic_bytes(Path(directory) / "best.pt", state["best_policy"], replace=False)


def runtime_versions(protocol):
    return dict(
        rules=protocol["rules"],
        binding_sha256=protocol["binding_sha256"],
        torch=str(protocol["torch"]),
        numpy=str(np.__version__),
    )
