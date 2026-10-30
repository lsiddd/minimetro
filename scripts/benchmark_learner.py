#!/usr/bin/env python3
"""Capture a real resumed update and benchmark identical PPO/replay work."""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import resource
import shutil
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT / "python"))

import torch
from minimetro_agent.contracts import Decision
from minimetro_agent.hybrid import fit_hybrid
from minimetro_agent.model import ModelConfig, build_model
from minimetro_agent.replay import DiverseReplay
from minimetro_agent.training import TrainConfig


def state_hash(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        value = value.detach().cpu().contiguous()
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def capture(source, fixture):
    """Copy a run and stop immediately before its first complete learner update."""
    from minimetro_agent import hybrid
    from minimetro_agent.cli import resolve_training_config
    from minimetro_agent.training import train

    if fixture.exists():
        raise ValueError("refusing to overwrite a frozen learner fixture")
    initial = torch.load(source / "checkpoint.pt", map_location="cpu", weights_only=True)
    work = fixture.with_suffix(".capture")
    work.mkdir(parents=True, exist_ok=False)
    for name in ("manifest.json", "checkpoint.pt", "best.pt"):
        shutil.copy2(source / name, work / name)
    (work / "replay").mkdir()
    for entry in initial["replay_state"]["entries"]:
        shutil.copy2(source / "replay" / entry["file"], work / "replay" / entry["file"])
    config = resolve_training_config({"episodes": initial["completed_episodes"] + 16,
                                       "forever": False, "catalog_workers": 4,
                                       "lazy_inference": True, "compile_model": False}, resume=work)

    class Captured(BaseException):
        pass

    def save(model, optimizer, traces, metrics, config, replay, *, extra_teachers=()):
        replay_root = fixture.with_suffix(".replay")
        replay_root.mkdir(exist_ok=False)
        for entry in replay.entries:
            shutil.copy2(replay.directory / entry["file"], replay_root / entry["file"])
        torch.save({"model_config": asdict(model.config), "state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(), "traces": traces, "metrics": metrics,
                    "train_config": asdict(config), "torch_rng": torch.get_rng_state(),
                    "replay_state": replay.state_dict(), "extra_teachers": extra_teachers,
                    "replay_directory": str(replay_root.resolve())}, fixture)
        raise Captured()

    hybrid.fit_hybrid = save
    try:
        train(config, resume=work, allow_source_change=True)
    except Captured:
        print(json.dumps({"fixture": str(fixture), "initial_episodes": initial["completed_episodes"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--capture-resume", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--state-output", type=Path)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.capture_resume:
        capture(args.capture_resume.resolve(), args.fixture.resolve())
        return
    if not args.output:
        parser.error("--output is required when benchmarking")
    torch.set_num_threads(args.threads)
    with torch.serialization.safe_globals([Decision]):
        fixture = torch.load(args.fixture, map_location="cpu", weights_only=True)
    rows = []
    for repeat in range(args.samples):
        model = build_model(ModelConfig(**fixture["model_config"])).eval()
        model.load_state_dict(fixture["state"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=fixture["train_config"]["learning_rate"])
        optimizer.load_state_dict(deepcopy(fixture["optimizer_state"]))
        replay = DiverseReplay(fixture["replay_directory"], capacity=fixture["replay_state"]["capacity"])
        replay.load_state_dict(fixture["replay_state"])
        torch.set_rng_state(fixture["torch_rng"])
        started = time.perf_counter()
        update = fit_hybrid(model, optimizer, fixture["traces"], fixture["metrics"],
                            TrainConfig(**fixture["train_config"]), replay,
                            extra_teachers=fixture["extra_teachers"])
        wall = time.perf_counter() - started
        row = {"repeat": repeat, "learner_seconds": wall, "update": update,
               "model_state_sha256": state_hash(model.state_dict())}
        rows.append(row)
        if args.state_output:
            path = args.state_output.with_stem(f"{args.state_output.stem}-{repeat}")
            torch.save(model.state_dict(), path)
        print(json.dumps(row), flush=True)
        package = Path(sys.modules[build_model.__module__].__file__).parent
        digest = hashlib.sha256()
        for path in sorted(package.glob("*.py")):
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
        report = {"scope": "identical frozen resumed PPO/replay update; excludes collection and checkpoint I/O",
                  "fixture_sha256": hashlib.sha256(args.fixture.read_bytes()).hexdigest(),
                  "python_package_sha256": digest.hexdigest(), "torch": str(torch.__version__),
                  "threads": args.threads, "decisions": sum(map(len, fixture["traces"])),
                  "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                  "measurements": rows}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
