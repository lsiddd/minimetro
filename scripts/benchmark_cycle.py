#!/usr/bin/env python3
"""Measure actual hybrid training, including teacher, replay, validation and saves.

Each sample starts from identical weights and RNG. PYTHONPATH may select an old
package and native binding. Temporary runs never touch an existing experiment.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import resource
import statistics
import sys
import tempfile
import time

sys.path.append(str(Path(__file__).resolve().parents[1] / "python"))

import torch
from minimetro_agent.contracts import Decision
from minimetro_agent.training import TrainConfig, train


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--environments", type=int, default=4)
    parser.add_argument("--max-ticks", type=int, default=7200)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--simulation-workers", type=int, default=4)
    parser.add_argument("--teacher-ticks", type=int, default=18000)
    parser.add_argument("--compile-model", action="store_true")
    args = parser.parse_args()
    if min(args.samples, args.episodes, args.environments, args.max_ticks, args.threads,
           args.simulation_workers, args.teacher_ticks) < 1:
        parser.error("budgets must be positive")
    with torch.serialization.safe_globals([Decision]):
        fixture = torch.load(args.fixture, weights_only=True)
    measurements = []
    config = TrainConfig(algorithm="hybrid", episodes=args.episodes, seed=71,
                         width=fixture["model_config"]["width"], graph_layers=fixture["model_config"]["graph_layers"],
                         learning_rate=.0002, ppo_epochs=2, sequence_length=64, minibatch_size=128,
                         auxiliary_updates=2, auxiliary_batch_size=16, workers=args.environments,
                         simulation_workers=args.simulation_workers, scenario_workers=args.simulation_workers,
                         threads=args.threads, max_ticks=args.max_ticks, search=True, warmup_episodes=0,
                         teacher_budget_ticks=args.teacher_ticks, teacher_candidates=4, teacher_particles=2,
                         reanalysis_roots=1, validation_every=args.environments, validation_episodes=2,
                         validation_mode="both")
    if args.compile_model:
        config.compile_model = True
    for repeat in range(args.samples):
        with tempfile.TemporaryDirectory(prefix="minimetro-cycle-") as directory:
            root = Path(directory)
            initial = root / "initial.pt"
            torch.save({"schema_version": 1, "model_config": fixture["model_config"],
                        "model_state": fixture["state"], "completed_episodes": 0}, initial)
            config.initial_checkpoint = str(initial)
            started = time.perf_counter()
            train(config, directory=root / "run")
            wall = time.perf_counter() - started
            phases = records(root / "run/performance.jsonl")
            learning = records(root / "run/learning.jsonl")
            checkpoint = torch.load(root / "run/checkpoint.pt", weights_only=True)
            trajectories = [[{key: row[key] for key in ("tick", "plan", "outcomes", "executed_ticks")}
                             for row in records(path) if row["type"] == "decision"]
                            for path in sorted((root / "run/episodes").glob("*.jsonl"))]
            row = {"repeat": repeat, "wall_seconds": wall,
                   "completed_episodes": checkpoint["completed_episodes"],
                   "scores": [item["score"] for item in learning],
                   "optimizer_steps": sum(item["optimizer_steps"] for item in learning),
                   "trajectory_sha256": hashlib.sha256(json.dumps(trajectories, sort_keys=True).encode()).hexdigest(),
                   "teacher_ticks": sum(item.get("counterfactual_ticks", 0) for item in learning[::args.environments]),
                   "phases": {key: sum(item[key] for item in phases) for key in
                              ("collection_seconds", "learner_seconds", "reanalysis_seconds", "validation_seconds",
                               "replay_write_seconds", "checkpoint_seconds", "batch_seconds")}}
            measurements.append(row)
            print(json.dumps(row), flush=True)
    report = {"scope": "complete fresh hybrid train: teacher, reanalysis, replay, learner, validation, checkpoints",
              "fixture_sha256": hashlib.sha256(args.fixture.read_bytes()).hexdigest(),
              "train_config": {**asdict(config), "initial_checkpoint": "identical fixture weights"},
              "measurements": measurements, "median_wall_seconds": statistics.median(r["wall_seconds"] for r in measurements),
              "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
