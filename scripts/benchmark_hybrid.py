#!/usr/bin/env python3
"""Measure v4 with identical frozen trajectories, weights and learning budgets.

An explicit PYTHONPATH can select a preserved baseline package. Prepare once,
then measure both implementations against that fixture. Files stay outside runs.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict
import cProfile
import hashlib
import json
from pathlib import Path
import pstats
import random
import resource
import statistics
import sys
import tempfile
import time

sys.path.append(str(Path(__file__).resolve().parents[1] / "python"))

import torch

from minimetro_agent.contracts import Decision
from minimetro_agent.episodes import play_batch
from minimetro_agent.hybrid import fit_hybrid
from minimetro_agent.model import ModelConfig, NeuralPolicy, build_model
from minimetro_agent.replay import DiverseReplay
from minimetro_agent.training import TrainConfig, calibrate_value


def reset_rng():
    random.seed(71)
    torch.manual_seed(71)


def collect(model, args):
    policies = [NeuralPolicy(model, seed=71 + i, exploration=.05) for i in range(args.environments)]
    metrics, traces, engine = play_batch(policies, seeds=list(range(71, 71 + args.environments)),
                                        max_ticks=args.max_ticks, simulation_workers=args.simulation_workers)
    engine.close()
    return metrics, traces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--environments", type=int, default=4)
    parser.add_argument("--max-ticks", type=int, default=7200)
    parser.add_argument("--simulation-workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--profile-collection", action="store_true")
    parser.add_argument("--collection", action="store_true")
    parser.add_argument("--validation", action="store_true")
    parser.add_argument("--teacher", action="store_true")
    parser.add_argument("--skip-learner", action="store_true")
    parser.add_argument("--state-output", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.samples, args.environments, args.max_ticks, args.simulation_workers, args.threads) < 1:
        parser.error("budgets must be positive")
    torch.set_num_threads(args.threads)
    reset_rng()
    if args.prepare:
        if args.fixture.exists():
            parser.error("fixture already exists; use it without --prepare")
        config = ModelConfig(width=128, graph_layers=4, architecture_version=4)
        model = build_model(config).eval()
        started = time.perf_counter()
        metrics, traces = collect(model, args)
        fixture = {"model_config": asdict(config), "state": model.state_dict(),
                   "metrics": metrics, "traces": traces,
                   "collection_seconds": time.perf_counter() - started}
        args.fixture.parent.mkdir(parents=True, exist_ok=True)
        torch.save(fixture, args.fixture)
    with torch.serialization.safe_globals([Decision]):
        fixture = torch.load(args.fixture, weights_only=True)
    config = TrainConfig(algorithm="hybrid", width=128, graph_layers=4, learning_rate=.0002,
                         ppo_epochs=2, sequence_length=64, minibatch_size=128,
                         auxiliary_updates=2, auxiliary_batch_size=16,
                         workers=args.environments, simulation_workers=args.simulation_workers,
                         max_ticks=args.max_ticks, validation_mode="both", validation_episodes=args.environments)
    measurements = []
    for repeat in range(args.samples):
        reset_rng()
        model = build_model(ModelConfig(**fixture["model_config"])).eval()
        model.load_state_dict(fixture["state"])
        row = {"repeat": repeat}
        if args.collection:
            collection_profile = cProfile.Profile() if args.profile_collection else None
            if collection_profile:
                collection_profile.enable()
            started = time.perf_counter()
            metrics, traces = collect(model, args)
            row["collection_seconds"] = time.perf_counter() - started
            row["collection_timing"] = metrics[0].get("collection_timing")
            if collection_profile:
                collection_profile.disable()
                args.output.parent.mkdir(parents=True, exist_ok=True)
                with args.output.with_suffix(f".collection-profile-{repeat}.txt").open("w") as file:
                    pstats.Stats(collection_profile, stream=file).sort_stats("cumtime").print_stats(50)
            row["collection_signature"] = hashlib.sha256(json.dumps([
                {"scores": [m["score"] for m in metrics]},
                [[item["decision"].plan for item in trace] for trace in traces]
            ], sort_keys=True).encode()).hexdigest()
        if args.validation:
            started = time.perf_counter()
            validation = calibrate_value(model, config)
            row["validation_seconds"] = time.perf_counter() - started
            row["validation_scores"] = {"deterministic": validation["scores"],
                                         "stochastic": validation["stochastic"]["scores"]}
        if args.teacher:
            from minimetro_agent.counterfactual import CounterfactualTeacher, PredictionCalibration, TeacherBudget
            trace = fixture["traces"][0]
            root = trace[min(50, len(trace) - 1)]
            teacher = CounterfactualTeacher(model, calibration=PredictionCalibration(), budget=TeacherBudget(18000),
                                            seed=71, workers=args.simulation_workers, candidates=4, particles=2)
            started = time.perf_counter()
            try:
                label = teacher.compare(root["observation"], deepcopy(root["decision"]))
                row["teacher_seconds"] = time.perf_counter() - started
                row["teacher_ticks"] = teacher.budget.spent
                row["teacher_returns"] = label["returns"] if label else None
            finally:
                teacher.close()
        if args.skip_learner:
            measurements.append(row)
            print(json.dumps(row), flush=True)
            continue
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
        with tempfile.TemporaryDirectory(prefix="minimetro-benchmark-") as directory:
            replay = DiverseReplay(directory, seed=71)
            for trace, metric in zip(fixture["traces"], fixture["metrics"]):
                replay.add(trace, metric, policy_version=0)
            reset_rng()
            profiler = cProfile.Profile() if args.profile else None
            if profiler:
                profiler.enable()
            started = time.perf_counter()
            update = fit_hybrid(model, optimizer, fixture["traces"], fixture["metrics"], config, replay)
            row["learner_seconds"] = time.perf_counter() - started
            if profiler:
                profiler.disable()
                args.output.parent.mkdir(parents=True, exist_ok=True)
                with args.output.with_suffix(f".profile-{repeat}.txt").open("w") as file:
                    pstats.Stats(profiler, stream=file).sort_stats("cumtime").print_stats(50)
            row["update"] = update
            if args.state_output:
                args.state_output.parent.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), args.state_output)
            measurements.append(row)
            print(json.dumps(row), flush=True)
    report = {"scope": "v4 frozen-work learner; optional collection, validation and fixed-budget public teacher",
              "fixture_sha256": hashlib.sha256(args.fixture.read_bytes()).hexdigest(),
              "decisions": sum(len(trace) for trace in fixture["traces"]),
              "torch": str(torch.__version__), "threads": args.threads,
              "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
              "model_config": fixture["model_config"], "train_config": asdict(config),
              "measurements": measurements,
              "median_learner_seconds": statistics.median(row["learner_seconds"] for row in measurements)
              if not args.skip_learner else None}
    package = Path(sys.modules[build_model.__module__].__file__).parent
    digest = hashlib.sha256()
    for path in sorted(package.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    report["python_package_sha256"] = digest.hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
