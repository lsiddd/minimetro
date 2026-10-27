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
from minimetro_agent.native import native_module
from minimetro_agent.training import TrainConfig, train


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def model_state_sha256(state):
    """Hash tensor contents without checkpoint serialization metadata."""
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def validation_scores(validations):
    """Keep per-seed scores for every validation mode and training boundary."""
    results = []
    for validation in validations:
        for calibration in (validation, validation.get("stochastic")):
            if calibration is not None:
                results.append({"episode": validation["episode"],
                                **{key: calibration[key] for key in
                                   ("deterministic", "seeds", "scores", "mean_score", "score_std")}})
    return results


def sample_state_path(path, repeat, samples):
    if path is None or samples == 1:
        return path
    return path.with_stem(f"{path.stem}-{repeat}")


def runtime_identity():
    """Identify the imported package and binding, including preserved baselines."""
    package = Path(sys.modules[train.__module__].__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(package.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    native_path = Path(native_module().__file__).resolve()
    return {"python_package_path": str(package), "python_package_sha256": digest.hexdigest(),
            "native_module_path": str(native_path),
            "native_module_sha256": hashlib.sha256(native_path.read_bytes()).hexdigest(),
            "torch": str(torch.__version__)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--fixture", type=Path)
    source_group.add_argument("--checkpoint", type=Path,
                              help="Start fresh optimizer/RNG from copied checkpoint weights")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--state-output", type=Path,
                        help="Save final model tensors; multiple samples add a repeat suffix")
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--environments", type=int, default=4)
    parser.add_argument("--max-ticks", type=int, default=7200)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--simulation-workers", type=int, default=4)
    parser.add_argument("--catalog-workers", type=int, default=1)
    parser.add_argument("--scenario-workers", type=int,
                        help="Teacher scenario owners; defaults to --simulation-workers")
    parser.add_argument("--teacher-ticks", type=int, default=18000)
    parser.add_argument("--validation-every", type=int,
                        help="Validation interval in episodes; defaults to --environments, 0 disables it")
    parser.add_argument("--validation-episodes", type=int, default=2)
    parser.add_argument("--validation-mode", choices=("deterministic", "stochastic", "both"), default="both")
    parser.add_argument("--compile-model", action="store_true")
    parser.add_argument("--lazy-inference", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if min(args.samples, args.episodes, args.environments, args.max_ticks, args.threads,
           args.simulation_workers, args.teacher_ticks, args.validation_episodes) < 1:
        parser.error("budgets must be positive")
    if args.catalog_workers < 1:
        parser.error("catalog workers must be positive")
    if args.validation_every is not None and args.validation_every < 0:
        parser.error("--validation-every must be nonnegative")
    if args.scenario_workers is not None and args.scenario_workers < 1:
        parser.error("--scenario-workers must be positive")
    source = args.fixture or args.checkpoint
    source_kind = "fixture" if args.fixture else "checkpoint"
    state_outputs = [sample_state_path(args.state_output, repeat, args.samples) for repeat in range(args.samples)]
    output_paths = [args.output, *(path for path in state_outputs if path is not None)]
    if any(path.resolve() == source.resolve() for path in output_paths):
        parser.error("benchmark outputs must not overwrite the input weights")
    if len({path.resolve() for path in output_paths}) != len(output_paths):
        parser.error("benchmark reports and model states need distinct output paths")
    with torch.serialization.safe_globals([Decision]):
        initial_payload = torch.load(source, map_location="cpu", weights_only=True)
    initial_state = initial_payload["state"] if args.fixture else initial_payload["model_state"]
    model_config = initial_payload["model_config"]
    measurements = []
    execution = {name: value for name, value in (("catalog_workers", args.catalog_workers),
                                                ("lazy_inference", args.lazy_inference))
                 if name in TrainConfig.__dataclass_fields__}
    if "catalog_workers" not in execution and args.catalog_workers != 1:
        parser.error("this preserved package does not support parallel catalogs")
    config = TrainConfig(algorithm="hybrid", episodes=args.episodes, seed=71,
                         width=model_config["width"], graph_layers=model_config["graph_layers"],
                         learning_rate=.0002, ppo_epochs=2, sequence_length=64, minibatch_size=128,
                         auxiliary_updates=2, auxiliary_batch_size=16, workers=args.environments,
                         simulation_workers=args.simulation_workers,
                         scenario_workers=args.simulation_workers if args.scenario_workers is None else args.scenario_workers,
                         threads=args.threads, max_ticks=args.max_ticks, search=True, warmup_episodes=0,
                         teacher_budget_ticks=args.teacher_ticks, teacher_candidates=4, teacher_particles=2,
                         reanalysis_roots=1,
                         validation_every=args.environments if args.validation_every is None else args.validation_every,
                         validation_episodes=args.validation_episodes, validation_mode=args.validation_mode,
                         **execution)
    if args.compile_model:
        config.compile_model = True
    for repeat in range(args.samples):
        with tempfile.TemporaryDirectory(prefix="minimetro-cycle-") as directory:
            root = Path(directory)
            initial = root / "initial.pt"
            torch.save({"schema_version": 1, "model_config": model_config,
                        "model_state": initial_state, "completed_episodes": 0}, initial)
            config.initial_checkpoint = str(initial)
            started_at = time.time()
            started = time.perf_counter()
            train(config, directory=root / "run")
            wall = time.perf_counter() - started
            ended_at = time.time()
            phases = records(root / "run/performance.jsonl")
            learning = records(root / "run/learning.jsonl")
            validation_path = root / "run/validation.jsonl"
            validations = records(validation_path) if validation_path.exists() else []
            checkpoint = torch.load(root / "run/checkpoint.pt", weights_only=True)
            trajectories = [[{key: row[key] for key in ("tick", "plan", "outcomes", "executed_ticks")}
                             for row in records(path) if row["type"] == "decision"]
                            for path in sorted((root / "run/episodes").glob("*.jsonl"))]
            environment_ticks = sum(item["environment_ticks"] for item in phases)
            row = {"repeat": repeat, "started_at_unix": started_at, "ended_at_unix": ended_at,
                   "wall_seconds": wall, "environment_ticks": environment_ticks,
                   "simulation_ticks_per_second": environment_ticks / wall,
                   "episodes_per_hour": 3600 * checkpoint["completed_episodes"] / wall,
                   "completed_episodes": checkpoint["completed_episodes"],
                   "scores": [item["score"] for item in learning],
                   "validation_scores": validation_scores(validations),
                   "optimizer_steps": sum(item["optimizer_steps"] for item in learning),
                   "trajectory_sha256": hashlib.sha256(json.dumps(trajectories, sort_keys=True).encode()).hexdigest(),
                   "model_state_sha256": model_state_sha256(checkpoint["model_state"]),
                   "teacher_ticks": sum(item.get("counterfactual_ticks", 0) for item in learning[::args.environments]),
                   "collection_timing": {key: sum(item.get("collection_timing", {}).get(key, 0) for item in phases)
                                         for key in ("policy_seconds", "teacher_seconds", "simulation_seconds", "record_seconds")},
                   "phases": {key: sum(item[key] for item in phases) for key in
                              ("collection_seconds", "learner_seconds", "reanalysis_seconds", "validation_seconds",
                               "replay_write_seconds", "checkpoint_seconds", "batch_seconds")}}
            if args.state_output:
                state_output = state_outputs[repeat]
                state_output.parent.mkdir(parents=True, exist_ok=True)
                torch.save(checkpoint["model_state"], state_output)
                row["state_output"] = str(state_output.resolve())
            measurements.append(row)
            print(json.dumps(row), flush=True)
    report = {"scope": "complete fresh hybrid train: teacher, reanalysis, replay, learner, validation, checkpoints",
              "throughput_scope": "training ticks and episodes per complete train wall time, including enabled overhead",
              **runtime_identity(),
              f"{source_kind}_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "train_config": {**asdict(config), "initial_checkpoint": f"identical {source_kind} weights"},
              "measurements": measurements, "median_wall_seconds": statistics.median(r["wall_seconds"] for r in measurements),
              "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
