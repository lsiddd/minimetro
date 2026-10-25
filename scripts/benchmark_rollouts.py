#!/usr/bin/env python3
"""Compare bounded owner counts with identical simulation and scenario workloads."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
# An explicit PYTHONPATH may point to a preserved baseline checkout.
sys.path.append(str(PROJECT / "python"))

from minimetro_agent.contracts import plan
from minimetro_agent.episodes import play_batch
from minimetro_agent import native as native_backend
from minimetro_agent.policies import HeuristicPolicy

ParallelBatch = native_backend.ParallelBatch


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def signature(observations):
    return hashlib.sha256(json.dumps(observations, sort_keys=True).encode()).hexdigest()


def collect(workers, seeds, ticks, *, agent="heuristic", legacy_model=False):
    if agent == "policy":
        import torch
        from minimetro_agent.model import ModelConfig, NeuralPolicy, ObjectPolicyValue
        torch.set_num_threads(1)
        torch.manual_seed(0)
        parameters = {"architecture_version": 1} if legacy_model and "architecture_version" in ModelConfig.__dataclass_fields__ else {}
        model = ObjectPolicyValue(ModelConfig(**parameters))
        policies = [NeuralPolicy(model, seed=seed) for seed in seeds]
    else:
        policies = [HeuristicPolicy() for _ in seeds]
    started = time.perf_counter()
    engine = ParallelBatch(seeds, workers=workers)
    try:
        construction = time.perf_counter() - started
        started = time.perf_counter()
        metrics, traces, _ = play_batch(policies, seeds=seeds,
                                         max_ticks=ticks, engine=engine)
        duration = time.perf_counter() - started
        states = engine.observe()
    finally:
        engine.close()
    advanced = sum(metric["ticks"] for metric in metrics)
    return {"workload": "collection", "workers": min(workers, len(seeds)),
            "construction_seconds": construction, "wall_seconds": duration,
            "actual_ticks": advanced, "ticks_per_second": advanced / duration,
            "scores": [metric["score"] for metric in metrics], "trajectory_sha256": signature(states)}, states[0]


def scenarios(workers, observation, seeds, ticks):
    pool = native_backend.ScenarioPool(workers=workers)
    try:
        started = time.perf_counter()
        engine = pool(observation, seeds)
        construction = time.perf_counter() - started
        started = time.perf_counter()
        # Reconstruct a second time to measure owner reuse separately from spawn.
        engine = pool(observation, seeds)
        replacement = time.perf_counter() - started
        started = time.perf_counter()
        result = engine.step([plan()] * len(seeds), ticks)
        duration = time.perf_counter() - started
        advanced = sum(result["executed_ticks"])
        return {"workload": "scenarios", "workers": min(workers, len(seeds)),
                "construction_seconds": construction, "replacement_seconds": replacement,
                "wall_seconds": duration, "actual_ticks": advanced,
                "ticks_per_second": advanced / duration,
                "trajectory_sha256": signature(result["observations"])}
    finally:
        pool.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", default="1,2,4,8")
    parser.add_argument("--agent", choices=("heuristic", "policy"), default="heuristic")
    parser.add_argument("--legacy-model", action="store_true", help="use architecture v1 for an equivalent-policy A/B run")
    parser.add_argument("--skip-scenarios", action="store_true", help="collect only; also supports a baseline predating ScenarioPool")
    parser.add_argument("--environments", type=positive, default=8)
    parser.add_argument("--max-ticks", type=positive, default=1200)
    parser.add_argument("--scenario-count", type=positive, default=16)
    parser.add_argument("--scenario-ticks", type=positive, default=720)
    parser.add_argument("--repeats", type=positive, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    worker_counts = [positive(value) for value in args.workers.split(",")]
    seeds = list(range(42, 42 + args.environments))
    collect(1, seeds[:1], min(120, args.max_ticks), agent=args.agent, legacy_model=args.legacy_model)
    rows, hashes = [], {}
    for repeat in range(args.repeats):
        order = worker_counts if repeat % 2 == 0 else list(reversed(worker_counts))
        for workers in order:
            row, observation = collect(workers, seeds, args.max_ticks, agent=args.agent, legacy_model=args.legacy_model)
            measured = [row]
            if not args.skip_scenarios:
                measured.append(scenarios(workers, observation, list(range(9001, 9001 + args.scenario_count)), args.scenario_ticks))
            for result in measured:
                result["repeat"] = repeat
                expected = hashes.setdefault(result["workload"], result["trajectory_sha256"])
                if result["trajectory_sha256"] != expected:
                    raise RuntimeError("owner partition changed the simulated trajectory")
                rows.append(result)
                print(json.dumps(result), flush=True)
    summary = [{"workload": workload, "workers": workers,
                "median_ticks_per_second": statistics.median(row["ticks_per_second"] for row in rows
                    if row["workers"] == workers and row["workload"] == workload)}
               for workload in ("collection", "scenarios") for workers in sorted({row["workers"] for row in rows
                   if row["workload"] == workload})]
    report = {"schema_version": 1, "configuration": {key: str(value) if isinstance(value, Path) else value
               for key, value in vars(args).items()}, "cpu_affinity": sorted(os.sched_getaffinity(0))
               if hasattr(os, "sched_getaffinity") else None, "rows": rows, "summary": summary,
              "scope": "fixed_seeds_equal_work_bounded_cpu_owners_not_policy_playing_strength"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
