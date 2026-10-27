#!/usr/bin/env python3
"""Measure frozen-policy collection, including simulation and JSONL recording.

The environment/policy seed stream matches the first collection batch in
benchmark_cycle.py. PYTHONPATH may select a preserved package and native binding.
Each sample uses fresh policies, owners and a temporary recording directory.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import random
import resource
import statistics
import sys
import tempfile
import time

sys.path.append(str(Path(__file__).resolve().parents[1] / "python"))

import numpy as np
import torch

from benchmark_cycle import model_state_sha256, runtime_identity
from minimetro_agent.episodes import play_batch
from minimetro_agent.model import NeuralPolicy, load_policy
from minimetro_agent.runs import RunStore

MAX_ENVIRONMENTS = 256
INITIAL_EXPLORATION = 0.05
EXPLORATION_DECAY = 0.999
MINIMUM_EXPLORATION = 0.005


def collection_seeds(seed, episodes, exploration=None):
    """Match train's interleaved environment/policy draws and initial schedule."""
    rng = np.random.default_rng(seed)
    rows = []
    for episode in range(episodes):
        rows.append({"environment": int(rng.integers(1, 2**62)),
                     "policy": int(rng.integers(2**32)),
                     "exploration": max(MINIMUM_EXPLORATION,
                                        INITIAL_EXPLORATION * EXPLORATION_DECAY**episode)
                     if exploration is None else exploration})
    return rows


def trajectory_sha256(traces):
    """Hash the same public action/outcome fields as the complete-cycle runner."""
    rows = [[{"tick": item["observation"]["tick"], "plan": item["decision"].plan,
              "outcomes": item["outcomes"], "executed_ticks": item["executed_ticks"]}
             for item in trace] for trace in traces]
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--decision-ticks", type=int, default=60)
    parser.add_argument("--max-ticks", type=int, default=36000)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--simulation-workers", type=int, default=4)
    parser.add_argument("--catalog-workers", type=int, default=1)
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lazy-inference", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--exploration", type=float,
                        help="constant epsilon; by default match the initial training schedule")
    args = parser.parse_args(argv)
    if min(args.samples, args.episodes, args.decision_ticks, args.max_ticks, args.threads,
           args.simulation_workers, args.catalog_workers) < 1:
        parser.error("execution budgets must be positive")
    if args.episodes > MAX_ENVIRONMENTS:
        parser.error(f"at most {MAX_ENVIRONMENTS} episodes fit one native collection batch")
    if not 0 <= args.seed < 2**64:
        parser.error("--seed must be an unsigned 64-bit integer")
    if args.exploration is not None and (not math.isfinite(args.exploration)
                                         or not 0 <= args.exploration <= 1):
        parser.error("--exploration must be finite and between zero and one")
    if not args.checkpoint.is_file():
        parser.error("--checkpoint must name an existing file")
    if args.output.resolve() == args.checkpoint.resolve() \
            or (args.output.exists() and args.output.samefile(args.checkpoint)):
        parser.error("benchmark output must not overwrite the input checkpoint")
    return args


def measure_sample(args, checkpoint_bytes, seeds, repeat):
    """Exclude model loading and report analysis; include owner startup/closure."""
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    policy, _ = load_policy(io.BytesIO(checkpoint_bytes))
    model = policy.model
    lazy_supported = hasattr(model, "lazy_inference")
    if lazy_supported:
        model.lazy_inference = args.lazy_inference
    initial_state = model_state_sha256(model.state_dict())
    policies = [NeuralPolicy(model, seed=row["policy"], exploration=row["exploration"])
                for row in seeds]
    config = {key: value for key, value in vars(args).items() if key not in {"checkpoint", "output"}}
    with tempfile.TemporaryDirectory(prefix="minimetro-collection-") as directory:
        store = RunStore(Path(directory) / "run", kind="benchmark_collection", config=config)
        engine = None
        started_at = time.time()
        started = time.perf_counter()
        try:
            options = {"seeds": [row["environment"] for row in seeds],
                       "decision_ticks": args.decision_ticks, "max_ticks": args.max_ticks,
                       "simulation_workers": args.simulation_workers,
                       "deterministic": args.deterministic, "store": store}
            # Old preserved packages have the serial path without this keyword.
            if args.catalog_workers > 1:
                options["catalog_workers"] = args.catalog_workers
            metrics, traces, engine = play_batch(policies, **options)
        finally:
            if engine is not None:
                engine.close()
        wall = time.perf_counter() - started
        ended_at = time.time()
        final_state = model_state_sha256(model.state_dict())
        if final_state != initial_state:
            raise RuntimeError("frozen collection changed model parameters or buffers")
        ticks = sum(row["ticks"] for row in metrics)
        row = {"repeat": repeat, "started_at_unix": started_at, "ended_at_unix": ended_at,
               "wall_seconds": wall, "completed_episodes": len(metrics), "environment_ticks": ticks,
               "simulation_ticks_per_second": ticks / wall,
               "episodes_per_hour": len(metrics) * 3600 / wall,
               "scores_by_seed": [{key: metric[key] for key in
                                   ("seed", "score", "ticks", "terminal", "truncated", "decisions",
                                    "rejected_decisions")} for metric in metrics],
               "collection_timing": metrics[0].get("collection_timing"),
               "trajectory_sha256": trajectory_sha256(traces), "model_state_sha256": final_state,
               "lazy_inference_supported": lazy_supported,
               "lazy_inference_effective": lazy_supported and args.lazy_inference,
               "recorded_bytes": sum(path.stat().st_size for path in (store.path / "episodes").glob("*.jsonl"))}
        store.finish(completed_episodes=len(metrics))
    return row


def main(argv=None):
    args = parse_args(argv)
    # One read freezes a best.pt that another process may replace atomically.
    checkpoint_bytes = args.checkpoint.read_bytes()
    seeds = collection_seeds(args.seed, args.episodes, args.exploration)
    identity = runtime_identity()
    measurements = []
    for repeat in range(args.samples):
        row = measure_sample(args, checkpoint_bytes, seeds, repeat)
        measurements.append(row)
        print(json.dumps(row), flush=True)
    if runtime_identity() != identity:
        raise RuntimeError("package or native binding changed during collection measurements")
    report = {"scope": "frozen collection only: inference, simulation and JSONL recording",
              "timing_scope": "fresh owner startup through owner closure; model loading and report analysis excluded",
              **identity, "checkpoint": str(args.checkpoint.resolve()),
              "checkpoint_sha256": hashlib.sha256(checkpoint_bytes).hexdigest(),
              "config": {key: value for key, value in vars(args).items() if key not in {"checkpoint", "output"}},
              "seed_stream": seeds, "measurements": measurements,
              "medians": {key: statistics.median(row[key] for row in measurements) for key in
                          ("wall_seconds", "simulation_ticks_per_second", "episodes_per_hour")},
              "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
