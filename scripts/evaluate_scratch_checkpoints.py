#!/usr/bin/env python3
"""Evaluate frozen scratch checkpoints on shared development scenarios.

Run with the desired frozen package on PYTHONPATH. This script never imports
heuristic policies, updates weights or reads the untouched final test seeds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from minimetro_agent.episodes import play_batch
from minimetro_agent.model import NeuralPolicy, load_policy
from minimetro_agent.native import native_module
from minimetro_agent.runs import atomic_json, source_identity


def iqm(matrix):
    values = np.sort(np.asarray(matrix, dtype=float), axis=-1)
    count = values.shape[-1]
    positions = np.arange(count)
    weights = np.maximum(0, np.minimum(positions + 1, .75 * count)
                         - np.maximum(positions, .25 * count))
    return (values * weights).sum(axis=-1) / (.5 * count)


def compare(first, second, *, samples=10000):
    """Resample independent training seeds and paired shared scenario columns."""
    a, b = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if a.shape != b.shape or a.ndim != 2 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("require complete paired finite train-seed by scenario matrices")
    rng = np.random.default_rng(701549)
    rows = rng.integers(a.shape[0], size=(samples, a.shape[0]))
    columns = rng.integers(a.shape[1], size=(samples, a.shape[1]))
    resampled_a, resampled_b = a[rows[:, :, None], columns[:, None, :]], b[rows[:, :, None], columns[:, None, :]]
    return {"mean_scores": [float(a.mean()), float(b.mean())],
            "mean_training_iqm_scores": [float(iqm(a).mean()), float(iqm(b).mean())],
            "mean_difference": float((b - a).mean()),
            "mean_difference_ci95": np.quantile((resampled_b - resampled_a).mean(axis=(1, 2)), [.025, .975]).tolist(),
            "mean_training_iqm_difference": float((iqm(b) - iqm(a)).mean()),
            "mean_training_iqm_difference_ci95": np.quantile((iqm(resampled_b) - iqm(resampled_a)).mean(axis=1), [.025, .975]).tolist(),
            "per_training_seed_mean_differences": (b - a).mean(axis=1).tolist(),
            "training_seeds": a.shape[0], "scenario_seeds": a.shape[1], "bootstrap_samples": samples,
            "resampling": "paired training-seed clusters and shared scenario columns, with replacement",
            "scope": "exploratory development evaluation; marginal percentile intervals; three training clusters limit precision; repeated looks are not independent confirmatory tests"}


def evaluate(checkpoint, seeds, *, horizon, workers, deterministic):
    prototype, payload = load_policy(checkpoint)
    config = payload.get("train_config", {})
    if (config.get("initial_checkpoint") or config.get("replay_sources") or config.get("search")
            or config.get("teacher_coefficient", 1) or config.get("auxiliary_updates", 1)
            or prototype.model.config.shaping_coefficient != 0):
        raise ValueError("this scratch evaluation requires raw score, no initialization, demos, search or teacher")
    metrics, engine, size = [], None, 0
    started = time.perf_counter()
    try:
        for start in range(0, len(seeds), workers):
            selected = seeds[start:start + workers]
            if engine is not None and size != len(selected):
                engine.close()
                engine = None
            policies = [NeuralPolicy(prototype.model, seed=seed ^ 0x5A17) for seed in selected]
            rows, _, engine = play_batch(policies, seeds=selected, max_ticks=horizon,
                                         decision_ticks=config["decision_ticks"], deterministic=deterministic,
                                         simulation_workers=2, catalog_workers=2, engine=engine, retain_inputs=False)
            for row in rows:
                if not (row["terminal"] and row["ticks"] <= horizon or row["ticks"] == horizon):
                    raise RuntimeError("episode did not reach the evaluation horizon or natural termination")
            metrics.extend(rows)
            size = len(selected)
    finally:
        if engine is not None:
            engine.close()
    return {"checkpoint": str(checkpoint.resolve()), "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "completed_training_episodes": payload["completed_episodes"], "learning_ledger": payload.get("learning_ledger"),
            "objective": "score_at_horizon", "horizon_ticks": horizon, "deterministic": deterministic,
            "seeds": seeds, "scores": [row["score"] for row in metrics], "metrics": metrics,
            "evaluation_ticks": sum(row["ticks"] for row in metrics),
            "evaluation_wall_seconds": time.perf_counter() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--training-seeds", type=int, nargs="+", default=[42, 137, 271])
    parser.add_argument("--episodes", type=int, nargs="+", default=[0, 256])
    parser.add_argument("--seed-start", type=int, default=980001)
    parser.add_argument("--scenarios", type=int, default=16)
    parser.add_argument("--horizon", type=int, default=36000)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if min(args.scenarios, args.horizon, args.workers) < 1 or min(args.episodes) < 0:
        parser.error("positive budgets and nonnegative checkpoint episode counts required")
    if len(set(args.training_seeds)) != len(args.training_seeds) or len(set(args.episodes)) != len(args.episodes):
        parser.error("training seeds and checkpoints must be unique")
    torch.set_num_threads(1)
    seeds = list(range(args.seed_start, args.seed_start + args.scenarios))
    if any(990001 <= seed < 990065 for seed in seeds):
        parser.error("untouched final seeds are excluded from this development tool")
    checkpoints = {(seed, episode): args.root / f"ppo-raw-seed{seed}/checkpoints/episode-{episode:06d}.pt"
                   for seed in args.training_seeds for episode in args.episodes}
    for checkpoint in checkpoints.values():
        if not checkpoint.is_file():
            parser.error(f"frozen checkpoint missing: {checkpoint}")
    args.output.mkdir(parents=True, exist_ok=True)
    environment = source_identity()
    environment["native_sha256"] = hashlib.sha256(Path(native_module().__file__).read_bytes()).hexdigest()
    environment["evaluation_script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    records = {}
    for episode in sorted(args.episodes):
        for seed in args.training_seeds:
            checkpoint = checkpoints[seed, episode]
            for mode, deterministic in (("stochastic", False), ("deterministic", True)):
                path = args.output / f"seed-{seed}-episode-{episode:06d}-{mode}.json"
                if path.exists():
                    result = json.loads(path.read_text())
                    compatible = (result["checkpoint_sha256"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
                                  and result["seeds"] == seeds and result["horizon_ticks"] == args.horizon
                                  and result["environment"]["source_sha256"] == environment["source_sha256"]
                                  and result["environment"]["native_sha256"] == environment["native_sha256"]
                                  and result["environment"]["evaluation_script_sha256"] == environment["evaluation_script_sha256"])
                    if not compatible:
                        raise ValueError(f"incompatible existing evaluation: {path}")
                else:
                    result = {**evaluate(checkpoint, seeds, horizon=args.horizon, workers=args.workers,
                                          deterministic=deterministic), "environment": environment,
                              "training_seed": seed, "purpose": "development_only_not_final_test"}
                    atomic_json(path, result)
                records[episode, seed, mode] = result
                print(json.dumps({"training_seed": seed, "checkpoint_episode": episode, "mode": mode,
                                  "mean_score": float(np.mean(result["scores"]))}), flush=True)
    first = min(args.episodes)
    comparisons = {str(episode): {mode: compare([records[first, seed, mode]["scores"] for seed in args.training_seeds],
                                                [records[episode, seed, mode]["scores"] for seed in args.training_seeds])
                                  for mode in ("stochastic", "deterministic")}
                   for episode in sorted(args.episodes) if episode != first}
    atomic_json(args.output / "comparisons.json", {"reference_checkpoint_episodes": first,
                "training_seed_order": args.training_seeds, "scenario_seed_order": seeds,
                "horizon_ticks": args.horizon, "comparisons": comparisons,
                "scope": "development checkpoints; equal episodes do not imply equal consumed ticks or equal wall time"})


if __name__ == "__main__":
    main()
