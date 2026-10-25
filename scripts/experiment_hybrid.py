#!/usr/bin/env python3
"""Print a controlled finite v4 ablation; run it only with --execute."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import time

from minimetro_agent.cli import resolve_training_config, seed_list
from minimetro_agent.evaluation import compare_runs, evaluate
from minimetro_agent.runs import atomic_json
from minimetro_agent.training import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("artifacts/agents/experiments/hybrid-v4"))
    parser.add_argument("--episodes", type=int, default=512)
    parser.add_argument("--training-seeds", type=seed_list, default=[42, 137, 271])
    parser.add_argument("--test-seeds", type=seed_list, default=list(range(940001, 940101)))
    parser.add_argument("--replay-source", action="append", default=[])
    args = parser.parse_args()
    if len(set(args.training_seeds)) != len(args.training_seeds):
        parser.error("training seeds must be distinct")
    if set(args.test_seeds) & set(range(910001, 910033)):
        parser.error("test seeds overlap the model-selection seeds")
    base = resolve_training_config({"episodes": args.episodes, "forever": False})
    configs = {
        "ppo": replace(base, search=False, auxiliary_updates=0),
        "replay": replace(base, search=False, replay_sources=args.replay_source),
        "teacher": replace(base, replay_sources=args.replay_source),
    }
    protocol = {"schema_version": 1, "architecture": 4, "training_seeds": args.training_seeds,
                "test_seeds": args.test_seeds, "modes": ["deterministic", "stochastic"],
                "variants": {key: asdict(config) for key, config in configs.items()},
                "budget": "equal real episodes; report wall time and additional simulated ticks separately",
                "selection": "best deterministic validation score; test never selects weights"}
    if not args.execute:
        print(json.dumps(protocol, indent=2))
        return
    args.output.mkdir(parents=True, exist_ok=False)
    atomic_json(args.output / "protocol.json", protocol)
    results = []
    for seed in args.training_seeds:
        evaluations = {}
        for variant, config in configs.items():
            root = args.output / f"seed-{seed}" / variant
            started = time.perf_counter()
            run = train(replace(config, seed=seed), directory=root / "train")
            wall_seconds = time.perf_counter() - started
            checkpoint = run / "best.pt"
            if not checkpoint.exists():
                raise RuntimeError("no completed validation checkpoint; increase the episode horizon")
            for deterministic in (True, False):
                mode = "deterministic" if deterministic else "stochastic"
                evaluations[variant, mode] = evaluate(
                    agent="policy", checkpoint=checkpoint, seeds=args.test_seeds,
                    directory=root / mode, deterministic=deterministic)
            results.append({"training_seed": seed, "variant": variant, "training_seconds": wall_seconds,
                            "train_run": str(run), "checkpoint": str(checkpoint)})
            atomic_json(args.output / "results.json", results)
        for variant in ("replay", "teacher"):
            for mode in protocol["modes"]:
                compare_runs(evaluations["ppo", mode], evaluations[variant, mode],
                             output=args.output / f"seed-{seed}" / f"ppo-vs-{variant}-{mode}.json")


if __name__ == "__main__":
    main()
