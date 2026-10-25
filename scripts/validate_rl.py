#!/usr/bin/env python3
"""Compare frozen policies on identical engine seeds and independent policy RNGs."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import torch

from minimetro_agent.cli import seed_list
from minimetro_agent.episodes import play_batch
from minimetro_agent.evaluation import paired_comparison
from minimetro_agent.model import NeuralPolicy, load_policy
from minimetro_agent.runs import atomic_json, source_identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--seeds", type=seed_list, default=list(range(810001, 810033)))
    parser.add_argument("--max-ticks", type=int, default=36000)
    parser.add_argument("--decision-ticks", type=int, default=60)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.workers, args.max_ticks, args.decision_ticks) < 1 or len(args.seeds) > 256:
        parser.error("budgets must be positive and there must be at most 256 seeds")
    torch.set_num_threads(1)
    results, checkpoints = {}, {}
    for name in ("reference", "candidate"):
        path = getattr(args, name)
        # Freeze the bytes even if the trainer atomically publishes a new version.
        snapshot = args.output.parent / f"{args.output.stem}-{name}.pt"
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes(path.read_bytes())
        policy, _ = load_policy(snapshot)
        policies = [NeuralPolicy(policy.model, seed=seed ^ 0x5A17) for seed in args.seeds]
        metrics, _, engine = play_batch(policies, seeds=args.seeds,
                                        decision_ticks=args.decision_ticks, max_ticks=args.max_ticks,
                                        simulation_workers=args.workers, deterministic=args.deterministic)
        engine.close()
        scores = [row["score"] for row in metrics]
        results[name] = {"metrics": metrics, "mean_score": statistics.fmean(scores),
                         "median_score": statistics.median(scores), "score_std": statistics.pstdev(scores),
                         "min_score": min(scores), "truncated_episodes": sum(row["truncated"] for row in metrics)}
        checkpoints[name] = {"path": str(path.resolve()), "snapshot": str(snapshot.resolve()),
                             "sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest()}
        print(f"{name}: mean={statistics.fmean(scores):.2f} median={statistics.median(scores):.2f} "
              f"std={statistics.pstdev(scores):.2f} scores={scores}", flush=True)
    comparison = paired_comparison(results["reference"]["metrics"], results["candidate"]["metrics"])
    report = {"checkpoints": checkpoints, "seeds": args.seeds, "deterministic": args.deterministic,
              "decision_ticks": args.decision_ticks, "max_ticks": args.max_ticks,
              "source": source_identity(), "results": results, "comparison": comparison}
    atomic_json(args.output, report)
    print(comparison, flush=True)


if __name__ == "__main__":
    main()
