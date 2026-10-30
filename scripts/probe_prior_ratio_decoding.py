#!/usr/bin/env python3
"""Post-hoc decoding diagnostic, without gradients, search or rule policies.

PPO's balanced entropy is -KL(policy || grammar_prior). In an idealized
unconstrained one-state regularized objective, log(policy/prior) orders action
values. This probe tests that greedification hypothesis for an approximate
recurrent policy; there is no policy-improvement guarantee here.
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
from minimetro_agent.model import load_policy
from minimetro_agent.runs import atomic_json, source_identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=1024)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    seeds = list(range(980001, 980017))
    environment = source_identity()
    comparisons = []
    for training_seed in (42, 137, 271):
        checkpoint = args.root / f"ppo-raw-seed{training_seed}/checkpoints/episode-{args.episodes:06d}.pt"
        frozen_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        path = args.output / f"ratio-seed-{training_seed}.json"
        if path.exists():
            raise ValueError(f"refusing to overwrite diagnostic: {path}")
        prototype, payload = load_policy(checkpoint)
        if prototype.model.config.architecture_version != 4 or prototype.model.config.shaping_coefficient != 0:
            raise ValueError("this diagnostic expects the frozen raw-score v4 policy")
        model = prototype.model
        model.lazy_inference = False  # Exact joint probabilities are required.

        def density_mode(actions, probabilities):
            prior = model.exploration_prior(actions).cpu().numpy().astype(float)
            # The grammar prior is positive on every recorded candidate.
            if not np.all(prior > 0):
                raise ValueError("density decoding requires a full-support grammar prior")
            return int(np.argmax(np.asarray(probabilities, dtype=float) / prior))

        model.select_deterministic = density_mode
        policies = [type(prototype)(model, seed=seed ^ 0x5A17) for seed in seeds]
        started = time.perf_counter()
        engine = None
        try:
            metrics, _, engine = play_batch(policies, seeds=seeds, max_ticks=36000,
                                             decision_ticks=60, deterministic=True, simulation_workers=2,
                                             catalog_workers=2, retain_inputs=False)
        finally:
            if engine is not None:
                engine.close()
        if [row["seed"] for row in metrics] != seeds or not all(
                row["terminal"] and row["ticks"] <= 36000 or row["ticks"] == 36000 for row in metrics):
            raise ValueError("incomplete fixed-horizon evaluation")
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != frozen_hash:
            raise RuntimeError("checkpoint changed during the diagnostic")
        control_path = args.root / "development-evaluation-v2" / f"seed-{training_seed}-episode-{args.episodes:06d}-deterministic.json"
        control = json.loads(control_path.read_text())
        if (control["checkpoint_sha256"] != frozen_hash or control["seeds"] != seeds
                or control["environment"]["source_sha256"] != environment["source_sha256"]):
            raise ValueError("cached hierarchical control has incompatible provenance")
        scores = [row["score"] for row in metrics]
        record = {"training_seed": training_seed, "checkpoint_sha256": frozen_hash,
                  "completed_training_episodes": payload["completed_episodes"], "seeds": seeds,
                  "objective": "score_at_horizon", "horizon_ticks": 36000,
                  "rule": "argmax_policy_probability_divided_by_grammar_prior",
                  "control_rule": "hierarchical_modes", "scores": scores, "metrics": metrics,
                  "control_scores": control["scores"], "environment": environment,
                  "evaluation_wall_seconds": time.perf_counter() - started,
                  "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "scope": "post-hoc development diagnostic only; frozen weights, no training or heuristic labels; full-catalog inference has an additional cost"}
        atomic_json(path, record)
        comparisons.append(record)
        print(json.dumps({"training_seed": training_seed, "control_mean": float(np.mean(control["scores"])),
                          "ratio_mean": float(np.mean(scores))}), flush=True)
    atomic_json(args.output / "summary.json", {"rows": comparisons, "inference": "paired development scores; further independent confirmation required"})


if __name__ == "__main__":
    main()
