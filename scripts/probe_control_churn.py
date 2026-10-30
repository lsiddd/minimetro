#!/usr/bin/env python3
"""Paired diagnostic: continue a network versus hold its own discovered topology.

No labels, rewards, resets or demonstrations are supplied to any learner.
Opaque exact checkpoints are used only for these evaluation branches. The
holding branch still asks the same policy to choose mandatory weekly upgrades.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time

import torch

from minimetro_agent.contracts import Decision, plan
from minimetro_agent.episodes import record_feedback, step_decisions
from minimetro_agent.evaluation import paired_comparison
from minimetro_agent.model import load_policy
from minimetro_agent.native import NativeBatch
from minimetro_agent.runs import atomic_json


def advance(engine, policy, observation, cap, *, hold=False):
    decisions = 0
    while not observation.get("terminal") and observation["tick"] < cap:
        decision = policy.act(observation, deterministic=False)
        if hold and not observation.get("upgrade_offers"):
            decision = Decision(plan(), {"duration": 4})
        result = step_decisions(engine, [observation], [decision],
                                [cap - observation["tick"]], 60)
        following = result["observations"][0]
        record_feedback(policy, observation, decision, following,
                        result["outcomes"][0], result["executed_ticks"][0])
        if following["tick"] <= observation["tick"]:
            raise RuntimeError("diagnostic branch made no progress")
        observation = following
        decisions += 1
    return observation, decisions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed-start", type=int, default=985001)
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--root-tick", type=int, default=3600)
    parser.add_argument("--max-ticks", type=int, default=18000)
    args = parser.parse_args()
    if not 0 < args.root_tick < args.max_ticks or args.episodes < 1:
        parser.error("require positive episodes and 0 < root-tick < max-ticks")
    torch.set_num_threads(1)
    prototype, payload = load_policy(args.checkpoint)
    rows, started = [], time.perf_counter()
    for seed in range(args.seed_start, args.seed_start + args.episodes):
        policy = prototype.fork()
        policy.reset()
        policy.reseed(seed ^ 0x5A17)
        with NativeBatch([seed]) as engine:
            root, prefix_decisions = advance(engine, policy, engine.observe()[0], args.root_tick)
            if root.get("terminal"):
                rows.append({"seed": seed, "eligible": False, "root_score": root["score"]})
                continue
            checkpoint, root_policy = engine.checkpoint(), policy.fork()
            row = {"seed": seed, "eligible": True, "root_score": root["score"],
                   "prefix_decisions": prefix_decisions, "root_tick": root["tick"]}
            for name, hold in (("continue_policy", False), ("hold_topology", True)):
                engine.restore(checkpoint)
                final, decisions = advance(engine, root_policy.fork(), root, args.max_ticks, hold=hold)
                row[name] = {"seed": seed, "score": final["score"], "ticks": final["tick"],
                             "terminal": bool(final.get("terminal")),
                             "truncated": not bool(final.get("terminal")), "decisions": decisions}
            rows.append(row)
            print(json.dumps(row), flush=True)
    eligible = [row for row in rows if row["eligible"]]
    report = {"schema_version": 1, "checkpoint": str(Path(args.checkpoint).resolve()),
              "checkpoint_sha256": hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
              "training_episodes": payload.get("completed_episodes"), "config": vars(args),
              "scope": "evaluation-only control churn diagnostic; holding topology is not an RL competitor or training teacher",
              "wall_seconds": time.perf_counter() - started, "eligible_roots": len(eligible), "rows": rows}
    if eligible:
        report["comparison"] = paired_comparison([r["continue_policy"] for r in eligible],
                                                  [r["hold_topology"] for r in eligible],
                                                  objective="score_at_horizon", horizon_ticks=args.max_ticks)
        report["mean_scores"] = {name: statistics.fmean(r[name]["score"] for r in eligible)
                                 for name in ("continue_policy", "hold_topology")}
    atomic_json(args.output, report)


if __name__ == "__main__":
    main()
