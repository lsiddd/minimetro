#!/usr/bin/env python3
"""Run predefined exploratory ablations or a frozen-policy holdout comparison.

Default: the previously inspected 32 seeds, three arms and exploratory intervals.
--confirm-holdout: 128 new fixed seeds, original versus feasible only, with IQM
as the sole primary estimand and mean score secondary/descriptive. No policy is
trained or tuned here, and the engine and production policies are unchanged.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "python"))

from minimetro_agent.episodes import play_episode
from minimetro_agent.native import native_module
from minimetro_agent.policies import FeasibleHeuristicPolicy, HeuristicPolicy


SEEDS = tuple(range(52001, 52033))
HOLDOUT_SEEDS = tuple(range(54001, 54129))
DECISION_TICKS = 60
MAX_TICKS = 36000
BOOTSTRAP_SAMPLES = 10000
BOOTSTRAP_SEED = 9127
RETRY_TICKS = 600
CANDIDATE_LIMIT = 128


class NoFeedback(FeasibleHeuristicPolicy):
    """The sole intervention is removing transition feedback."""

    def observe_transition(self, before, decision, following, outcomes, executed):
        pass


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def source_hashes():
    paths = [Path(__file__).resolve(),
             *(PROJECT / "python" / "minimetro_agent" / name for name in
               ("policies.py", "episodes.py", "native.py", "contracts.py", "planner.py"))]
    return {str(path.relative_to(PROJECT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths}


def compact_trace(trace):
    """Seed plus commands replays this trace; hashes verify every public state."""
    return [{"tick": int(row["observation"]["tick"]),
             "following_tick": int(row["next_observation"]["tick"]),
             "score": row["observation"]["score"],
             "following_score": row["next_observation"]["score"],
             "public_observation_sha256": signature(row["observation"]),
             "next_public_observation_sha256": signature(row["next_observation"]),
             "plan": row["decision"].plan,
             "diagnostics": row["decision"].diagnostics,
             "outcomes": row["outcomes"], "rejected": row["rejected"],
             "executed_ticks": row["executed_ticks"],
             "reward": row["reward"], "reward_segments": row["reward_segments"]}
            for row in trace]


def iqm(values, seeds):
    values = np.sort(np.asarray(values, dtype=float), axis=-1)
    count = values.shape[-1]
    if count != len(seeds) or count < 4 or count % 4 or len(set(seeds)) != count:
        raise ValueError("IQM requires an explicit matching distinct seed list with size divisible by four")
    return values[..., count // 4:3 * count // 4].mean(axis=-1)


def contrast(rows, reference, treatment, seeds, *, confirm_holdout=False):
    a = {row["metrics"]["seed"]: row["metrics"] for row in rows[reference]}
    b = {row["metrics"]["seed"]: row["metrics"] for row in rows[treatment]}
    if set(a) != set(seeds) or set(b) != set(seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("contrasts require the complete predefined paired seed set")
    if len(rows[reference]) != len(seeds) or len(rows[treatment]) != len(seeds):
        raise ValueError("duplicate or missing paired episodes")
    first = np.array([a[seed]["score"] for seed in seeds], dtype=float)
    second = np.array([b[seed]["score"] for seed in seeds], dtype=float)
    difference = second - first
    indices = np.random.default_rng(BOOTSTRAP_SEED).integers(
        0, len(seeds), size=(BOOTSTRAP_SAMPLES, len(seeds)))
    mean_distribution = difference[indices].mean(axis=1)
    iqm_distribution = iqm(second[indices], seeds) - iqm(first[indices], seeds)
    return {"reference": reference, "treatment": treatment, "paired_seeds": len(seeds),
            "mean_score_difference": float(difference.mean()),
            "mean_score_difference_ci95": np.quantile(mean_distribution, [.025, .975]).tolist(),
            "iqm_score_difference": float(iqm(second, seeds) - iqm(first, seeds)),
            "iqm_score_difference_ci95": np.quantile(iqm_distribution, [.025, .975]).tolist(),
            "wins": int((difference > 0).sum()), "ties": int((difference == 0).sum()),
            "losses": int((difference < 0).sum()), "seed_order": list(seeds),
            "paired_score_differences": difference.tolist(),
            "truncated_either_arm": sum(bool(a[seed]["truncated"] or b[seed]["truncated"]) for seed in seeds),
            "inference_scope": ("previously unexamined predefined environment-seed block; frozen deterministic policies; fixed-horizon score"
                                if confirm_holdout else "descriptive post-diagnostic paired environment seeds; fixed deterministic policies"),
            "intervals": ("paired percentile bootstrap 95%; IQM sole primary; mean secondary/descriptive"
                          if confirm_holdout else "marginal percentile bootstrap 95%, unadjusted for multiple contrasts/estimands")}


def summarize(rows, seeds):
    result = {}
    for name, episodes in rows.items():
        values = [row["metrics"] for row in episodes]
        count = sum(row["decisions"] for row in values)
        rejected = sum(row["rejected_decisions"] for row in values)
        wall = sum(row["wall_seconds"] for row in values)
        ticks = sum(row["ticks"] for row in values)
        result[name] = {"episodes": len(values),
                        "mean_score": statistics.fmean(row["score"] for row in values),
                        "median_score": statistics.median(row["score"] for row in values),
                        "iqm_score": float(iqm([row["score"] for row in values], seeds)),
                        "total_environment_ticks": ticks, "total_decisions": count,
                        "rejected_decisions": rejected, "rejection_rate": rejected / count,
                        "total_episode_wall_seconds": wall,
                        "total_wall_including_construction_seconds": sum(row["construction_episode_close_seconds"] for row in episodes),
                        "ticks_per_episode_wall_second": ticks / wall,
                        "median_episode_p95_decision_ms": statistics.median(row["decision_ms_p95"] for row in values),
                        "truncated_episodes": sum(row["truncated"] for row in values),
                        "scores_by_seed": [row["metrics"]["score"] for row in sorted(episodes, key=lambda row: row["metrics"]["seed"])]}
    return result


def save(path, report):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--confirm-holdout", action="store_true",
                        help="frozen 128-seed two-arm confirmation; IQM primary, mean secondary")
    args = parser.parse_args(argv)
    if args.output is None:
        filename = "baseline-confirmation.json" if args.confirm_holdout else "baseline-ablation.json"
        args.output = PROJECT / "artifacts/research/phase1-20261030" / filename
    if args.output.exists():
        parser.error("refusing to overwrite an existing benchmark report")
    return args


def protocol_for(confirm_holdout):
    seeds = HOLDOUT_SEEDS if confirm_holdout else SEEDS
    protocol = {"design": "exploratory, post-diagnostic ablation; prior original/feasible results on these seeds were known",
                "seed_order": list(seeds), "map": "London", "mode": "Normal",
                "decision_ticks": DECISION_TICKS, "max_ticks": MAX_TICKS,
                "feasible_config": {"retry_ticks": RETRY_TICKS, "candidate_limit": CANDIDATE_LIMIT},
                "ordering": "cyclic rotation of heuristic, feasible_heuristic, no_feedback by seed index modulo 3",
                "contrasts_predeclared_for_this_run": [["feasible_heuristic", "heuristic"],
                                                       ["feasible_heuristic", "no_feedback"]],
                "estimands": ["mean score difference", "25-percent trimmed interquartile mean score difference"],
                "bootstrap": {"paired_resampling_unit": "environment seed", "resamples": BOOTSTRAP_SAMPLES,
                              "seed": BOOTSTRAP_SEED, "confidence": .95,
                              "multiplicity": "two contrasts by two estimands; marginal intervals, no multiplicity adjustment"},
                "budgets": "same simulated horizon cap, decision cadence, seeds and hardware; real game over stops each run; wall-clock and actual ticks are reported separately",
                "policy_configuration": "fixed parameters; no training, tuning, search or privileged-state access",
                "ablation": "NoFeedback overrides only observe_transition with a no-op",
                "limitations": ["Reuse of previously examined environment seeds is not independent confirmation.",
                                "This is not a multi-training-seed RL comparison or a best-algorithm conclusion.",
                                "Budgets are not equal wall-clock; longer survival can consume more real transitions.",
                                "Intervals are exploratory and unadjusted for multiple comparisons.",
                                "The ablation isolates feedback with other components held fixed; it does not isolate each alternative or geometric feature."]}
    if confirm_holdout:
        if set(seeds) & set(SEEDS):
            raise RuntimeError("holdout seeds must exclude previously examined baseline seeds")
        protocol.update(
            design="prospective holdout comparison on a fixed previously unexamined seed block; policies frozen after exploratory diagnosis",
            ordering="alternate heuristic/feasible_heuristic and feasible_heuristic/heuristic by seed index modulo 2",
            contrasts_predeclared_for_this_run=[["feasible_heuristic", "heuristic"]],
            primary_estimand="IQM of feasible fixed-horizon scores minus IQM of original fixed-horizon scores",
            secondary_estimand="mean score difference; descriptive only",
            primary_decision_rule="support a positive IQM difference on this seed block only if its paired bootstrap 95% lower endpoint is strictly greater than zero",
            estimands=["primary IQM score difference", "secondary descriptive mean score difference"],
            excluded_previously_examined_baseline_seeds=list(SEEDS),
            prior_exploratory_reports=["artifacts/research/phase1-20261030/baseline-comparison.json",
                                       "artifacts/research/phase1-20261030/baseline-ablation.json"],
            ablation="none; original versus feasible only",
            limitations=["New environment seeds are independent of baseline development, not independent training seeds or different maps/modes.",
                         "The seed block is predefined and finite; generalization beyond London/Normal and this horizon remains untested.",
                         "Budgets are not equal wall-clock; longer survival can consume more real transitions.",
                         "IQM is the sole primary estimand; secondary mean intervals are descriptive and must not replace a failed IQM criterion.",
                         "This cannot select the best RL algorithm: both policies are fixed heuristics with no training."])
        protocol["bootstrap"]["multiplicity"] = "one primary contrast and IQM estimand at 95%; mean is secondary/descriptive, not an additional confirmatory test"
    return protocol


def main(argv=None):
    args = parse_args(argv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    native_path = Path(native_module().__file__)
    sources = source_hashes()
    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True).strip()
    constructors = [("heuristic", HeuristicPolicy), ("feasible_heuristic", FeasibleHeuristicPolicy),
                    ("no_feedback", NoFeedback)]
    if args.confirm_holdout:
        constructors = constructors[:2]
    seeds = HOLDOUT_SEEDS if args.confirm_holdout else SEEDS
    protocol = protocol_for(args.confirm_holdout)
    report = {"schema_version": 1, "status": "running", "protocol": protocol,
              "protocol_sha256": signature(protocol),
              "protocol_recorded_before_episodes_at_utc": datetime.now(timezone.utc).isoformat(),
              "identity": {"git_head_at_start": git_head, "python": platform.python_version(),
                           "platform": platform.platform(), "cpu_count": os.cpu_count(),
                           "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                           "native_module": str(native_path),
                           "native_sha256": hashlib.sha256(native_path.read_bytes()).hexdigest(),
                           "source_sha256": sources},
              "execution_order": [], "episodes": {name: [] for name, _ in constructors}}
    save(args.output, report)
    started = time.perf_counter()
    try:
        for index, seed in enumerate(seeds):
            offset = index % len(constructors)
            order = constructors[offset:] + constructors[:offset]
            report["execution_order"].append({"seed": seed, "arms": [name for name, _ in order]})
            for name, constructor in order:
                before = time.perf_counter()
                policy = constructor() if name == "heuristic" else constructor(
                    retry_ticks=RETRY_TICKS, candidate_limit=CANDIDATE_LIMIT)
                metrics, trace = play_episode(policy, seed=seed, episode=index,
                                               decision_ticks=DECISION_TICKS, max_ticks=MAX_TICKS,
                                               deterministic=True)
                total_seconds = time.perf_counter() - before
                raw = compact_trace(trace)
                reasons = Counter(str(row["outcomes"].get("reason")) for row in raw
                                  if row["rejected"] and isinstance(row["outcomes"], dict))
                report["episodes"][name].append({"metrics": metrics,
                                                  "construction_episode_close_seconds": total_seconds,
                                                  "rejection_reasons": dict(reasons),
                                                  "trace_sha256": signature(raw), "trace": raw})
                del trace
            print(json.dumps({"seed": seed, **{name: {key: report["episodes"][name][-1]["metrics"][key]
                                                          for key in ("score", "rejected_decisions", "wall_seconds")}
                                                   for name, _ in constructors}}), flush=True)
            save(args.output, report)
        report["source_sha256_after"] = source_hashes()
        if report["source_sha256_after"] != sources:
            raise RuntimeError("benchmark sources changed during execution; results are not a pinned comparison")
        report["native_sha256_after"] = hashlib.sha256(native_path.read_bytes()).hexdigest()
        if report["native_sha256_after"] != report["identity"]["native_sha256"]:
            raise RuntimeError("native binary changed during execution")
        report["summary"] = summarize(report["episodes"], seeds)
        report["contrasts"] = {"main_feasible_minus_original": contrast(
            report["episodes"], "heuristic", "feasible_heuristic", seeds, confirm_holdout=args.confirm_holdout)}
        if not args.confirm_holdout:
            report["contrasts"]["ablation_feasible_minus_no_feedback"] = contrast(
                report["episodes"], "no_feedback", "feasible_heuristic", seeds)
        report["status"] = "complete"
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        report["wall_seconds_including_reporting"] = time.perf_counter() - started
        save(args.output, report)
    print(json.dumps({"output": str(args.output.resolve()), "summary": report["summary"],
                      "contrasts": report["contrasts"]}), flush=True)
    return report


if __name__ == "__main__":
    main()
