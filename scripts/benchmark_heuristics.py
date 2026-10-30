#!/usr/bin/env python3
"""Reproduce a fixed exploratory heuristic comparison and feedback ablation.

The original-versus-feasible results on these seeds were already inspected.
This run is NOT an independent confirmation. Two paired contrasts and two
estimands are reported with marginal, unadjusted bootstrap intervals. No policy
is trained or tuned here, and the engine and production policies are unchanged.
"""
from __future__ import annotations

import argparse
from collections import Counter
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
DECISION_TICKS = 60
MAX_TICKS = 36000
BOOTSTRAP_SAMPLES = 10000
BOOTSTRAP_SEED = 9127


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


def iqm(values):
    values = np.sort(np.asarray(values, dtype=float), axis=-1)
    count = values.shape[-1]
    if count != len(SEEDS):
        raise ValueError("this predeclared IQM protocol requires exactly 32 paired seeds")
    return values[..., count // 4:3 * count // 4].mean(axis=-1)


def contrast(rows, reference, treatment):
    a = {row["metrics"]["seed"]: row["metrics"] for row in rows[reference]}
    b = {row["metrics"]["seed"]: row["metrics"] for row in rows[treatment]}
    if set(a) != set(SEEDS) or set(b) != set(SEEDS):
        raise ValueError("contrasts require the complete predefined paired seed set")
    first = np.array([a[seed]["score"] for seed in SEEDS], dtype=float)
    second = np.array([b[seed]["score"] for seed in SEEDS], dtype=float)
    difference = second - first
    indices = np.random.default_rng(BOOTSTRAP_SEED).integers(
        0, len(SEEDS), size=(BOOTSTRAP_SAMPLES, len(SEEDS)))
    mean_distribution = difference[indices].mean(axis=1)
    iqm_distribution = iqm(second[indices]) - iqm(first[indices])
    return {"reference": reference, "treatment": treatment, "paired_seeds": len(SEEDS),
            "mean_score_difference": float(difference.mean()),
            "mean_score_difference_ci95": np.quantile(mean_distribution, [.025, .975]).tolist(),
            "iqm_score_difference": float(iqm(second) - iqm(first)),
            "iqm_score_difference_ci95": np.quantile(iqm_distribution, [.025, .975]).tolist(),
            "wins": int((difference > 0).sum()), "ties": int((difference == 0).sum()),
            "losses": int((difference < 0).sum()), "seed_order": list(SEEDS),
            "paired_score_differences": difference.tolist(),
            "truncated_either_arm": sum(bool(a[seed]["truncated"] or b[seed]["truncated"]) for seed in SEEDS),
            "inference_scope": "descriptive post-diagnostic paired environment seeds; fixed deterministic policies",
            "intervals": "marginal percentile bootstrap 95%, unadjusted for multiple contrasts/estimands"}


def summarize(rows):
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
                        "iqm_score": float(iqm([row["score"] for row in values])),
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=PROJECT / "artifacts/research/phase1-20261030/baseline-ablation.json")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("refusing to overwrite an existing benchmark report")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    native_path = Path(native_module().__file__)
    sources = source_hashes()
    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True).strip()
    constructors = [("heuristic", HeuristicPolicy), ("feasible_heuristic", FeasibleHeuristicPolicy),
                    ("no_feedback", NoFeedback)]
    protocol = {"design": "exploratory, post-diagnostic ablation; prior original/feasible results on these seeds were known",
                "seed_order": list(SEEDS), "map": "London", "mode": "Normal",
                "decision_ticks": DECISION_TICKS, "max_ticks": MAX_TICKS,
                "feasible_config": {"retry_ticks": 600, "candidate_limit": 128},
                "ordering": "cyclic rotation of heuristic, feasible_heuristic, no_feedback by seed index modulo 3",
                "contrasts_predeclared_for_this_run": [["feasible_heuristic", "heuristic"],
                                                       ["feasible_heuristic", "no_feedback"]],
                "estimands": ["mean score difference", "25-percent trimmed interquartile mean score difference"],
                "bootstrap": {"paired_resampling_unit": "environment seed", "resamples": BOOTSTRAP_SAMPLES,
                              "seed": BOOTSTRAP_SEED, "confidence": .95,
                              "multiplicity": "two contrasts by two estimands; marginal intervals, no multiplicity adjustment"},
                "budgets": "same simulated horizon cap, decision cadence, seeds and hardware; real game over stops each run; wall-clock and actual ticks are reported separately",
                "policy_configuration": "fixed defaults; no training, tuning, search or privileged-state access",
                "ablation": "NoFeedback overrides only observe_transition with a no-op",
                "limitations": ["Reuse of previously examined environment seeds is not independent confirmation.",
                                "This is not a multi-training-seed RL comparison or a best-algorithm conclusion.",
                                "Budgets are not equal wall-clock; longer survival can consume more real transitions.",
                                "Intervals are exploratory and unadjusted for multiple comparisons.",
                                "The ablation isolates feedback with other components held fixed; it does not isolate each alternative or geometric feature."]}
    report = {"schema_version": 1, "status": "running", "protocol": protocol,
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
        for index, seed in enumerate(SEEDS):
            offset = index % len(constructors)
            order = constructors[offset:] + constructors[:offset]
            report["execution_order"].append({"seed": seed, "arms": [name for name, _ in order]})
            for name, constructor in order:
                before = time.perf_counter()
                metrics, trace = play_episode(constructor(), seed=seed, episode=index,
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
        report["summary"] = summarize(report["episodes"])
        report["contrasts"] = {"main_feasible_minus_original": contrast(report["episodes"], "heuristic", "feasible_heuristic"),
                               "ablation_feasible_minus_no_feedback": contrast(report["episodes"], "no_feedback", "feasible_heuristic")}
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
