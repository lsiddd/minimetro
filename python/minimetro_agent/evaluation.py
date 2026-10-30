"""Evaluation and paired comparisons; test seeds never select training weights."""
from __future__ import annotations

from dataclasses import asdict
import json
import hashlib
import math
from pathlib import Path
import random
import statistics
import shutil
import time

from .contracts import plan
from .episodes import play_episode
from .native import NativeBatch, ParallelBatch, default_worker_count
from .planner import PlannerConfig, SampledPlanner, continuation_value_valid
from .policies import make_policy
from .runs import RunStore, atomic_json, read_jsonl


def evaluate(*, agent, seeds, checkpoint=None, directory=None, decision_ticks=60,
             max_ticks=36000, budget_ms=None, use_value=True, realtime=False, deterministic=True,
             lazy_inference=True, planner_mode="sampled", one_option_candidates=4,
             one_option_particles=2, one_option_workers=1):
    if planner_mode not in {"sampled", "one-option"}:
        raise ValueError("unknown evaluation planner mode")
    if planner_mode == "one-option" and (agent != "planner" or realtime):
        raise ValueError("one-option mode requires the planner agent in headless evaluation")
    one_option_config = None
    if planner_mode == "one-option":
        from .one_option import OneOptionConfig
        one_option_config = OneOptionConfig(candidates=one_option_candidates, particles=one_option_particles,
                                             decision_ticks=decision_ticks, use_value=use_value,
                                             workers=one_option_workers)
    if realtime and budget_ms is None:
        budget_ms = 200
    policy = make_policy(agent, checkpoint=checkpoint)
    value_calibration = {"validated": False}
    if checkpoint and agent in {"policy", "planner"}:
        from .model import load_policy
        policy, payload = load_policy(checkpoint)
        value_calibration = payload.get("value_calibration", value_calibration)
    if hasattr(policy, "model") and hasattr(policy.model, "lazy_inference") \
            and policy.model.config.architecture_version != 6 \
            and getattr(policy.model.config, "actor_distribution", "hierarchical") == "hierarchical":
        policy.model.lazy_inference = lazy_inference
    effective_lazy = bool(getattr(getattr(policy, "model", None), "lazy_inference", lazy_inference))
    planner_config = PlannerConfig(decision_ticks=decision_ticks,
                                    use_value=use_value and continuation_value_valid(value_calibration))
    if agent == "planner":
        if planner_mode == "one-option":
            from .one_option import OneOptionPlanner
            planner_config = one_option_config
            policy = OneOptionPlanner(policy, config=planner_config, calibration=value_calibration,
                                      budget_ms=budget_ms)
        else:
            policy = SampledPlanner(policy, config=planner_config, budget_ms=budget_ms)
    config = {"agent": agent, "seeds": list(seeds), "checkpoint": str(Path(checkpoint).resolve()) if checkpoint else None,
              "decision_ticks": decision_ticks, "max_ticks": max_ticks,
              "budget_ms": budget_ms, "planner": asdict(planner_config) if agent == "planner" else None,
              "value_calibration": value_calibration,
              "deterministic": deterministic,
              "lazy_inference": effective_lazy,
              "evaluation_mode": "realtime" if realtime else "headless_fixed_ticks"}
    if planner_mode == "one-option":
        config["planner_mode"] = planner_mode
    if checkpoint:
        config["checkpoint_sha256"] = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    store = RunStore(directory, kind="evaluate", config=config)
    if checkpoint:
        shutil.copyfile(checkpoint, store.path / "model.pt")
    results = []
    episode_runner = play_episode
    extra = {}
    if realtime:
        from .realtime import play_realtime_episode
        episode_runner = play_realtime_episode
        extra["budget_ms"] = budget_ms if budget_ms is not None else 200
    try:
        for episode, seed in enumerate(seeds):
            if planner_mode == "one-option":
                policy.reseed(seed ^ 0x5A17)
            else:
                inner = getattr(policy, "policy", policy)
                if hasattr(inner, "reseed"):
                    inner.reseed(seed ^ 0x5A17)
            metrics, _ = episode_runner(policy, seed=seed, decision_ticks=decision_ticks,
                                        max_ticks=max_ticks, store=store, episode=episode,
                                        deterministic=deterministic, **extra)
            results.append(metrics)
            print(f"seed={seed} score={metrics['score']:g} terminal={metrics['terminal']} "
                  f"p95_ms={metrics['decision_ms_p95']:.1f}", flush=True)
        summary = {"episodes": len(results), "mean_score": statistics.fmean(value["score"] for value in results),
                   "median_score": statistics.median(value["score"] for value in results),
                   "truncated_episodes": sum(value["truncated"] for value in results),
                   "total_planning_ticks": sum(value["planning_ticks"] for value in results)}
        atomic_json(store.path / "summary.json", summary)
        store.finish(summary=summary)
    except KeyboardInterrupt:
        store.finish("interrupted", completed_episodes=len(results))
        raise
    except Exception as error:
        store.finish("failed", error=str(error), completed_episodes=len(results))
        raise
    finally:
        if hasattr(policy, "close"):
            policy.close()
    return store.path


def paired_comparison(first, second, *, bootstrap_samples=2000, seed=0,
                      objective="score_until_terminal", horizon_ticks=None):
    """Compare terminal scores by default, or explicitly compare score@H.

    A fixed-horizon claim requires an explicit common H and evidence that
    every paired game either reached H or terminated naturally before H.
    """
    if objective not in {"score_until_terminal", "score_at_horizon"}:
        raise ValueError("unknown comparison objective")
    if objective == "score_at_horizon" and (type(horizon_ticks) is not int or horizon_ticks < 1):
        raise ValueError("score_at_horizon requires a positive integer horizon_ticks")
    # The unit of resampling is the scenario/seed, not decisions within a game.
    a = {row["seed"]: row for row in first}
    b = {row["seed"]: row for row in second}
    seeds = sorted(a.keys() & b.keys())
    differences = [float(b[key]["score"]) - float(a[key]["score"]) for key in seeds]
    if not differences:
        return {"conclusion": "inconclusive", "reason": "no_shared_seeds", "paired_seeds": 0}
    rng = random.Random(seed)
    samples = sorted(statistics.fmean(rng.choices(differences, k=len(differences)))
                     for _ in range(bootstrap_samples))
    lower = samples[int(0.025 * (len(samples) - 1))]
    upper = samples[int(0.975 * (len(samples) - 1))]
    truncated = any(a[key].get("truncated") or b[key].get("truncated") for key in seeds)
    def reached_horizon(row):
        ticks = row.get("ticks")
        return type(ticks) is int and 0 <= ticks <= horizon_ticks and (
            ticks == horizon_ticks or row.get("terminal") is True)

    horizon_complete = objective == "score_at_horizon" and all(
        reached_horizon(row) for key in seeds for row in (a[key], b[key]))
    conclusion = "inconclusive"
    reason = "interval_includes_zero"
    if len(seeds) < 10:
        reason = "fewer_than_10_paired_seeds"
    elif objective == "score_at_horizon" and not horizon_complete:
        reason = "incomplete_or_unknown_fixed_horizon"
    elif objective == "score_until_terminal" and truncated:
        reason = "censored_episodes_compare_only_the_recorded_horizon"
    elif lower > 0:
        conclusion, reason = "improved", "positive_paired_bootstrap_interval"
    elif upper < 0:
        conclusion, reason = "regressed", "negative_paired_bootstrap_interval"
    return {"conclusion": conclusion, "reason": reason, "paired_seeds": len(seeds),
            "mean_score_difference": statistics.fmean(differences), "ci95": [lower, upper],
            "bootstrap_samples": bootstrap_samples, "seeds": seeds, "differences": differences,
            "truncated": truncated, "objective": objective,
            "horizon_ticks": horizon_ticks if objective == "score_at_horizon" else None,
            "horizon_complete": horizon_complete,
            "scope": "one_trained_checkpoint_not_training_seed_robustness"}


def compare_runs(first, second, *, output=None, objective="score_until_terminal"):
    first, second = Path(first), Path(second)
    a_manifest = json.loads((first / "manifest.json").read_text())
    b_manifest = json.loads((second / "manifest.json").read_text())
    a_config, b_config = a_manifest["config"], b_manifest["config"]
    compatibility = []
    for key in ("decision_ticks", "max_ticks", "budget_ms", "evaluation_mode", "deterministic"):
        if a_config.get(key) != b_config.get(key):
            compatibility.append(f"different_{key}")
    if a_manifest["environment"]["source_sha256"] != b_manifest["environment"]["source_sha256"]:
        compatibility.append("different_source_revision")
    a_planner, b_planner = a_config.get("planner"), b_config.get("planner")
    if a_planner and b_planner:
        for key in ("candidates", "max_edits", "horizon_ticks", "particles", "chunk_ticks"):
            if a_planner.get(key) != b_planner.get(key):
                compatibility.append(f"different_planner_{key}")
    report = paired_comparison(read_jsonl(first / "metrics.jsonl"), read_jsonl(second / "metrics.jsonl"),
                               objective=objective,
                               horizon_ticks=a_config.get("max_ticks") if objective == "score_at_horizon" else None)
    report.update(first=str(first.resolve()), second=str(second.resolve()), compatibility_issues=compatibility)
    if compatibility:
        report.update(conclusion="inconclusive", reason="incompatible_experiment_settings")
    if output:
        atomic_json(output, report)
    return report


def benchmark(*, ticks=1200, environments=2, seed=42, workers=None):
    started = time.perf_counter()
    workers = default_worker_count() if workers is None else workers
    with ParallelBatch([seed + index for index in range(environments)], workers=workers) as batch:
        construction = time.perf_counter() - started
        observations = batch.observe()
        initial = [int(value.get("tick", 0)) for value in observations]
        started = time.perf_counter()
        result = batch.step([plan()] * environments, ticks)
        duration = time.perf_counter() - started
        advanced = sum(max(0, int(value.get("tick", 0)) - tick)
                       for value, tick in zip(result["observations"], initial))
        started = time.perf_counter()
        with NativeBatch.scenarios(observations[0], list(range(1, 17)), workers=workers) as scenarios:
            scenario_duration = time.perf_counter() - started
            scenario_count = len(scenarios.observe())
        return {"schema_version": 1, "environments": environments, "workers": batch.workers,
                "requested_ticks_per_environment": ticks, "actual_ticks": advanced,
                "construction_seconds": construction, "step_seconds": duration,
                "ticks_per_second": advanced / max(duration, 1e-9), "scenario_count": scenario_count,
                "scenario_construction_seconds": scenario_duration,
                "simulation_seconds_per_wall_second": advanced / (60 * environments * max(duration, 1e-9)),
                "scope": "local_cpu_headless_batch_not_live_latency"}
