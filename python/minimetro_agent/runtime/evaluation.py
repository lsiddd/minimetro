"""Evaluation and paired comparisons; test seeds never select training weights."""

from __future__ import annotations

import hashlib
import io
import json
import math
import random
import statistics
import time
from dataclasses import asdict
from pathlib import Path

from minimetro_agent.artifacts.store import RunStore, atomic_json, read_jsonl
from minimetro_agent.contracts import CITIES, plan, validate_episode_horizon
from minimetro_agent.engine.native import (
    RULES_VERSION,
    NativeBatch,
    ParallelBatch,
    default_worker_count,
)
from minimetro_agent.policy.baselines import make_policy
from minimetro_agent.runtime.collection import play_episode
from minimetro_agent.runtime.planner import PlannerConfig, SampledPlanner, continuation_value_valid


def evaluate(
    *,
    agent,
    seeds,
    checkpoint=None,
    directory=None,
    decision_ticks=None,
    max_ticks=36000,
    budget_ms=None,
    use_value=True,
    realtime=False,
    deterministic=True,
    lazy_inference=True,
    record_behavior=False,
    city=None,
):
    if realtime and budget_ms is None:
        budget_ms = 200
    if realtime and record_behavior:
        raise ValueError("full behavior recording requires accelerated evaluation")
    from minimetro_agent.artifacts.checkpoints import checkpoint_bytes as read_checkpoint

    validate_episode_horizon(60 if decision_ticks is None else decision_ticks, max_ticks)
    if budget_ms is not None and (
        type(budget_ms) not in (float, int) or not math.isfinite(budget_ms) or budget_ms <= 0
    ):
        raise ValueError("budget_ms must be finite and positive")
    if budget_ms is not None and not realtime and agent != "planner":
        raise ValueError("budget_ms requires realtime evaluation or a search planner")
    seeds = list(seeds)
    if (
        not seeds
        or any(type(seed) is not int or not 0 <= seed < 2**64 for seed in seeds)
        or len(seeds) != len(set(seeds))
    ):
        raise ValueError("evaluation requires distinct unsigned 64-bit seeds")
    checkpoint_bytes = read_checkpoint(checkpoint) if checkpoint else None
    policy = None
    value_calibration = {"validated": False}
    if checkpoint_bytes is not None and agent in {"policy", "planner"}:
        from minimetro_agent.policy.loading import load_policy

        policy, payload = load_policy(io.BytesIO(checkpoint_bytes))
        value_calibration = payload.get("value_calibration", value_calibration)
        if city is None:
            city = payload.get("train_config", {}).get("city", "London")
        del payload  # optimizer and replay can be much larger than the actor
    else:
        policy = make_policy(agent, checkpoint=checkpoint)
    if city is None:
        city = "London"
    if city not in CITIES:
        raise ValueError(f"unknown city: {city}")
    if decision_ticks is None:
        decision_ticks = getattr(policy, "decision_ticks", 60)
        validate_episode_horizon(decision_ticks, max_ticks)
    if (
        hasattr(policy, "model")
        and hasattr(policy.model, "lazy_inference")
        and getattr(policy.model.config, "actor_distribution", "hierarchical") == "hierarchical"
    ):
        policy.model.lazy_inference = lazy_inference
    model = getattr(policy, "model", None)
    effective_lazy = bool(getattr(model, "lazy_inference", False))
    forecast_enabled = getattr(getattr(model, "config", None), "architecture_version", 0) == 8
    planner_config = None
    if agent == "planner":
        planner_config = PlannerConfig(
            decision_ticks=decision_ticks,
            use_value=use_value and continuation_value_valid(value_calibration),
        )
        policy = SampledPlanner(policy, config=planner_config, budget_ms=budget_ms)
    config = {
        "rules_version": RULES_VERSION,
        "agent": agent,
        "city": city,
        "seeds": list(seeds),
        "checkpoint": str(Path(checkpoint).resolve()) if checkpoint else None,
        "decision_ticks": decision_ticks,
        "max_ticks": max_ticks,
        "budget_ms": budget_ms,
        "planner": asdict(planner_config) if planner_config is not None else None,
        "value_calibration": value_calibration,
        "deterministic": deterministic,
        "lazy_inference": effective_lazy,
        "record_behavior": record_behavior,
        "evaluation_mode": "realtime" if realtime else "headless_fixed_ticks",
    }
    if checkpoint_bytes is not None:
        config["checkpoint_sha256"] = hashlib.sha256(checkpoint_bytes).hexdigest()
    store = RunStore(directory, kind="evaluate", config=config)
    results = []
    forecasts = []
    episode_runner = play_episode
    extra = {}
    if realtime:
        from minimetro_agent.runtime.realtime import play_realtime_episode

        episode_runner = play_realtime_episode
        extra["budget_ms"] = budget_ms if budget_ms is not None else 200
    else:
        extra["record_behavior"] = record_behavior
        extra["score_only"] = not forecast_enabled
    try:
        if checkpoint_bytes is not None:
            (store.path / "model.pt").write_bytes(checkpoint_bytes)
            del checkpoint_bytes
        for episode, seed in enumerate(seeds):
            inner = getattr(policy, "policy", policy)
            if hasattr(inner, "reseed"):
                inner.reseed(seed ^ 0x5A17)
            metrics, trace = episode_runner(
                policy,
                seed=seed,
                decision_ticks=decision_ticks,
                max_ticks=max_ticks,
                store=store,
                episode=episode,
                deterministic=deterministic,
                city=city,
                **extra,
            )
            results.append(metrics)
            if trace and forecast_enabled:
                from minimetro_agent.policy.world_model import forecast_metrics

                forecast = forecast_metrics(model, trace, decision_ticks)
                forecasts.append(forecast)
                store.append("forecasts.jsonl", {"seed": seed, **forecast})
            print(
                f"seed={seed} score={metrics['score']:g} terminal={metrics['terminal']} "
                f"p95_ms={metrics['decision_ms_p95']:.1f}",
                flush=True,
            )
        summary = {
            "episodes": len(results),
            "mean_score": statistics.fmean(value["score"] for value in results),
            "median_score": statistics.median(value["score"] for value in results),
            "truncated_episodes": sum(value["truncated"] for value in results),
            "total_planning_ticks": sum(value["planning_ticks"] for value in results),
        }
        if forecasts:
            from minimetro_agent.runtime.validation import combine_forecasts

            summary["world_forecast"] = combine_forecasts(forecasts)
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


def paired_comparison(
    first,
    second,
    *,
    bootstrap_samples=2000,
    seed=0,
    objective="score_until_terminal",
    horizon_ticks=None,
):
    """Compare terminal scores by default, or explicitly compare score@H.

    A fixed-horizon claim requires an explicit common H and evidence that
    every paired game either reached H or terminated naturally before H.
    """
    if objective not in {"score_until_terminal", "score_at_horizon"}:
        raise ValueError("unknown comparison objective")
    if objective == "score_at_horizon" and (type(horizon_ticks) is not int or horizon_ticks < 1):
        raise ValueError("score_at_horizon requires a positive integer horizon_ticks")

    # The unit of resampling is the scenario/seed, not decisions within a game.
    def unique(rows):
        result = {}
        for row in rows:
            if row["seed"] in result:
                raise ValueError(f"duplicate evaluation seed: {row['seed']}")
            if not math.isfinite(float(row["score"])):
                raise ValueError(f"non-finite score for seed: {row['seed']}")
            result[row["seed"]] = row
        return result

    if type(bootstrap_samples) is not int or bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be a positive integer")
    a, b = unique(first), unique(second)
    seeds = sorted(a.keys() & b.keys())
    differences = [float(b[key]["score"]) - float(a[key]["score"]) for key in seeds]
    if not differences:
        return {"conclusion": "inconclusive", "reason": "no_shared_seeds", "paired_seeds": 0}
    rng = random.Random(seed)
    samples = sorted(
        statistics.fmean(rng.choices(differences, k=len(differences)))
        for _ in range(bootstrap_samples)
    )
    lower = samples[int(0.025 * (len(samples) - 1))]
    upper = samples[int(0.975 * (len(samples) - 1))]
    truncated = any(
        row.get("truncated", row.get("terminal") is not True) or row.get("terminal") is False
        for key in seeds
        for row in (a[key], b[key])
    )

    def reached_horizon(row):
        ticks = row.get("ticks")
        return (
            type(ticks) is int
            and 0 <= ticks <= horizon_ticks
            and (ticks == horizon_ticks or row.get("terminal") is True)
        )

    horizon_complete = objective == "score_at_horizon" and all(
        reached_horizon(row) for key in seeds for row in (a[key], b[key])
    )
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
    return {
        "conclusion": conclusion,
        "reason": reason,
        "paired_seeds": len(seeds),
        "mean_score_difference": statistics.fmean(differences),
        "ci95": [lower, upper],
        "bootstrap_samples": bootstrap_samples,
        "seeds": seeds,
        "differences": differences,
        "truncated": truncated,
        "objective": objective,
        "horizon_ticks": horizon_ticks if objective == "score_at_horizon" else None,
        "horizon_complete": horizon_complete,
        "scope": "one_trained_checkpoint_not_training_seed_robustness",
    }


def compare_runs(first, second, *, output=None, objective="score_until_terminal"):
    first, second = Path(first), Path(second)
    a_manifest = json.loads((first / "manifest.json").read_text())
    b_manifest = json.loads((second / "manifest.json").read_text())
    a_config, b_config = a_manifest["config"], b_manifest["config"]
    compatibility = []
    a_rows = read_jsonl(first / "metrics.jsonl")
    b_rows = read_jsonl(second / "metrics.jsonl")
    if a_config.get("city", "London") != b_config.get("city", "London"):
        compatibility.append("different_city")
    for name, manifest, rows in (("first", a_manifest, a_rows), ("second", b_manifest, b_rows)):
        if manifest.get("kind", "evaluate") != "evaluate":
            compatibility.append(f"{name}_is_not_an_evaluation")
        city = manifest["config"].get("city", "London")
        if any(row.get("map", city) != city for row in rows):
            compatibility.append(f"{name}_recorded_city_differs")
        declared = manifest["config"].get("seeds")
        if manifest.get("status", "completed") != "completed" or (
            declared is not None and {row["seed"] for row in rows} != set(declared)
        ):
            compatibility.append(f"incomplete_{name}_evaluation")
    for key in (
        "rules_version",
        "decision_ticks",
        "max_ticks",
        "budget_ms",
        "evaluation_mode",
        "deterministic",
    ):
        if a_config.get(key) != b_config.get(key):
            compatibility.append(f"different_{key}")
    a_planner, b_planner = a_config.get("planner"), b_config.get("planner")
    if a_planner and b_planner:
        for key in ("candidates", "max_edits", "horizon_ticks", "particles", "chunk_ticks"):
            if a_planner.get(key) != b_planner.get(key):
                compatibility.append(f"different_planner_{key}")
    report = paired_comparison(
        a_rows,
        b_rows,
        objective=objective,
        horizon_ticks=a_config.get("max_ticks") if objective == "score_at_horizon" else None,
    )
    report.update(
        first=str(first.resolve()), second=str(second.resolve()), compatibility_issues=compatibility
    )
    if compatibility:
        report.update(conclusion="inconclusive", reason="incompatible_experiment_settings")
    if output:
        atomic_json(output, report)
    return report


def benchmark(*, ticks=1200, environments=2, seed=42, workers=None):
    started = time.perf_counter()
    workers = default_worker_count() if workers is None else workers
    with ParallelBatch(range(seed, seed + environments), workers=workers) as batch:
        construction = time.perf_counter() - started
        observations = batch.observe()
        initial = [int(value.get("tick", 0)) for value in observations]
        started = time.perf_counter()
        result = batch.step([plan()] * environments, ticks)
        duration = time.perf_counter() - started
        advanced = sum(
            max(0, int(value.get("tick", 0)) - tick)
            for value, tick in zip(result["observations"], initial)
        )
        started = time.perf_counter()
        with NativeBatch.scenarios(
            observations[0], list(range(1, 17)), workers=workers
        ) as scenarios:
            scenario_duration = time.perf_counter() - started
            scenario_count = len(scenarios.observe())
        return {
            "schema_version": 1,
            "environments": environments,
            "workers": batch.workers,
            "requested_ticks_per_environment": ticks,
            "actual_ticks": advanced,
            "construction_seconds": construction,
            "step_seconds": duration,
            "ticks_per_second": advanced / max(duration, 1e-9),
            "scenario_count": scenario_count,
            "scenario_construction_seconds": scenario_duration,
            "simulation_seconds_per_wall_second": advanced
            / (60 * environments * max(duration, 1e-9)),
            "scope": "local_cpu_headless_batch_not_live_latency",
        }
