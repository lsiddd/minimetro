"""Held-out evaluation of frozen policy/value parameters."""

import statistics

from minimetro_agent.policy.loading import policy_for_model
from minimetro_agent.runtime.collection import play_batch

_policy_for_model = policy_for_model


def _calibration_episodes(model, config, seeds, stop_event, deterministic):
    """Reuse native owners and batch inference across independent held-out games."""
    engine, size = None, 0
    try:
        for start in range(0, len(seeds), config.workers):
            if stop_event is not None and stop_event.is_set():
                break
            selected = seeds[start : start + config.workers]
            if engine is not None and size != len(selected):
                engine.close()
                engine = None
            metrics, traces, engine = play_batch(
                [
                    _policy_for_model(model, seed=seed, exploration=0.0, retain_inputs=False)
                    for seed in selected
                ],
                seeds=selected,
                decision_ticks=config.decision_ticks,
                max_ticks=config.max_ticks,
                deterministic=deterministic,
                engine=engine,
                simulation_workers=config.simulation_workers,
                retain_inputs=False,
                score_only=config.algorithm in {"cem", "afterstate", "dispatch"},
                city=config.city,
                catalog_workers=config.catalog_workers,
            )
            size = len(selected)
            yield from zip(metrics, traces)
    finally:
        if engine is not None:
            engine.close()


def _calibrate_value(model, config, *, seeds, stop_event=None, deterministic=False):
    errors, zero_errors, constant_errors, targets = [], [], [], []
    scores, decisions, refused = [], 0, 0
    completed = 0
    forecasts = []
    score_only = config.algorithm in {"cem", "afterstate", "dispatch"}
    for metrics, trace in _calibration_episodes(model, config, seeds, stop_event, deterministic):
        scores.append(metrics["score"])
        decisions += metrics["decisions"]
        refused += metrics["rejected_decisions"]
        if getattr(getattr(model, "config", None), "architecture_version", 0) == 8:
            from minimetro_agent.policy.world_model import forecast_metrics

            forecasts.append(forecast_metrics(model, trace, config.decision_ticks))
        if not metrics["terminal"]:
            continue
        completed += 1
        if score_only:
            continue
        running = 0.0
        from minimetro_agent.learning.ppo import transition_reward

        for item in reversed(trace):
            duration = item.get("executed_ticks", config.decision_ticks) / config.decision_ticks
            running = transition_reward(item, config) + config.gamma**duration * running
            predicted = item["decision"].diagnostics["value"]
            errors.append((predicted - running) ** 2)
            zero_errors.append(running**2)
            constant_errors.append((float(model.return_scale) - running) ** 2)
            targets.append(running)
    better_than_baselines = False
    rmse = zero_rmse = constant_rmse = None
    if errors:
        rmse = statistics.fmean(errors) ** 0.5
        zero_rmse = statistics.fmean(zero_errors) ** 0.5
        constant_rmse = statistics.fmean(constant_errors) ** 0.5
        better_than_baselines = rmse < 0.8 * min(zero_rmse, constant_rmse)
    # A game that reaches the technical horizon completed its score@H
    # evaluation, but supplies no uncensored return for value calibration.
    evaluation_complete = bool(seeds) and len(scores) == len(seeds)
    all_terminal = evaluation_complete and completed == len(seeds)
    report = {
        "city": config.city,
        "completed_episodes": completed,
        "seeds": list(seeds),
        "evaluated_episodes": len(scores),
        "terminal_episodes": completed,
        "censored_episodes": len(scores) - completed,
        "evaluation_complete": evaluation_complete,
        "mean_score": statistics.fmean(scores) if scores else None,
        "median_score": statistics.median(scores) if scores else None,
        "score_std": statistics.pstdev(scores) if scores else None,
        "selection_score": statistics.fmean(scores) - 0.25 * statistics.pstdev(scores)
        if evaluation_complete
        else None,
        "selection_metric": "score_at_horizon",
        "score_horizon_ticks": config.max_ticks,
        "selection_statistic": "mean_minus_0.25_std",
        "scores": scores,
        "rejected_fraction": refused / max(1, decisions),
        "deterministic": deterministic,
        "decision_ticks": config.decision_ticks,
        "exploration": 0.0,
        "purpose": "validation_only_not_final_test",
    }
    if score_only:
        return {**report, "validated": False, "reason": "policy_has_no_value_estimate"}
    return {
        **report,
        **({"world_forecast": combine_forecasts(forecasts)} if forecasts else {}),
        "validated": all_terminal and better_than_baselines,
        "samples": len(errors),
        "rmse": rmse,
        "zero_predictor_rmse": zero_rmse,
        "constant_predictor_rmse": constant_rmse,
        "mean_return": statistics.fmean(targets) if targets else None,
        "gamma": config.gamma,
    }


def combine_forecasts(forecasts):
    counts = {
        name: sum(row[name] for row in forecasts) for name in ("samples", "acceptance_samples")
    }
    metrics = {}
    for name in forecasts[0]:
        if name in counts:
            continue
        count = (
            "acceptance_samples"
            if name in {"acceptance_brier", "always_accept_brier"}
            else "samples"
        )
        metrics[name] = sum(row[name] * row[count] for row in forecasts) / max(1, counts[count])
    return {**counts, **metrics, "scope": "held_out_real_transitions_before_conditioning"}


def calibrate_value(model, config, *, seeds=None, stop_event=None):
    seeds = (
        tuple(range(910001, 910001 + config.validation_episodes)) if seeds is None else tuple(seeds)
    )
    deterministic = config.validation_mode in {"deterministic", "both"}
    result = _calibrate_value(
        model, config, seeds=seeds, stop_event=stop_event, deterministic=deterministic
    )
    if config.validation_mode == "both" and not (stop_event is not None and stop_event.is_set()):
        result["stochastic"] = _calibrate_value(model, config, seeds=seeds, stop_event=stop_event)
    return result
