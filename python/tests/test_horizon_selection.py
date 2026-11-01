from minimetro_agent.runtime import collection
"""Score@H selection never treats a technical limit as an observed defeat."""
from types import SimpleNamespace
import json
import threading

import pytest
import torch

from minimetro_agent.runtime import evaluation as evaluation
from minimetro_agent.artifacts import store as runs
from minimetro_agent.runtime import training as training
from minimetro_agent.runtime import validation as validation_module
from minimetro_agent.runtime.training import TrainConfig


def result(score, terminal, *, seed=1, horizon=600):
    metric = {"episode": 0, "seed": seed, "score": score,
              "decisions": 1, "rejected_decisions": 0,
              "terminal": terminal, "truncated": not terminal,
              "ticks": horizon // 2 if terminal else horizon}
    trace = [{"reward": score, "executed_ticks": 60,
              "decision": SimpleNamespace(diagnostics={"value": score})}]
    return metric, trace


def validation(monkeypatch, rows, *, seeds=(1, 2)):
    monkeypatch.setattr(validation_module, "_calibration_episodes", lambda *args: iter(rows))
    return validation_module._calibrate_value(SimpleNamespace(return_scale=10.0),
                                     TrainConfig(max_ticks=600), seeds=seeds)


def test_survivors_are_eligible_for_score_at_horizon_selection(monkeypatch):
    report = validation(monkeypatch, [result(100, False), result(60, False)])
    assert report["selection_score"] == 75.0
    assert report["selection_metric"] == "score_at_horizon"
    assert report["score_horizon_ticks"] == 600
    assert report["evaluation_complete"]
    assert report["evaluated_episodes"] == report["censored_episodes"] == 2
    # Preserve the legacy terminal-count field; never invent terminal returns.
    assert report["completed_episodes"] == report["terminal_episodes"] == 0
    assert not report["validated"] and report["samples"] == 0
    assert report["rmse"] is None and report["mean_return"] is None


def test_mixed_validation_uses_only_terminal_returns_for_calibration(monkeypatch):
    report = validation(monkeypatch, [result(3, True), result(1000, False)])
    assert report["selection_score"] is not None
    assert report["samples"] == 1 and report["mean_return"] == 3
    assert report["rmse"] == 0 and not report["validated"]
    assert report["terminal_episodes"] == report["censored_episodes"] == 1


def test_all_terminal_validation_can_still_calibrate_value(monkeypatch):
    report = validation(monkeypatch, [result(3, True), result(5, True)])
    assert report["validated"] and report["samples"] == 2
    assert report["selection_score"] == 3.75
    assert report["censored_episodes"] == 0


def test_stopped_validation_cannot_select_from_partial_seed_list(monkeypatch):
    stop = threading.Event()
    engine = SimpleNamespace(close=lambda: None)

    def collect(*args, **kwargs):
        stop.set()
        metric, trace = result(100, False)
        return [metric], [trace], engine

    monkeypatch.setattr(validation_module, "play_batch", collect)
    model = SimpleNamespace(return_scale=10.0, initial_state=lambda: torch.zeros(1, 8))
    report = validation_module._calibrate_value(model, TrainConfig(workers=1, max_ticks=600),
                                       seeds=(1, 2), stop_event=stop)
    assert report["evaluated_episodes"] == 1
    assert not report["evaluation_complete"]
    assert report["selection_score"] is None and not report["validated"]


def test_best_checkpoint_can_promote_survivor_and_survive_later_regression(tmp_path, monkeypatch):
    validation_rows = iter(([result(10, True)], [result(100, False)], [result(50, False)]))
    monkeypatch.setattr(validation_module, "_calibration_episodes", lambda *args: iter(next(validation_rows)))
    monkeypatch.setattr(runs, "source_identity", lambda: {"source_sha256": "horizon-fixture"})
    engine = SimpleNamespace(close=lambda: None)

    def collect(policies, *, seeds, episodes, **kwargs):
        metric, _ = result(1, False, seed=seeds[0])
        metric.update(episode=episodes[0], bootstrap_value=0.0)
        return [metric], [[]], engine

    monkeypatch.setattr(collection, "play_batch", collect)
    training.train(TrainConfig(episodes=2, workers=1, width=8, graph_layers=0,
                                validation_every=1, validation_episodes=1,
                               max_ticks=600), directory=tmp_path)
    best = torch.load(tmp_path / "best.pt", map_location="cpu", weights_only=True)
    latest = torch.load(tmp_path / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert best["completed_episodes"] == 1 and latest["completed_episodes"] == 2
    assert best["best_validation"]["mean_score"] == 100
    assert best["best_validation"]["validation_episodes"] == 1
    assert best["best_validation"]["terminal_episodes"] == 0
    assert not best["value_calibration"]["validated"]
    assert latest["best_validation"] == best["best_validation"]


def paired_rows(horizon=600):
    first = [result(10, True, seed=seed, horizon=horizon)[0] for seed in range(10)]
    second = [result(100, False, seed=seed, horizon=horizon)[0] for seed in range(10)]
    return first, second


def test_score_at_horizon_claim_does_not_claim_uncensored_return_gain():
    first, second = paired_rows()
    default = evaluation.paired_comparison(first, second, bootstrap_samples=100)
    assert default["conclusion"] == "inconclusive"
    report = evaluation.paired_comparison(first, second, bootstrap_samples=100,
                                          objective="score_at_horizon", horizon_ticks=600)
    assert report["conclusion"] == "improved" and report["ci95"] == [90, 90]
    assert report["horizon_complete"] and report["truncated"]
    assert report["objective"] == "score_at_horizon" and report["horizon_ticks"] == 600


@pytest.mark.parametrize("bad_ticks", [None, 599, 601])
def test_score_at_horizon_requires_each_survivor_to_reach_the_same_horizon(bad_ticks):
    first, second = paired_rows()
    second[0]["ticks"] = bad_ticks
    report = evaluation.paired_comparison(first, second, bootstrap_samples=100,
                                          objective="score_at_horizon", horizon_ticks=600)
    assert report["conclusion"] == "inconclusive"
    assert report["reason"] == "incomplete_or_unknown_fixed_horizon"


def test_score_at_horizon_requires_explicit_horizon():
    with pytest.raises(ValueError, match="horizon_ticks"):
        evaluation.paired_comparison(*paired_rows(), objective="score_at_horizon")


@pytest.mark.parametrize("second_horizon", [600, 1200])
def test_compare_runs_checks_horizon_compatibility(tmp_path, second_horizon):
    first, _ = paired_rows()
    _, second = paired_rows(second_horizon)
    directories = [tmp_path / "first", tmp_path / "second"]
    for directory, horizon, rows in zip(directories, (600, second_horizon), (first, second)):
        directory.mkdir()
        manifest = {"config": {"max_ticks": horizon},
                    "environment": {"source_sha256": "horizon-fixture"}}
        (directory / "manifest.json").write_text(json.dumps(manifest))
        (directory / "metrics.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
    report = evaluation.compare_runs(*directories, objective="score_at_horizon")
    assert report["conclusion"] == ("improved" if second_horizon == 600 else "inconclusive")
    if second_horizon != 600:
        assert "different_max_ticks" in report["compatibility_issues"]
