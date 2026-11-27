import json
import threading
from types import SimpleNamespace

import pytest
import torch
from minimetro_agent.runtime import collection
from minimetro_agent.runtime import evaluation as evaluation
from minimetro_agent.runtime import training as training
from minimetro_agent.runtime import validation as validation_module
from minimetro_agent.runtime.training import TrainConfig


@pytest.mark.parametrize("max_ticks", [-1, 0, 1.5, True])
def test_evaluation_rejects_invalid_horizon_before_creating_run(tmp_path, max_ticks):
    directory = tmp_path / "evaluation"
    with pytest.raises(ValueError, match="max_ticks must be a positive integer"):
        evaluation.evaluate(agent="heuristic", seeds=[42], directory=directory, max_ticks=max_ticks)
    assert not directory.exists()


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


@pytest.mark.parametrize(("second_horizon", "same_rules", "issues"), [
    (600, True, []),
    (1200, True, ["different_max_ticks"]),
    (600, False, ["different_rules_version"]),
])
def test_compare_runs_checks_horizon_and_rules(tmp_path, second_horizon, same_rules, issues):
    first, _ = paired_rows()
    _, second = paired_rows(second_horizon)
    directories = [tmp_path / "first", tmp_path / "second"]
    rules = evaluation.RULES_VERSION
    for directory, horizon, rules_version, rows in zip(
        directories, (600, second_horizon), (rules, rules if same_rules else rules + 1), (first, second)
    ):
        directory.mkdir()
        manifest = {"config": {"max_ticks": horizon, "rules_version": rules_version}}
        if directory == directories[1]:
            manifest["config"]["city"] = "London"  # The older first manifest omitted its city.
        (directory / "manifest.json").write_text(json.dumps(manifest))
        (directory / "metrics.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
    report = evaluation.compare_runs(*directories, objective="score_at_horizon")
    assert report["conclusion"] == ("inconclusive" if issues else "improved")
    assert report["compatibility_issues"] == issues


def test_partial_evaluation_cannot_win_by_omitting_requested_games(tmp_path):
    first, second = paired_rows()
    directories = [tmp_path / "first", tmp_path / "second"]
    for directory, rows in zip(directories, (first, second)):
        directory.mkdir()
        manifest = {"kind": "evaluate", "status": "completed", "config": {
            "max_ticks": 600, "seeds": list(range(11 if directory == directories[1] else 10)),
        }}
        (directory / "manifest.json").write_text(json.dumps(manifest))
        (directory / "metrics.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
    report = evaluation.compare_runs(*directories, objective="score_at_horizon")
    assert report["paired_seeds"] == 10 and report["ci95"] == [90, 90]
    assert report["conclusion"] == "inconclusive"
    assert report["compatibility_issues"] == ["incomplete_second_evaluation"]


@pytest.mark.parametrize(("override", "expected"), [(None, 300), (60, 60)])
def test_checkpoint_evaluation_inherits_or_overrides_training_interval(
    tmp_path, monkeypatch, override, expected
):
    from minimetro_agent.policy.loading import ModelConfig, build_model, model_payload

    checkpoint = tmp_path / "trained.pt"
    torch.save({"schema_version": 2, "train_config": {"decision_ticks": 300},
                **model_payload(build_model(ModelConfig(width=8, graph_layers=0)))}, checkpoint)

    def play(policy, *, decision_ticks, **kwargs):
        assert decision_ticks == expected
        return {"score": 4, "truncated": False, "terminal": True,
                "planning_ticks": 0, "decision_ms_p95": 1}, []

    monkeypatch.setattr(evaluation, "play_episode", play)
    directory = evaluation.evaluate(agent="policy", checkpoint=checkpoint, seeds=[8],
                                    directory=tmp_path / "run", decision_ticks=override)
    assert json.loads((directory / "manifest.json").read_text())["config"]["decision_ticks"] == expected


@pytest.mark.parametrize("options", [
    {"decision_ticks": True}, {"decision_ticks": 1.5}, {"decision_ticks": 0},
    {"decision_ticks": 1_000_001, "max_ticks": 1_000_001}, {"realtime": True, "budget_ms": -1}, {"budget_ms": float("nan")},
    {"budget_ms": 10},
])
def test_evaluation_validates_decision_parameters_before_creating_run(tmp_path, options):
    run = tmp_path / "run"
    with pytest.raises(ValueError):
        evaluation.evaluate(agent="random", seeds=[1], directory=run, **options)
    assert not run.exists()
