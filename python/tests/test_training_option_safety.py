"""Continuous learning targets stop at decision roots without changing raw data."""
from copy import deepcopy
from dataclasses import replace
import json
import gzip
from types import SimpleNamespace

import pytest
import torch

from minimetro_agent import runs, training
from minimetro_agent.contracts import Decision, plan
from minimetro_agent.episodes import option_safe_prefixes
from minimetro_agent.training import TrainConfig


def transition(tick, executed=60, *, duration=1):
    return {"observation": {"tick": tick, "score": tick / 60, "elapsed_seconds": tick / 60},
            "next_observation": {"tick": tick + executed, "score": (tick + executed) / 60},
            "executed_ticks": executed, "reward": executed / 60, "teacher": None,
            "decision": Decision(plan(), {"duration": duration},
                                 {"catalog": [{"type": "plan", "actions": [{"type": "wait"}],
                                               "family": "wait", "duration": length, "grammar_version": 1}
                                              for length in (1, 4)],
                                  "action_index": int(duration == 4), "value": 7.0,
                                  "log_probability": -1.0})}


def result(ticks, terminal=False, *, seed=42, episode=0):
    return {"seed": seed, "episode": episode, "ticks": ticks, "tick": ticks,
            "score": ticks / 60, "elapsed_seconds": ticks / 60,
            "terminal": terminal, "truncated": not terminal, "bootstrap_value": 10000.0}


def cutoff(trace, metric, cap=300):
    return option_safe_prefixes([trace], [metric], cap=cap, decision_ticks=60,
                                model=SimpleNamespace(potential=lambda observation: -3.0))


def test_predictable_cutoff_ignores_selected_duration_and_future_terminal():
    prefix = [transition(0), transition(60)]
    short = prefix + [transition(120), transition(180), transition(240)]
    long = prefix + [transition(120, 180, duration=4)]
    a, a_metrics, a_usage = cutoff(short, result(300))
    b, b_metrics, b_usage = cutoff(long, result(300, terminal=True))
    assert a == b == [prefix]
    assert a_metrics == b_metrics
    assert a_metrics[0]["terminal"] is False and a_metrics[0]["truncated"] is True
    assert a_usage["used_learning_ticks"] == b_usage["used_learning_ticks"] == 120
    assert a_usage["discarded_tail_ticks"] == b_usage["discarded_tail_ticks"] == 180


def test_prefix_bootstrap_restores_score_units_and_does_not_touch_raw_result():
    trace, metric = [transition(0), transition(60), transition(120)], result(180, terminal=True)
    original = deepcopy(metric)
    prefixes, metrics, usage = cutoff(trace, metric)
    assert prefixes[0][-1]["next_observation"]["tick"] == 120
    assert metrics[0]["ticks"] == 120 and metrics[0]["score"] == 2
    assert metrics[0]["bootstrap_value"] == 4
    assert metrics[0]["bootstrap_value"] - (-3) == 7
    assert usage["consumed_ticks"] == usage["used_learning_ticks"] + usage["discarded_tail_ticks"] == 180
    assert metric == original and len(trace) == 3


def test_empty_prefixes_keep_episode_alignment_and_are_explicit_in_usage():
    prefixes, metrics, usage = cutoff([transition(0, 1)], result(1), cap=1)
    assert prefixes == [[]] and len(metrics) == 1
    assert usage["used_learning_ticks"] == 0 and usage["discarded_tail_ticks"] == 1
    assert usage["used_learning_decisions"] == 0 and usage["raw_decisions"] == 1


@pytest.mark.parametrize("coefficient", [-1, float("nan"), float("inf")])
def test_training_shaping_coefficient_is_finite_and_nonnegative(coefficient):
    with pytest.raises(ValueError, match="shaping_coefficient|finite"):
        TrainConfig(shaping_coefficient=coefficient)


@pytest.fixture
def collected(monkeypatch):
    calls = []

    def play(policies, *, seeds, episodes, max_ticks, engine=None, **kwargs):
        engine = engine or SimpleNamespace(close=lambda: None)
        traces = [[transition(0, max_ticks)] for _ in policies]
        metrics = [result(max_ticks, seed=seed, episode=episode)
                   for seed, episode in zip(seeds, episodes)]
        calls.append({"metrics": metrics, "traces": traces})
        return metrics, traces, engine

    monkeypatch.setattr(training, "play_batch", play)
    monkeypatch.setattr(runs, "source_identity", lambda: {"source_sha256": "option-safe-fixture"})
    return calls


@pytest.mark.parametrize("algorithm", ["ppo", "hybrid"])
def test_no_valid_prefix_skips_all_learning_and_persists_cumulative_resume_ledger(
        tmp_path, monkeypatch, collected, algorithm):
    def forbidden(*args, **kwargs):
        raise AssertionError("empty option-safe prefixes cannot run policy, value or auxiliary updates")

    monkeypatch.setattr(training, "fit_batch", forbidden)
    monkeypatch.setattr("minimetro_agent.hybrid.fit_hybrid", forbidden)
    config = TrainConfig(algorithm=algorithm, episodes=2, workers=2, width=8, graph_layers=0,
                         max_ticks=1, validation_every=0, search=False, auxiliary_updates=2)
    training.train(config, directory=tmp_path)
    initial = torch.load(tmp_path / "checkpoints/episode-000000.pt", weights_only=True)
    first = torch.load(tmp_path / "checkpoint.pt", weights_only=True)
    assert not first["optimizer_state"]["state"]
    assert all(torch.equal(value, initial["model_state"][name]) for name, value in first["model_state"].items())
    assert first["learning_ledger"]["consumed_ticks"] == first["learning_ledger"]["discarded_tail_ticks"] == 2
    assert first["learning_ledger"]["used_learning_ticks"] == 0
    if algorithm == "hybrid":
        assert first["replay_state"]["entries"] == []
    training.train(replace(config, episodes=4), resume=tmp_path)
    resumed = torch.load(tmp_path / "checkpoint.pt", weights_only=True)
    assert resumed["completed_episodes"] == 4
    assert resumed["learning_ledger"]["consumed_ticks"] == 4
    assert resumed["learning_ledger"]["collection_batches"] == resumed["learning_ledger"]["skipped_learning_batches"] == 2
    assert resumed["learning_ledger"]["used_learning_ticks"] == 0
    assert all(row["metrics"][0]["ticks"] == 1 for row in collected)
    rows = runs.read_jsonl(tmp_path / "learning.jsonl")
    assert len(rows) == 4 and all(row["learning_usage"]["discarded_tail_ticks"] == 1 for row in rows)
    assert rows[-1]["value_samples"] == rows[-1]["optimizer_steps"] == 0


def test_resume_legacy_checkpoint_keeps_rng_and_marks_unmeasured_prior_usage(tmp_path, collected):
    config = TrainConfig(episodes=2, workers=2, width=8, graph_layers=0, max_ticks=1,
                         search=False, validation_every=0)
    training.train(config, directory=tmp_path)
    old = torch.load(tmp_path / "checkpoint.pt", weights_only=True)
    old.pop("learning_ledger")
    old["train_config"].pop("shaping_coefficient")
    old["model_config"].pop("shaping_coefficient")
    torch.save(old, tmp_path / "checkpoint.pt")
    training.train(replace(config, episodes=4), resume=tmp_path)
    resumed = torch.load(tmp_path / "checkpoint.pt", weights_only=True)
    assert resumed["learning_ledger"]["prior_completed_episodes"] == 2
    assert resumed["learning_ledger"]["prior_usage_unknown"]
    assert resumed["learning_ledger"]["consumed_ticks"] == 2
    assert resumed["optimizer_state"] == old["optimizer_state"]
    assert torch.equal(resumed["torch_rng"], old["torch_rng"])  # no learner RNG consumed


def test_checkpoint_shaping_mismatch_fails_before_mutating_run(tmp_path, collected):
    config = TrainConfig(episodes=2, workers=2, width=8, graph_layers=0, max_ticks=1,
                         search=False, validation_every=0, shaping_coefficient=0.0)
    training.train(config, directory=tmp_path)
    payload = torch.load(tmp_path / "checkpoint.pt", weights_only=True)
    payload["model_config"]["shaping_coefficient"] = 1.0
    torch.save(payload, tmp_path / "checkpoint.pt")
    manifest = (tmp_path / "manifest.json").read_bytes()
    with pytest.raises(ValueError, match="shaping_coefficient"):
        training.train(replace(config, episodes=4), resume=tmp_path)
    assert (tmp_path / "manifest.json").read_bytes() == manifest


def test_hybrid_replay_and_fresh_targets_use_the_same_safe_prefix(tmp_path, monkeypatch):
    observed = []
    raw_trace, raw_metric = [transition(0), transition(60), transition(120)], result(180, terminal=True)

    def collect(policies, *, seeds, episodes, **kwargs):
        raw_metric.update(seed=seeds[0], episode=episodes[0])
        return [raw_metric], [raw_trace], SimpleNamespace(close=lambda: None)

    def fit(model, optimizer, traces, metrics, config, replay, **kwargs):
        observed.append((traces, metrics))
        assert len(traces) == len(metrics) == 1 and len(traces[0]) == 2
        assert metrics[0]["ticks"] == 120 and metrics[0]["score"] == 2
        assert not metrics[0]["terminal"] and metrics[0]["bootstrap_value"] == 7
        return {"optimizer_steps": 0, "value_samples": 2, "teacher_samples": 0}

    monkeypatch.setattr(training, "play_batch", collect)
    monkeypatch.setattr(runs, "source_identity", lambda: {"source_sha256": "option-safe-fixture"})
    monkeypatch.setattr("minimetro_agent.hybrid.fit_hybrid", fit)
    training.train(TrainConfig(algorithm="hybrid", episodes=1, workers=1, width=8, graph_layers=0,
                               max_ticks=300, validation_every=0, search=False), directory=tmp_path)
    checkpoint = torch.load(tmp_path / "checkpoint.pt", weights_only=True)
    entry = checkpoint["replay_state"]["entries"][0]
    with gzip.open(tmp_path / "replay" / entry["file"], "rt") as stream:
        archived = json.load(stream)
    assert len(archived["rows"]) == 2 and not archived["terminal"]
    assert archived["final_observation"]["tick"] == 120 and archived["score"] == 2
    assert raw_metric["ticks"] == 180 and raw_metric["terminal"] and len(raw_trace) == 3
    row = runs.read_jsonl(tmp_path / "learning.jsonl")[0]
    assert row["score"] == 3 and row["learning_usage"]["used_learning_ticks"] == 120
    assert checkpoint["learning_ledger"]["consumed_ticks"] == 180
    assert checkpoint["learning_ledger"]["used_learning_ticks"] == 120
    assert checkpoint["learning_ledger"]["discarded_tail_ticks"] == 60
