from minimetro_agent.runtime import collection
"""Continuous learning targets stop at decision roots without changing raw data."""
from copy import deepcopy
from dataclasses import replace
import json
import gzip
from types import SimpleNamespace

import pytest
import torch

from minimetro_agent.artifacts import store as runs
from minimetro_agent.runtime import training as training
from minimetro_agent.contracts import Decision, plan
from minimetro_agent.runtime.collection import option_safe_prefixes
from minimetro_agent.runtime.training import TrainConfig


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

    monkeypatch.setattr(collection, "play_batch", play)
    monkeypatch.setattr(runs, "source_identity", lambda: {"source_sha256": "option-safe-fixture"})
    return calls


def test_no_valid_prefix_skips_all_learning_and_persists_cumulative_resume_ledger(
        tmp_path, monkeypatch, collected):
    def forbidden(*args, **kwargs):
        raise AssertionError("empty option-safe prefixes cannot run policy, value or auxiliary updates")

    config = TrainConfig( episodes=2, workers=2, width=8, graph_layers=0,
                         max_ticks=1, validation_every=0)
    training.train(config, directory=tmp_path)
    initial = torch.load(next((tmp_path / "checkpoints").glob("episode-000000-*.pt")), weights_only=True)
    first = torch.load(tmp_path / "checkpoint.pt", weights_only=True)
    assert not first["optimizer_state"]["state"]
    assert all(torch.equal(value, initial["model_state"][name]) for name, value in first["model_state"].items())
    assert first["learning_ledger"]["consumed_ticks"] == first["learning_ledger"]["discarded_tail_ticks"] == 2
    assert first["learning_ledger"]["used_learning_ticks"] == 0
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
