from minimetro_agent.runtime import collection
"""Exact consumed budgets, safe final prefixes and full-state continuation.

The tiny collector is a control-loop fixture, not a Mini Metro performance
experiment. It uses the actual policy, optimizer and production checkpointing.
"""
from copy import deepcopy
from dataclasses import replace
import json
import threading
from types import SimpleNamespace

import pytest
import torch

from minimetro_agent import cli
from minimetro_agent.artifacts import store as runs
from minimetro_agent.runtime import training as training
from minimetro_agent.runtime.collection import record_feedback
from minimetro_agent.runtime.training import TrainConfig


def observation():
    return {"tick": 0, "score": 0., "terminal": False, "elapsed_seconds": 0.,
            "stations": [{"id": 1, "x": 0., "y": 0., "shape": "Circle", "queue": [], "pressure": 0.},
                         {"id": 2, "x": 100., "y": 0., "shape": "Triangle", "queue": [], "pressure": 0.}],
            "lines": [{"index": 0, "stops": [], "closed": False}], "trains": [],
            "stock": {"locomotives": 1, "carriages": 0, "tunnels": 0, "interchanges": 0, "unlocked_lines": 1}}


@pytest.fixture
def collector(monkeypatch):
    state = SimpleNamespace(calls=[], stop_after=None, stop_event=threading.Event())

    def play(policies, *, seeds, episodes, max_ticks, engine=None, store=None, **kwargs):
        engine = engine or SimpleNamespace(close=lambda: None)
        state.calls.append({"size": len(policies), "cap": max_ticks, "seeds": list(seeds)})
        metrics, traces = [], []
        for policy, seed, episode in zip(policies, seeds, episodes):
            policy.reset()
            policy.available_candidates = lambda _obs: [{"type": "plan", "actions": [{"type": "wait"}],
                                                          "family": "wait", "duration": 4, "grammar_version": 1}]
            before = observation()
            decision = policy.act(before)
            ticks = min(3, max_ticks)
            terminal = ticks == 3
            reward = float(1 + seed % 3)
            after = {**deepcopy(before), "tick": ticks, "score": reward,
                     "elapsed_seconds": ticks / 60, "terminal": terminal}
            outcome = {"accepted": True}
            record_feedback(policy, before, decision, after, outcome, ticks)
            metric = {"episode": episode, "seed": seed, "ticks": ticks, "tick": ticks,
                      "score": reward, "elapsed_seconds": ticks / 60,
                      "terminal": terminal, "truncated": not terminal,
                      "bootstrap_value": 0. if terminal else policy.value(after)}
            traces.append([{"observation": before, "next_observation": after, "decision": decision,
                            "reward": reward, "executed_ticks": ticks, "teacher": None, "rejected": False}])
            metrics.append(metric)
            if store:
                file = f"episodes/{episode:06d}.jsonl"
                store.append(file, {"type": "episode", "seed": seed, "schema_version": 1})
                store.append(file, {"type": "result", **metric})
                store.append("metrics.jsonl", metric)
        if state.stop_after is not None and len(state.calls) >= state.stop_after:
            state.stop_event.set()
        return metrics, traces, engine

    monkeypatch.setattr(collection, "play_batch", play)
    monkeypatch.setattr(runs, "source_identity", lambda: {"source_sha256": "tick-budget-fixture"})
    return state


def config(budget=19):
    return TrainConfig( episodes=1, training_tick_budget=budget,
                       workers=2, width=8, graph_layers=0, decision_ticks=1, max_ticks=10,
                       ppo_epochs=1,
                        validation_every=0)


def checkpoint(directory):
    return torch.load(directory / "checkpoint.pt", weights_only=True, map_location="cpu")


def assert_nested_equal(first, second):
    if isinstance(first, torch.Tensor):
        assert torch.equal(first, second)
    elif isinstance(first, dict):
        assert first.keys() == second.keys()
        for key in first:
            assert_nested_equal(first[key], second[key])
    elif isinstance(first, (list, tuple)):
        assert len(first) == len(second)
        for a, b in zip(first, second):
            assert_nested_equal(a, b)
    else:
        assert first == second


def test_budget_ignores_default_episode_limit_and_censors_only_final_unsafe_prefix(tmp_path, collector):
    training.train(config(), directory=tmp_path)
    payload = checkpoint(tmp_path)
    assert payload["completed_episodes"] == 7 > config().episodes
    assert [row["cap"] for row in collector.calls] == [10, 10, 10, 10, 7, 4, 1]
    ledger = payload["learning_ledger"]
    assert ledger["consumed_ticks"] == 19
    assert ledger["used_learning_ticks"] == 18 and ledger["discarded_tail_ticks"] == 1
    assert ledger["skipped_learning_batches"] == 1
    final = runs.read_jsonl(tmp_path / "learning.jsonl")[-1]
    assert final["optimizer_steps"] == 0 and final["value_samples"] == 0
    assert json.loads((tmp_path / "manifest.json").read_text())["status"] == "completed"


def test_interrupted_same_budget_resume_preserves_optimizer_rng_and_future_batches(tmp_path, collector):
    uninterrupted, resumed = tmp_path / "whole", tmp_path / "resumed"
    training.train(config(31), directory=uninterrupted)
    expected_batches = deepcopy(collector.calls)
    collector.calls.clear()
    collector.stop_after = 1
    training.train(config(31), directory=resumed, stop_event=collector.stop_event)
    saved = checkpoint(resumed)
    assert saved["learning_ledger"]["consumed_ticks"] == 6
    collector.stop_after = None
    collector.stop_event.clear()
    training.train(config(31), resume=resumed, stop_event=collector.stop_event)
    assert collector.calls == expected_batches
    actual, expected = checkpoint(resumed), checkpoint(uninterrupted)
    for key in ("model_state", "optimizer_state", "torch_rng", "numpy_rng", "python_rng", "learning_ledger"):
        assert_nested_equal(actual[key], expected[key])


def test_completed_budget_can_extend_without_resetting_optimizer(tmp_path, collector):
    training.train(config(), directory=tmp_path)
    before = checkpoint(tmp_path)
    calls = len(collector.calls)
    training.train(config(), resume=tmp_path)
    unchanged = checkpoint(tmp_path)
    assert len(collector.calls) == calls
    for key in ("model_state", "optimizer_state", "torch_rng", "numpy_rng", "python_rng", "learning_ledger"):
        assert_nested_equal(before[key], unchanged[key])
    training.train(replace(config(), training_tick_budget=31), resume=tmp_path)
    after = checkpoint(tmp_path)
    assert after["learning_ledger"]["consumed_ticks"] == 31
    assert after["optimizer_state"]["state"]
    old_step = max(float(item["step"]) for item in before["optimizer_state"]["state"].values())
    new_step = max(float(item["step"]) for item in after["optimizer_state"]["state"].values())
    assert new_step > old_step


def test_unknown_prior_ticks_and_budget_reduction_fail_before_mutating_manifest(tmp_path, collector):
    training.train(config(), directory=tmp_path)
    before = (tmp_path / "manifest.json").read_bytes()
    with pytest.raises(ValueError, match="budget|consumed"):
        training.train(replace(config(), training_tick_budget=18), resume=tmp_path)
    assert (tmp_path / "manifest.json").read_bytes() == before
    payload = checkpoint(tmp_path)
    payload["learning_ledger"]["prior_usage_unknown"] = True
    torch.save(payload, tmp_path / "checkpoint.pt")
    with pytest.raises(ValueError, match="digest mismatch"):
        training.train(replace(config(), training_tick_budget=31), resume=tmp_path)
    assert (tmp_path / "manifest.json").read_bytes() == before


def test_explicit_duration_switch_does_not_keep_a_hidden_resume_tick_budget(tmp_path):
    cfg = config()
    from dataclasses import asdict
    from minimetro_agent.artifacts.checkpoints import CheckpointStore
    CheckpointStore(tmp_path).commit({"schema_version": 2, "completed_episodes": 0, "train_config": asdict(cfg)})
    assert cli.resolve_training_config({"episodes": 12}, resume=tmp_path).training_tick_budget is None
    assert cli.resolve_training_config({"forever": True}, resume=tmp_path).training_tick_budget is None
    limited = cli.resolve_training_config({"training_tick_budget": 31}, resume=tmp_path)
    assert limited.training_tick_budget == 31 and not limited.forever
    with pytest.raises(SystemExit):
        cli.parser().parse_args(["train", "--episodes", "12", "--training-tick-budget", "31"])
