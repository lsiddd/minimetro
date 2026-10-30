"""Deadline censoring is decided before the action, not by its duration/outcome."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from minimetro_agent.contracts import Decision, plan

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/pilot_learning.py"
SPEC = importlib.util.spec_from_file_location("pilot_option_boundaries", SCRIPT)
pilot = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pilot)


def transition(tick, executed=60, *, duration=1, durations=(1, 4)):
    catalog = [{"duration": value} for value in durations]
    return {"observation": {"tick": tick, "score": tick / 60, "elapsed_seconds": tick / 60},
            "next_observation": {"tick": tick + executed, "score": (tick + executed) / 60},
            "executed_ticks": executed, "reward": executed / 60,
            "decision": Decision(plan(), {"duration": duration},
                                 {"catalog": catalog, "action_index": durations.index(duration), "value": 7.0})}


def metric(ticks, *, terminal=False):
    return {"seed": 42, "episode": 0, "ticks": ticks, "tick": ticks,
            "score": ticks / 60, "elapsed_seconds": ticks / 60,
            "terminal": terminal, "truncated": not terminal, "bootstrap_value": 9999.0}


def retain(trace, result, *, cap=300):
    return pilot.learning_prefixes([trace], [result], cap=cap, decision_ticks=60,
                                   model=SimpleNamespace(potential=lambda observation: -3.0))


def test_short_and_long_selected_actions_retain_the_same_predictable_prefix():
    shared = [transition(0), transition(60)]
    short = shared + [transition(120), transition(180), transition(240)]
    long = shared + [transition(120, 180, duration=4)]
    first, first_metrics, first_usage = retain(short, metric(300))
    second, second_metrics, second_usage = retain(long, metric(300))
    assert first == second == [shared]
    assert first_metrics == second_metrics
    assert first_usage["used_learning_ticks"] == second_usage["used_learning_ticks"] == 120
    assert first_usage["discarded_tail_ticks"] == second_usage["discarded_tail_ticks"] == 180
    assert first_usage["prefixes"][0]["cutoff_tick"] == 120


def test_natural_terminal_after_cutoff_does_not_rescue_outcome_dependent_suffix():
    shared = [transition(0), transition(60)]
    traces, metrics, usage = retain(shared + [transition(120)], metric(180, terminal=True))
    assert traces == [shared]
    assert metrics[0]["terminal"] is False and metrics[0]["truncated"] is True
    assert metrics[0]["ticks"] == metrics[0]["tick"] == 120
    assert metrics[0]["score"] == metrics[0]["elapsed_seconds"] == 2
    assert usage["discarded_tail_ticks"] == 60


def test_bootstrap_uses_frozen_shaped_root_value_and_restores_raw_units():
    traces, metrics, _ = retain([transition(0), transition(60), transition(120)], metric(180))
    assert traces[0][-1]["next_observation"]["tick"] == 120
    assert metrics[0]["bootstrap_value"] == 7.0 - 3.0
    # fit_batch's subtraction of Phi must recover the frozen SHAPED root V.
    assert metrics[0]["bootstrap_value"] - (-3.0) == 7.0
    assert metrics[0]["bootstrap_value"] != 9999.0


def test_safe_option_completion_at_exact_bound_is_retained():
    trace = [transition(0, 240, duration=4)]
    traces, metrics, usage = retain(trace, metric(240), cap=240)
    assert traces == [trace] and metrics == [metric(240)]
    assert usage["used_learning_ticks"] == 240 and usage["discarded_tail_ticks"] == 0


def test_bound_comes_from_all_recorded_actions_not_a_hardcoded_duration():
    trace = [transition(0, 300, duration=1, durations=(1, 8))]
    traces, metrics, usage = retain(trace, metric(300))
    assert traces == metrics == []
    assert usage["used_learning_ticks"] == 0 and usage["discarded_tail_ticks"] == 300


def test_one_tick_tail_has_no_eligible_learning_prefix():
    traces, metrics, usage = retain([transition(0, 1)], metric(1), cap=1)
    assert traces == metrics == []
    assert usage["used_learning_ticks"] == usage["used_learning_decisions"] == 0
    assert usage["discarded_tail_ticks"] == 1


def test_original_observed_metrics_and_trajectory_are_immutable():
    trace, observed = [transition(0), transition(60), transition(120)], metric(180, terminal=True)
    original_length, original_metric = len(trace), dict(observed)
    retain(trace, observed)
    assert len(trace) == original_length and observed == original_metric


@pytest.mark.parametrize("duration", [0, -1, 1.5])
def test_invalid_catalog_duration_is_rejected(duration):
    with pytest.raises(ValueError, match="positive integer"):
        retain([transition(0, durations=(duration,), duration=duration)], metric(60))


def test_one_tick_final_batch_skips_all_learning_even_when_replay_has_history(tmp_path, monkeypatch):
    archived, updates = [], []

    class FixtureModel(torch.nn.Linear):
        def __init__(self, config):
            super().__init__(1, 1)
            self.config = config

        def potential(self, observation):
            return -3.0

    def collect(policies, *, seeds, episodes, max_ticks, engine=None, **kwargs):
        engine = engine or SimpleNamespace(close=lambda: None)
        metrics, traces = [], []
        for seed, episode in zip(seeds, episodes):
            row = metric(max_ticks)
            row.update(seed=seed, episode=episode)
            metrics.append(row)
            traces.append([transition(0, max_ticks, duration=4 if max_ticks == 240 else 1)])
        return metrics, traces, engine

    def update(model, optimizer, traces, metrics, config, replay):
        updates.append(sum(row["ticks"] for row in metrics))
        assert len(archived) == 2
        return {"optimizer_steps": 1, "auxiliary_steps": 2}

    monkeypatch.setattr(pilot, "assert_sources_unchanged", lambda source: None)
    monkeypatch.setattr(pilot, "build_model", FixtureModel)
    monkeypatch.setattr(pilot, "NeuralPolicy", lambda *args, **kwargs: SimpleNamespace())
    monkeypatch.setattr(pilot, "DiverseReplay", lambda *args, **kwargs: SimpleNamespace(
        add=lambda trace, metric, **kw: archived.append((trace, metric))))
    monkeypatch.setattr(pilot, "play_batch", collect)
    monkeypatch.setattr(pilot, "fit_hybrid", update)
    _, report = pilot.train_arm(tmp_path / "arm", pilot.TrainConfig(workers=2, max_ticks=240),
                                 tick_budget=481, excluded_seeds=set(), source={})
    assert updates == [480] and len(archived) == 2
    assert report["consumed_ticks"] == 481
    assert report["used_learning_ticks"] == 480 and report["discarded_tail_ticks"] == 1
    assert report["skipped_learning_batches"] == 1
    curve = [json.loads(line) for line in (tmp_path / "arm/curve.jsonl").read_text().splitlines()]
    assert curve[-1]["health"]["optimizer_steps"] == curve[-1]["health"]["auxiliary_steps"] == 0
