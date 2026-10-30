"""Resume may extend a technical cutoff without resetting the learner.

The collector is a tiny control fixture; it performs no simulator rollout and
these tests are not a Mini Metro playing-strength experiment.
"""
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import pytest

from minimetro_agent import cli, runs, training

from test_training_tick_budget import (assert_nested_equal, checkpoint, collector,  # noqa: F401
                                       config as budget_config)


def config():
    return replace(budget_config(None), episodes=1, workers=1, max_ticks=600,
                   gamma=1., validation_every=1, validation_episodes=1)


@pytest.fixture
def validation(monkeypatch):
    calls = []

    def report(model, cfg, **kwargs):
        calls.append(cfg.max_ticks)
        score = 1000. if cfg.max_ticks == 600 else 1.
        return {"validated": True, "selection_score": score, "mean_score": score,
                "score_std": 0., "selection_metric": "score_at_horizon",
                "score_horizon_ticks": cfg.max_ticks, "completed_episodes": 1,
                "evaluated_episodes": 1, "terminal_episodes": 1}

    monkeypatch.setattr(training, "calibrate_value", report)
    return calls


def manifest(directory):
    return json.loads((directory / "manifest.json").read_text())


def test_completed_resume_extends_horizon_preserving_full_state_and_old_artifact_bytes(
        tmp_path, collector, validation):
    before_cfg = config()
    training.train(before_cfg, directory=tmp_path)
    before = checkpoint(tmp_path)
    previous_checkpoint = (tmp_path / "checkpoint.pt").read_bytes()
    previous_best = (tmp_path / "best.pt").read_bytes()
    versioned = tmp_path / manifest(tmp_path)["checkpoint"]
    versioned_bytes = versioned.read_bytes()
    collection_calls = len(collector.calls)
    validation_calls = list(validation)
    assert before["optimizer_state"]["state"]

    cfg = replace(before_cfg, max_ticks=108000)
    training.train(cfg, resume=tmp_path)
    after = checkpoint(tmp_path)
    assert len(collector.calls) == collection_calls and validation == validation_calls
    for field in ("model_state", "optimizer_state", "torch_rng", "numpy_rng", "python_rng",
                  "replay_state", "prediction_calibration", "learning_ledger"):
        assert_nested_equal(before[field], after[field])
    assert after["completed_episodes"] == before["completed_episodes"] == 1
    assert after["train_config"]["max_ticks"] == 108000
    assert after["train_config"]["gamma"] == before["train_config"]["gamma"] == 1.
    assert after["value_calibration"]["reason"] == "collection_horizon_extended"
    assert not after["value_calibration"]["validated"] and after["best_validation"] is None
    assert versioned.read_bytes() == versioned_bytes

    state = manifest(tmp_path)
    assert state["execution_changes"][-1]["changes"] == {"max_ticks": {"before": 600, "after": 108000}}
    assert "best_checkpoint" not in state and "best_validation" not in state
    assert not (tmp_path / "best.pt").exists()
    history = state["horizon_changes"][-1]
    assert history["checkpoint_committed"]
    assert history["previous_value_calibration"] == before["value_calibration"]
    assert history["previous_best_validation"] == before["best_validation"]
    for name, expected in (("previous_checkpoint", previous_checkpoint), ("previous_best_checkpoint", previous_best)):
        reference = history[name]
        assert (tmp_path / reference["path"]).read_bytes() == expected
        assert reference["sha256"] == hashlib.sha256(expected).hexdigest()
    assert cli.resolve_training_config({}, resume=tmp_path).max_ticks == 108000

    # A second no-op resume retains the persisted cap and does not archive/reset again.
    saved_bytes = (tmp_path / "checkpoint.pt").read_bytes()
    training.train(cfg, resume=tmp_path)
    assert len(manifest(tmp_path)["horizon_changes"]) == 1
    assert (tmp_path / "checkpoint.pt").read_bytes() == saved_bytes
    with pytest.raises(ValueError, match="max_ticks cannot be reduced"):
        training.train(replace(cfg, max_ticks=36000), resume=tmp_path)
    assert (tmp_path / "checkpoint.pt").read_bytes() == saved_bytes


def test_extended_collection_and_selection_use_new_horizon_without_comparing_old_best(
        tmp_path, collector, validation):
    cfg = config()
    training.train(cfg, directory=tmp_path)
    assert checkpoint(tmp_path)["best_validation"]["selection_score"] == 1000.
    training.train(replace(cfg, episodes=2, max_ticks=108000), resume=tmp_path)
    after = checkpoint(tmp_path)
    assert [row["cap"] for row in collector.calls] == [600, 108000]
    assert validation == [600, 600, 108000]
    assert after["best_validation"]["selection_score"] == 1.
    assert after["best_validation"]["score_horizon_ticks"] == 108000
    old = manifest(tmp_path)["horizon_changes"][-1]
    assert old["previous_best_validation"]["selection_score"] == 1000.
    assert (tmp_path / old["previous_best_checkpoint"]["path"]).exists()
    assert (tmp_path / "best.pt").exists()
    assert runs.read_jsonl(tmp_path / "performance.jsonl")[-1]["collection_cap_ticks"] == 108000


def test_failed_metadata_checkpoint_preserves_old_alias_and_reconciles_from_checkpoint(
        tmp_path, collector, validation, monkeypatch):
    cfg = config()
    training.train(cfg, directory=tmp_path)
    before = checkpoint(tmp_path)
    checkpoint_bytes = (tmp_path / "checkpoint.pt").read_bytes()
    best_bytes = (tmp_path / "best.pt").read_bytes()
    original_save = training.torch.save

    def interrupted(state, path):
        if "-horizon-" in str(path):
            raise RuntimeError("fixture interrupted metadata checkpoint")
        return original_save(state, path)

    monkeypatch.setattr(training.torch, "save", interrupted)
    with pytest.raises(RuntimeError, match="interrupted metadata checkpoint"):
        training.train(replace(cfg, max_ticks=108000), resume=tmp_path)
    monkeypatch.setattr(training.torch, "save", original_save)
    assert (tmp_path / "checkpoint.pt").read_bytes() == checkpoint_bytes
    assert (tmp_path / "best.pt").read_bytes() == best_bytes
    pending = manifest(tmp_path)["horizon_changes"][-1]
    assert not pending["checkpoint_committed"]
    assert (tmp_path / pending["previous_best_checkpoint"]["path"]).read_bytes() == best_bytes

    # Default resume derives H from checkpoint.pt, not an uncommitted manifest.
    restored_cfg = cli.resolve_training_config({}, resume=tmp_path)
    assert restored_cfg.max_ticks == 600
    training.train(restored_cfg, resume=tmp_path)
    assert manifest(tmp_path)["best_checkpoint"] == "best.pt"
    assert manifest(tmp_path)["best_validation"] == before["best_validation"]
    assert checkpoint(tmp_path)["value_calibration"] == before["value_calibration"]

    training.train(replace(cfg, max_ticks=108000), resume=tmp_path)
    after = checkpoint(tmp_path)
    for field in ("model_state", "optimizer_state", "torch_rng", "numpy_rng", "python_rng", "replay_state"):
        assert_nested_equal(before[field], after[field])
    assert manifest(tmp_path)["horizon_changes"][-1]["checkpoint_committed"]
    assert not (tmp_path / "best.pt").exists()


@pytest.mark.parametrize("next_horizon", [108000, 216000])
def test_resume_finishes_alias_cleanup_when_new_horizon_checkpoint_was_published(
        tmp_path, collector, validation, monkeypatch, next_horizon):
    cfg = config()
    training.train(cfg, directory=tmp_path)
    before = checkpoint(tmp_path)
    original_unlink = Path.unlink

    def interrupted(path, *args, **kwargs):
        if path == tmp_path / "best.pt":
            raise RuntimeError("fixture interrupted alias cleanup")
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", interrupted)
    with pytest.raises(RuntimeError, match="interrupted alias cleanup"):
        training.train(replace(cfg, max_ticks=108000), resume=tmp_path)
    monkeypatch.setattr(Path, "unlink", original_unlink)
    assert checkpoint(tmp_path)["train_config"]["max_ticks"] == 108000
    assert (tmp_path / "best.pt").exists()
    assert not manifest(tmp_path)["horizon_changes"][-1]["checkpoint_committed"]

    restored = cli.resolve_training_config({"max_ticks": next_horizon}, resume=tmp_path)
    training.train(restored, resume=tmp_path)
    after = checkpoint(tmp_path)
    assert after["train_config"]["max_ticks"] == next_horizon
    assert len(collector.calls) == 1  # Neither interrupted resume collected data.
    assert not (tmp_path / "best.pt").exists()
    assert manifest(tmp_path)["horizon_changes"][-1]["checkpoint_committed"]
    for field in ("model_state", "optimizer_state", "torch_rng", "numpy_rng", "python_rng", "replay_state"):
        assert_nested_equal(before[field], after[field])


def test_reduction_fails_before_runstore_or_run_artifact_mutation(tmp_path, collector, validation, monkeypatch):
    cfg = config()
    training.train(cfg, directory=tmp_path)
    # The writer lock records each attempted owner before config validation.
    # Experimental/checkpoint artifacts must remain untouched.
    def artifacts():
        return {path: path.read_bytes() for path in tmp_path.rglob("*")
                if path.is_file() and path.name != ".train.lock"}

    files = artifacts()

    def forbidden(*args, **kwargs):
        raise AssertionError("invalid reductions must fail before RunStore")

    monkeypatch.setattr(training, "RunStore", forbidden)
    with pytest.raises(ValueError, match="max_ticks cannot be reduced"):
        training.train(replace(cfg, max_ticks=599), resume=tmp_path)
    assert artifacts() == files


@pytest.mark.parametrize("changes", [dict(gamma=.99), dict(shaping_coefficient=.1),
                                     dict(learning_rate=.0006), dict(decision_ticks=2), dict(workers=2)])
def test_horizon_extension_does_not_make_learning_hyperparameters_mutable(
        tmp_path, collector, validation, monkeypatch, changes):
    cfg = config()
    training.train(cfg, directory=tmp_path)
    before = (tmp_path / "manifest.json").read_bytes()

    def forbidden(*args, **kwargs):
        raise AssertionError("unrelated changes must fail before RunStore")

    monkeypatch.setattr(training, "RunStore", forbidden)
    with pytest.raises(ValueError, match="resume config differs"):
        training.train(replace(cfg, max_ticks=108000, **changes), resume=tmp_path)
    assert (tmp_path / "manifest.json").read_bytes() == before
