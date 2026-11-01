"""Horizon changes preserve learner state and invalidate obsolete selection."""
from dataclasses import replace
import threading
import pytest
from minimetro_agent.artifacts.checkpoints import CheckpointStore
from minimetro_agent.runtime import training
from test_training_tick_budget import collector, config, assert_nested_equal  # noqa: F401


def test_extended_horizon_preserves_weights_optimizer_rng_and_old_bytes(tmp_path, collector):
    original=config()
    training.train(original, directory=tmp_path)
    before, record=CheckpointStore(tmp_path).read()
    raw=(tmp_path / record["checkpoint"]).read_bytes()
    stop=threading.Event()
    stop.set()
    training.train(replace(original, max_ticks=20), resume=tmp_path, stop_event=stop)
    after, following=CheckpointStore(tmp_path).read()
    for key in ("model_state", "optimizer_state", "numpy_rng", "python_rng", "torch_rng", "learning_ledger"):
        assert_nested_equal(before[key], after[key])
    assert after["train_config"]["max_ticks"] == 20
    assert after["value_calibration"] == {"validated": False, "reason": "evaluation_horizon_changed"}
    assert (tmp_path / record["checkpoint"]).read_bytes() == raw
    assert following["checkpoint"] != record["checkpoint"]


def test_resume_rejects_reduced_horizon_before_manifest_changes(tmp_path, collector):
    original=config()
    training.train(original, directory=tmp_path)
    manifest=(tmp_path / "manifest.json").read_bytes()
    with pytest.raises(ValueError, match="cannot be reduced"):
        training.train(replace(original, max_ticks=5), resume=tmp_path)
    assert (tmp_path / "manifest.json").read_bytes() == manifest
