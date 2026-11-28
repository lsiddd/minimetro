from __future__ import annotations

import json
import os
import signal
import threading
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from minimetro_agent.artifacts import store as runs
from minimetro_agent.contracts import RULES_VERSION
from minimetro_agent.runtime import collection
from minimetro_agent.runtime import training as training
from minimetro_agent.runtime.training import TrainConfig, train


def public_observation():
    return {"schema_version": 2, "rules_version": RULES_VERSION, "tick": 0, "elapsed_seconds": 0.0, "score": 0,
            "terminal": False, "revision": 0, "upgrade_offers": [], "map": "London", "mode": "Normal",
            "stations": [{"id": 1, "x": 0.0, "y": 0.0, "shape": "Circle", "queue": [],
                          "pressure": 0.0, "interchange": False},
                         {"id": 2, "x": 100.0, "y": 0.0, "shape": "Square", "queue": ["Circle"],
                          "pressure": 0.0, "interchange": False}],
            "lines": [{"index": 0, "stops": [], "closed": False}], "trains": [],
            "stock": {"locomotives": 2, "carriages": 0, "tunnels": 2,
                      "interchanges": 0, "unlocked_lines": 1}}


class FixtureEngine:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


@pytest.fixture
def harness(monkeypatch):
    class Harness:
        def __init__(self):
            self.batches = []
            self.engines = []
            self.stop_after = None
            self.stop_event = threading.Event()
            self.force_interrupt = False

        def play(self, policies, *, seeds, episodes, store, callbacks, engine=None, **kwargs):
            if engine is None:
                engine = FixtureEngine()
                self.engines.append(engine)
            self.batches.append({"seeds": list(seeds), "episodes": list(episodes), "engine": engine})
            metrics, traces = [], []
            for index, (policy, seed, episode) in enumerate(zip(policies, seeds, episodes)):
                policy.reset()
                observation = public_observation()
                decision = policy.act(observation)
                filename = f"episodes/{episode:06d}.jsonl"
                store.append(filename, {"type": "episode", "schema_version": 1, "seed": seed})
                store.append(filename, {"type": "decision", "tick": 0, "plan": decision.plan})
                if self.force_interrupt:
                    self.force_interrupt = False
                    raise KeyboardInterrupt
                reward = float(seed % 4 + 1)
                metric = {"episode": episode, "seed": seed, "score": reward, "tick": 1,
                          "ticks": 1, "terminal": True, "truncated": False}
                callbacks[index](observation, decision, {"actions": [{"type": "wait"}]})
                metrics.append(metric)
                traces.append([{"observation": observation, "decision": decision,
                                "reward": reward, "teacher": None, "executed_ticks": 1}])
                store.append(filename, {"type": "result", **metric})
                store.append("metrics.jsonl", metric)
            if self.stop_after is not None and len(self.batches) >= self.stop_after:
                self.stop_event.set()
            return metrics, traces, engine

    value = Harness()
    monkeypatch.setattr(collection, "play_batch", value.play)
    return value


def config(**overrides):
    return TrainConfig(episodes=1, forever=True, workers=2,
                       validation_every=0, **overrides)


def read(path):
    return json.loads(Path(path).read_text())


def checkpoint(directory):
    return torch.load(Path(directory) / "checkpoint.pt", map_location="cpu", weights_only=True)


def test_forever_crosses_episode_limit_and_stops_after_committed_batch(tmp_path, harness):
    harness.stop_after = 3
    directory = tmp_path / "continuous"
    train(config(), directory=directory, stop_event=harness.stop_event)
    payload = checkpoint(directory)
    assert payload["completed_episodes"] == 6  # The finite episodes=1 was not a cycle.
    assert [row["episodes"] for row in harness.batches] == [[0, 1], [2, 3], [4, 5]]
    assert len(harness.engines) == 1 and harness.engines[0].closed
    # Both games share one minibatch, reused for four PPO epochs per collection.
    assert 0 < max(float(state["step"]) for state in payload["optimizer_state"]["state"].values()) <= 3 * config().ppo_epochs
    manifest = read(directory / "manifest.json")
    assert manifest["status"] == "interrupted" and manifest["graceful_stop"]
    assert manifest["completed_episodes"] == 6
    progress = read(directory / "progress.json")
    assert progress["phase"] == "stopped" and progress["stop_requested"]
    assert progress["current_episodes"] == [] and progress["completed_episodes"] == 6


def test_stop_requested_before_collection_saves_initial_model_only(tmp_path, harness):
    harness.stop_event.set()
    directory = tmp_path / "already-stopped"
    train(config(), directory=directory, stop_event=harness.stop_event)
    assert not harness.batches
    assert checkpoint(directory)["completed_episodes"] == 0
    assert read(directory / "manifest.json")["graceful_stop"]


def test_stop_does_not_start_four_extra_validation_games(tmp_path, harness, monkeypatch):
    initial = []

    def initial_validation(*args, **kwargs):
        assert not harness.stop_event.is_set(), "validation must be skipped after a stop request"
        initial.append(True)
        return {"validated": False, "selection_score": None}

    monkeypatch.setattr(training, "calibrate_value", initial_validation)
    harness.stop_after = 1
    train(replace(config(), validation_every=1), directory=tmp_path / "stop-before-validation",
          stop_event=harness.stop_event)
    assert len(harness.batches) == 1
    assert len(initial) == 1  # Initial frozen reference only, before collecting.


def test_continuous_resume_preserves_model_optimizer_and_rng_across_aligned_batches(tmp_path, harness):
    uninterrupted = tmp_path / "uninterrupted"
    harness.stop_after = 4
    train(config(), directory=uninterrupted, stop_event=harness.stop_event)
    uninterrupted_seeds = [row["seeds"] for row in harness.batches]
    expected = checkpoint(uninterrupted)

    harness.batches.clear()
    harness.stop_event.clear()
    harness.stop_after = None
    resumed = tmp_path / "resumed"
    train(replace(config(), forever=False, episodes=4), directory=resumed,
          stop_event=harness.stop_event)
    assert checkpoint(resumed)["completed_episodes"] == 4
    harness.stop_after = 4
    train(config(), resume=resumed, stop_event=harness.stop_event)
    actual = checkpoint(resumed)
    assert actual["completed_episodes"] == expected["completed_episodes"] == 8
    assert [row["seeds"] for row in harness.batches] == uninterrupted_seeds
    assert actual["numpy_rng"] == expected["numpy_rng"]
    assert actual["python_rng"] == expected["python_rng"]
    assert actual["learning_ledger"] == expected["learning_ledger"]
    assert torch.equal(actual["torch_rng"], expected["torch_rng"])
    assert all(torch.equal(value, expected["model_state"][name])
               for name, value in actual["model_state"].items())
    for key, state in actual["optimizer_state"]["state"].items():
        for name, value in state.items():
            assert torch.equal(value, expected["optimizer_state"]["state"][key][name])


def test_only_continuous_mode_prunes_large_artifacts(tmp_path, harness):
    directory = tmp_path / "retained"
    harness.stop_after = 12
    train(replace(config(), episode_retention=3), directory=directory,
          stop_event=harness.stop_event)
    versions = sorted(int(path.stem.split("-")[1]) for path in (directory / "checkpoints").glob("*.pt"))
    assert versions == [0, 16, 18, 20, 22, 24]
    assert [int(path.stem) for path in sorted((directory / "episodes").glob("*.jsonl"))] == [21, 22, 23]
    assert len(runs.read_jsonl(directory / "metrics.jsonl")) == 24
    assert len(runs.read_jsonl(directory / "learning.jsonl")) == 24
    assert checkpoint(directory)["completed_episodes"] == 24

    harness.stop_event.clear()
    harness.stop_after = None
    finite = tmp_path / "finite"
    train(replace(config(), forever=False, episodes=6, episode_retention=1, checkpoint_retention=1),
          directory=finite, stop_event=harness.stop_event)
    assert len(list((finite / "episodes").glob("*.jsonl"))) == 1
    assert len(list((finite / "checkpoints").glob("*.pt"))) == 2


def test_best_validation_survives_regression_and_checkpoint_retention(tmp_path, harness, monkeypatch):
    scores = iter((10., 20., 15.))

    def validate(*args, **kwargs):
        score = next(scores)
        return {"validated": False, "selection_score": score, "mean_score": score, "score_std": 0.0,
                "completed_episodes": 8}

    monkeypatch.setattr(training, "calibrate_value", validate)
    harness.stop_after = 3
    directory = tmp_path / "best"
    train(replace(config(), validation_every=2, checkpoint_retention=1), directory=directory,
          stop_event=harness.stop_event)
    best = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
    assert best["completed_episodes"] == 2
    assert best["best_validation"]["mean_score"] == 20
    assert best["best_validation"]["completed_episodes"] == 2
    assert best["best_validation"]["validation_episodes"] == 8
    assert checkpoint(directory)["completed_episodes"] == 6
    assert checkpoint(directory)["best_validation"] == best["best_validation"]
    assert not (directory / "checkpoints" / "episode-000002.pt").exists()
    assert read(directory / "manifest.json")["best_checkpoint"] == "best.pt"


def test_unchanged_resume_repairs_viewer_links_without_evicting_checkpoints(tmp_path, harness, monkeypatch):
    scores = iter([0, 10, 3])
    monkeypatch.setattr(training, "calibrate_value",
                        lambda *a, **kw: {"selection_score": next(scores)})
    finite = replace(config(), forever=False, episodes=4, validation_every=2)
    train(finite, directory=tmp_path, stop_event=harness.stop_event)
    versions = set((tmp_path / "checkpoints").iterdir())
    commit = read(tmp_path / "commit.json")
    best = read(tmp_path / "best.json")
    assert commit["completed_episodes"] == 4 and best["completed_episodes"] == 2
    (tmp_path / "checkpoint.pt").unlink()
    (tmp_path / "best.pt").unlink()
    train(finite, resume=tmp_path, stop_event=harness.stop_event)
    assert read(tmp_path / "commit.json") == commit
    assert set((tmp_path / "checkpoints").iterdir()) == versions
    assert (tmp_path / "checkpoint.pt").readlink() == Path(commit["checkpoint"])
    assert (tmp_path / "best.pt").readlink() == Path(best["checkpoint"])


@pytest.mark.parametrize("limit", [{"episodes": 2}, {"training_tick_budget": 2}])
def test_last_finite_batch_competes_with_initial_checkpoint(tmp_path, harness, monkeypatch, limit):
    scores = iter([0, 3])
    monkeypatch.setattr(training, "calibrate_value",
                        lambda *a, **kw: {"selection_score": next(scores)})
    finite = replace(config(), forever=False, validation_every=128, **limit)
    train(finite, directory=tmp_path, stop_event=harness.stop_event)
    winner = torch.load(tmp_path / "best.pt", weights_only=True)
    assert winner["completed_episodes"] == 2
    assert winner["best_validation"]["selection_score"] == 3
    assert len(runs.read_jsonl(tmp_path / "validation.jsonl")) == 2


def test_new_run_can_start_from_validated_weights_with_fresh_optimizer_and_rng(tmp_path, harness):
    source = tmp_path / "source"
    train(replace(config(), forever=False, episodes=2), directory=source, stop_event=harness.stop_event)
    original = checkpoint(source)
    harness.stop_event.set()
    destination = tmp_path / "initialized"
    train(replace(config(), seed=99, initial_checkpoint=str(source / "checkpoint.pt")),
          directory=destination, stop_event=harness.stop_event)
    actual = checkpoint(destination)
    assert actual["completed_episodes"] == 0
    assert not actual["optimizer_state"]["state"]
    assert actual["train_config"]["seed"] == 99
    assert all(torch.equal(value, original["model_state"][key]) for key, value in actual["model_state"].items())
    assert read(destination / "manifest.json")["initialization"]["completed_episodes"] == 2


def test_forced_interrupt_keeps_checkpoint_and_preserves_partial_episode_on_resume(tmp_path, harness):
    directory = tmp_path / "force"
    harness.force_interrupt = True
    with pytest.raises(KeyboardInterrupt):
        train(config(), directory=directory, stop_event=harness.stop_event)
    assert checkpoint(directory)["completed_episodes"] == 0
    assert not read(directory / "manifest.json")["graceful_stop"]
    assert len(list((directory / "episodes").glob("*.jsonl"))) == 1
    harness.stop_after = 2
    train(config(), resume=directory, stop_event=harness.stop_event)
    assert checkpoint(directory)["completed_episodes"] == 2
    assert len(list((directory / "incomplete").glob("*.jsonl-*"))) == 1
    rows = runs.read_jsonl(directory / "episodes" / "000000.jsonl")
    assert sum(row.get("type") == "episode" for row in rows) == 1


def test_incompatible_checkpoint_does_not_mark_a_completed_run_running(tmp_path, harness):
    directory = tmp_path / "incompatible"
    finite = replace(config(), forever=False, episodes=2)
    train(finite, directory=directory, stop_event=harness.stop_event)
    before = read(directory / "manifest.json")
    invalid = checkpoint(directory)
    invalid["model_state"]["project.0.weight"] = torch.zeros(1, 1)
    torch.save(invalid, directory / "checkpoint.pt")
    with pytest.raises(ValueError, match="digest mismatch"):
        train(replace(finite, episodes=4), resume=directory, stop_event=harness.stop_event)
    assert read(directory / "manifest.json") == before


def test_moved_run_resumes_from_its_committed_checkpoint(tmp_path, harness):
    original = tmp_path / "first"
    moved = tmp_path / "second"
    finite = replace(config(), forever=False, episodes=2)
    train(finite, directory=original, stop_event=harness.stop_event)
    original.rename(moved)
    train(replace(finite, episodes=4), resume=moved, stop_event=harness.stop_event)
    assert checkpoint(moved)["completed_episodes"] == 4
    assert [row["episode"] for row in runs.read_jsonl(moved / "metrics.jsonl")] == list(range(4))


def test_resume_records_execution_changes_but_preserves_learning_configuration(tmp_path, harness):
    directory = tmp_path / "execution-change"
    finite = replace(config(), forever=False, episodes=2)
    train(finite, directory=directory, stop_event=harness.stop_event)
    train(replace(finite, episodes=4, threads=2, simulation_workers=1), resume=directory,
          stop_event=harness.stop_event)
    event = read(directory / "manifest.json")["execution_changes"][0]
    assert event["completed_episodes"] == 2
    assert event["changes"]["threads"] == {"before": 1, "after": 2}
    assert checkpoint(directory)["train_config"]["threads"] == 2
    with pytest.raises(ValueError, match="resume config differs at learning_rate"):
        train(replace(finite, episodes=6, threads=2, learning_rate=.1), resume=directory, stop_event=harness.stop_event)


@pytest.mark.skipif(os.name != "posix", reason="POSIX desktop run lock")
def test_one_writer_per_run_and_lock_is_released(tmp_path):
    with training.exclusive_training_directory(tmp_path):
        with pytest.raises(RuntimeError, match="active trainer"):
            with training.exclusive_training_directory(tmp_path):
                pass
    with training.exclusive_training_directory(tmp_path):
        pass


def test_first_signal_requests_stop_second_signal_forces_interrupt(monkeypatch):
    handlers = {}
    original = {kind: signal.getsignal(kind) for kind in (signal.SIGINT, signal.SIGTERM)}
    monkeypatch.setattr(signal, "signal", lambda kind, handler: handlers.__setitem__(kind, handler))
    event = threading.Event()
    with training.managed_stop_signals(event, True):
        handlers[signal.SIGINT](signal.SIGINT, None)
        assert event.is_set()
        with pytest.raises(KeyboardInterrupt):
            handlers[signal.SIGTERM](signal.SIGTERM, None)
    assert handlers == original
