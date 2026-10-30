"""PQN is an explicit raw-reward learner, with one persisted exploration clock.

The collector below is a control-loop fixture. It does no environment rollout
and replaces gradient updates; these tests make no claim about playing strength.
"""
from copy import deepcopy
from dataclasses import asdict, replace
import json
from pathlib import Path
import threading
from types import SimpleNamespace

import pytest
import torch

from minimetro_agent import cli, model, pqn, replay, runs, training
from minimetro_agent.training import TrainConfig


def config(**overrides):
    values = dict(algorithm="pqn", gamma=1., shaping_coefficient=0., auxiliary_updates=0,
                  teacher_coefficient=0., search=False, replay_sources=[], width=8,
                  graph_layers=0, workers=2, simulation_workers=1, catalog_workers=1,
                  decision_ticks=1, max_ticks=10, validation_every=0)
    values.update(overrides)
    return TrainConfig(**values)


def test_pqn_architecture_is_explicit_and_old_defaults_are_unchanged():
    assert config().architecture_version is None
    assert config().resolved_architecture_version == 6
    assert config(architecture_version=6).resolved_architecture_version == 6
    assert {name: TrainConfig(algorithm=name).resolved_architecture_version
            for name in ("legacy", "ppo", "hybrid")} == {"legacy": 2, "ppo": 3, "hybrid": 4}
    with pytest.raises(ValueError, match="pqn requires"):
        TrainConfig(algorithm="pqn")


@pytest.mark.parametrize("algorithm,version", [("pqn", 4), ("pqn", 5), ("pqn", 6.0),
                                               ("ppo", 6), ("hybrid", 6), ("legacy", 6)])
def test_architecture_six_cannot_be_used_as_another_learner(algorithm, version):
    with pytest.raises(ValueError, match="architecture_version"):
        config(algorithm=algorithm, architecture_version=version)


@pytest.mark.parametrize("changes", [dict(gamma=.99), dict(shaping_coefficient=1.), dict(search=True),
                                      dict(auxiliary_updates=1), dict(teacher_coefficient=.1),
                                      dict(replay_sources=["old-run"])])
def test_contradictory_direct_configuration_fails(changes):
    with pytest.raises(ValueError, match="pqn requires"):
        config(**changes)


@pytest.mark.parametrize("changes", [dict(q_lambda=-.01), dict(q_lambda=1.01), dict(q_lambda=float("nan")),
    dict(q_lambda=float("inf")), dict(q_trace="retrace"), dict(q_epochs=0), dict(q_epochs=1.5),
    dict(q_epsilon_start=1.1), dict(q_epsilon_start=.1, q_epsilon_end=.2), dict(q_epsilon_end=-.1),
    dict(q_epsilon_end=float("nan")), dict(q_epsilon_decay_decisions=0),
    dict(q_epsilon_decay_decisions=1.5), dict(q_weight_decay=-1), dict(q_weight_decay=float("inf"))])
def test_q_hyperparameters_reject_invalid_values(changes):
    with pytest.raises(ValueError, match="PQN"):
        config(**changes)


def test_cli_selects_coherent_raw_defaults_but_does_not_override_explicit_conflicts():
    resolved = cli.resolve_training_config({"algorithm": "pqn"})
    assert resolved.resolved_architecture_version == 6
    assert resolved.gamma == 1 and resolved.shaping_coefficient == 0
    assert not resolved.search and resolved.auxiliary_updates == resolved.teacher_coefficient == 0
    assert not resolved.replay_sources
    with pytest.raises(ValueError, match="pqn requires"):
        cli.resolve_training_config({"algorithm": "pqn", "shaping_coefficient": 1.})
    parsed = vars(cli.parser().parse_args(["train", "--algorithm", "pqn", "--architecture-version", "6",
        "--q-trace", "watkins", "--q-lambda", ".8", "--q-epochs", "2", "--q-epsilon-start", ".6",
        "--q-epsilon-end", ".02", "--q-epsilon-decay-decisions", "50", "--q-weight-decay", "0"]))
    assert parsed["q_trace"] == "watkins" and parsed["q_epochs"] == 2 and parsed["q_weight_decay"] == 0


def observation():
    return {"tick": 0, "score": 0., "elapsed_seconds": 0., "terminal": False,
            "stations": [{"id": 1, "x": 0., "y": 0., "shape": "Circle", "queue": [], "pressure": 0.},
                         {"id": 2, "x": 100., "y": 0., "shape": "Triangle", "queue": [], "pressure": 0.}],
            "lines": [{"index": 0, "stops": [], "closed": False}], "trains": [],
            "stock": {"locomotives": 1, "carriages": 0, "tunnels": 0,
                      "interchanges": 0, "unlocked_lines": 1}}


@pytest.fixture
def harness(monkeypatch):
    state = SimpleNamespace(policies=[], learners=[], batches=0, stop_after=None, stop=threading.Event())
    monkeypatch.setattr(runs, "source_identity", lambda: {"source_sha256": "pqn-config-fixture"})

    def collect(policies, *, seeds, episodes, max_ticks, **kwargs):
        state.policies.extend(policies)
        state.batches += 1
        metrics, traces = [], []
        for policy, seed, episode in zip(policies, seeds, episodes):
            assert isinstance(policy, pqn.QPolicy)
            before = observation()
            decision = policy.act(before)
            after = {**deepcopy(before), "tick": 1, "score": 1., "terminal": True}
            metrics.append(dict(episode=episode, seed=seed, score=1., terminal=True, ticks=1,
                                truncated=False, bootstrap_value=0.))
            traces.append([dict(observation=before, next_observation=after, decision=decision,
                                reward=1., teacher=None, executed_ticks=1)])
        if state.stop_after is not None and state.batches >= state.stop_after:
            state.stop.set()
        return metrics, traces, SimpleNamespace(close=lambda: None)

    def learner(network, optimizer, traces, metrics, cfg):
        assert network.config.architecture_version == 6
        assert all(trace and metric["terminal"] for trace, metric in zip(traces, metrics))
        assert optimizer.param_groups[0]["weight_decay"] == cfg.q_weight_decay
        state.learners.append((traces, metrics))
        return dict(algorithm="recurrent_pqn", optimizer_steps=0, value_samples=sum(map(len, traces)), teacher_samples=0)

    def forbidden(*args, **kwargs):
        raise AssertionError("PQN must not use PPO updates or historical replay")

    monkeypatch.setattr(training, "play_batch", collect)
    monkeypatch.setattr(pqn, "fit_q_batch", learner)
    monkeypatch.setattr(training, "fit_batch", forbidden)
    monkeypatch.setattr(replay, "DiverseReplay", forbidden)
    return state


def load(directory):
    return torch.load(Path(directory) / "checkpoint.pt", map_location="cpu", weights_only=True)


def test_collection_clock_is_shared_across_slots_and_resumes_from_raw_decisions(tmp_path, harness):
    cfg = config(episodes=4, q_epsilon_start=1., q_epsilon_end=0., q_epsilon_decay_decisions=10,
                 q_weight_decay=.123)
    harness.stop_after = 1
    training.train(cfg, directory=tmp_path, stop_event=harness.stop)
    first = load(tmp_path)
    assert first["learning_ledger"]["raw_decisions"] == 2
    assert harness.policies[0].exploration_clock is harness.policies[1].exploration_clock
    assert harness.policies[0].exploration_clock.decisions == 2
    harness.stop_after = None
    harness.stop.clear()
    training.train(cfg, resume=tmp_path, stop_event=harness.stop)
    assert harness.policies[2].exploration_clock is harness.policies[3].exploration_clock
    assert harness.policies[2].exploration_clock is not harness.policies[0].exploration_clock
    rows = runs.read_jsonl(tmp_path / "learning.jsonl")
    assert [row["exploration"] for row in rows] == pytest.approx([1., .9, .8, .7])
    assert len(harness.learners) == 2 and load(tmp_path)["learning_ledger"]["raw_decisions"] == 4
    assert not (tmp_path / "replay").exists() and "replay_state" not in load(tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["execution"]["full_catalog_scoring"] is True


def test_calibration_uses_q_factory_without_consuming_the_training_clock(monkeypatch):
    network = model.build_model(model.ModelConfig(architecture_version=6, width=8, graph_layers=0,
                                                 shaping_coefficient=0.))
    observed = []

    def collect(policies, **kwargs):
        observed.extend(policies)
        return ([dict(score=1.) for _ in policies], [[] for _ in policies], SimpleNamespace(close=lambda: None))

    monkeypatch.setattr(training, "play_batch", collect)
    assert len(list(training._calibration_episodes(network, config(), [10, 11], None, False))) == 2
    assert all(isinstance(policy, pqn.QPolicy) and policy.exploration_clock is None
               and policy.exploration == 0 for policy in observed)


def test_q_compile_rejected_before_manifest_and_initial_checkpoint_cannot_change_learner(tmp_path, harness):
    with pytest.raises(ValueError, match="compiled numerics"):
        training.train(config(compile_model=True), directory=tmp_path / "compiled")
    assert not (tmp_path / "compiled" / "manifest.json").exists()
    stopped = threading.Event()
    stopped.set()
    source = tmp_path / "source"
    training.train(config(), directory=source, stop_event=stopped)
    payload = load(source)
    resolved = cli.resolve_training_config({}, resume=source)
    assert resolved.algorithm == "pqn" and resolved.resolved_architecture_version == 6
    assert asdict(resolved) == payload["train_config"]
    with pytest.raises(ValueError, match="model architecture_version differs"):
        training.train(replace(config(), algorithm="hybrid", architecture_version=5,
                               initial_checkpoint=str(source / "checkpoint.pt")), directory=tmp_path / "changed")
    assert not (tmp_path / "changed" / "manifest.json").exists()
