"""The supported algorithm and configuration are identical at every entrypoint."""
import threading
from dataclasses import asdict, replace

import pytest
import torch
from minimetro_agent.artifacts.checkpoints import CheckpointStore
from minimetro_agent.cli import parser, resolve_training_config
from minimetro_agent.learning.config import TrainConfig
from minimetro_agent.policy.config import ARCHITECTURE_VERSION, ModelConfig
from minimetro_agent.policy.loading import build_model, load_policy, model_payload
from minimetro_agent.runtime.configuration import resolve_config
from minimetro_agent.runtime.training import train


def test_cli_api_share_defaults():
    args = vars(parser().parse_args(["train"]))
    for key in ("command", "run_dir", "resume", "print_config"):
        args.pop(key)
    assert asdict(resolve_training_config(args)) == asdict(TrainConfig()) == asdict(resolve_config())


@pytest.mark.parametrize("version", [None, 0, 8])
def test_ppo_requires_its_own_checkpoint_representation(version):
    with pytest.raises(ValueError, match="architecture"):
        ModelConfig.from_checkpoint({"architecture_version": version, "width": 8})


def test_model_roundtrip_is_explicit(tmp_path):
    torch.manual_seed(1)
    model = build_model(ModelConfig(width=8, graph_layers=0))
    path = tmp_path / "policy.pt"
    torch.save({"schema_version": 2, **model_payload(model)}, path)
    policy, metadata = load_policy(path)
    assert metadata["model_config"]["architecture_version"] == ARCHITECTURE_VERSION
    for key, value in model.state_dict().items():
        assert torch.equal(value, policy.model.state_dict()[key])
    torch.save({"schema_version": 1, **model_payload(model)}, path)
    with pytest.raises(ValueError, match="requires schema"):
        load_policy(path)


@pytest.mark.parametrize("overrides", [{"gamma": .99}, {"entropy_coefficient": -1}, {"max_ticks": 0},
                                       {"workers": 257}, {"learning_rate": float("nan")}])
def test_invalid_config_fails_before_creating_a_run(overrides):
    with pytest.raises(ValueError):
        TrainConfig(**overrides)


def test_training_respects_the_simulator_limits_before_creating_a_run():
    with pytest.raises(ValueError, match="simulation_workers"):
        TrainConfig(simulation_workers=257)
    with pytest.raises(ValueError, match="single simulator step"):
        TrainConfig(decision_ticks=1_000_001, max_ticks=1_000_002)
    # The last step is truncated to the remaining episode horizon.
    assert TrainConfig(decision_ticks=1_000_001, max_ticks=10).max_ticks == 10


def test_resume_can_change_execution_but_not_learning_semantics(tmp_path):
    event = threading.Event()
    event.set()
    config = TrainConfig(width=8, graph_layers=0, workers=1, validation_every=0)
    train(config, directory=tmp_path, stop_event=event)
    payload, first = CheckpointStore(tmp_path).read()
    loaded = resolve_config({"workers": 2}, resume=tmp_path)
    assert loaded.workers == 2 and loaded.width == 8
    train(loaded, resume=tmp_path, stop_event=event)
    resumed, _ = CheckpointStore(tmp_path).read()
    for key, value in payload["model_state"].items():
        assert torch.equal(value, resumed["model_state"][key])
    manifest = (tmp_path / "manifest.json").read_bytes()
    with pytest.raises(ValueError, match="learning_rate"):
        train(replace(loaded, learning_rate=.1), resume=tmp_path, stop_event=event)
    assert (tmp_path / "manifest.json").read_bytes() == manifest
    assert (tmp_path / first["checkpoint"]).exists()


@pytest.mark.parametrize("rules_version", [None, 0, 2, 3, 4, 5])
def test_policy_requires_current_simulation_rules(tmp_path, rules_version):
    path = tmp_path / "policy.pt"
    payload = {"schema_version": 2, **model_payload(build_model(ModelConfig(width=8)))}
    if rules_version is None:
        del payload["rules_version"]
    else:
        payload["rules_version"] = rules_version
    torch.save(payload, path)
    with pytest.raises(ValueError, match="simulation rules"):
        load_policy(path)

def test_resume_accepts_checkpoints_with_obsolete_burn_in(monkeypatch, tmp_path):
    previous = {**asdict(TrainConfig()), "burn_in": 16}
    monkeypatch.setattr(CheckpointStore, "read", lambda self: ({"train_config": previous}, {}))
    restored = resolve_config(resume=tmp_path)
    assert restored == TrainConfig()
    assert restored.resume_changes(previous) == {}
    assert "burn_in" not in asdict(restored)
