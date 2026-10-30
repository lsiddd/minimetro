"""Architecture declarations cannot silently reinterpret an existing checkpoint."""
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import threading

import pytest
import torch

from minimetro_agent import cli, runs, training
from minimetro_agent.training import TrainConfig


@pytest.mark.parametrize("algorithm,version", [("legacy", 2), ("ppo", 3), ("hybrid", 4)])
def test_omitted_architecture_keeps_each_algorithm_default(algorithm, version):
    config = TrainConfig(algorithm=algorithm)
    assert config.architecture_version is None
    assert config.resolved_architecture_version == version
    assert replace(config, architecture_version=version).resolved_architecture_version == version


@pytest.mark.parametrize("algorithm,version", [("legacy", 3), ("ppo", 4), ("ppo", 5),
                                               ("hybrid", 3), ("hybrid", 0), ("hybrid", 5.0)])
def test_incompatible_architecture_is_rejected_by_config(algorithm, version):
    with pytest.raises(ValueError, match="architecture_version"):
        TrainConfig(algorithm=algorithm, architecture_version=version, auxiliary_updates=0, search=False)


@pytest.mark.parametrize("overrides", [{"auxiliary_updates": 2}, {"search": True}])
def test_v5_fails_before_any_run_can_be_created_if_auxiliary_or_search_is_enabled(overrides):
    values = {"algorithm": "hybrid", "architecture_version": 5, "auxiliary_updates": 0, "search": False}
    values.update(overrides)
    with pytest.raises(ValueError, match="requires auxiliary_updates=0 and search=False"):
        TrainConfig(**values)


def test_cli_requires_explicit_supported_v5_flags_and_preserves_raw_reward_choice():
    arguments = cli.parser().parse_args([
        "train", "--algorithm", "hybrid", "--architecture-version", "5", "--no-search",
        "--auxiliary-updates", "0", "--shaping-coefficient", "0"])
    overrides = {name: getattr(arguments, name) for name in (
        "algorithm", "architecture_version", "search", "auxiliary_updates", "shaping_coefficient")}
    config = cli.resolve_training_config(overrides)
    assert config.resolved_architecture_version == 5
    assert config.auxiliary_updates == config.shaping_coefficient == 0 and not config.search
    with pytest.raises(ValueError, match="architecture_version=5 requires"):
        cli.resolve_training_config({"architecture_version": 5})
    assert cli.resolve_training_config({}).resolved_architecture_version == 4


@dataclass
class FixtureModelConfig:
    """Exercise checkpoint boundaries without depending on new network internals."""
    width: int = 8
    graph_layers: int = 0
    architecture_version: int = 4
    shaping_coefficient: float = 0.0
    actor_distribution: str = "hierarchical"

    @classmethod
    def from_checkpoint(cls, value):
        return cls(**value)


@pytest.fixture
def stopped_runner(monkeypatch):
    models = []

    def build(config):
        model = torch.nn.Linear(1, 1)
        model.config = config
        models.append(model)
        return model

    def forbidden(*args, **kwargs):
        raise AssertionError("architecture/checkpoint tests must never collect or train")

    monkeypatch.setattr(training, "ModelConfig", FixtureModelConfig)
    monkeypatch.setattr(training, "build_model", build)
    monkeypatch.setattr(training, "play_batch", forbidden)
    monkeypatch.setattr(runs, "source_identity", lambda: {"source_sha256": "architecture-fixture"})
    stop = threading.Event()
    stop.set()

    def run(config, *, directory=None, resume=None):
        return training.train(config, directory=directory, resume=resume, stop_event=stop)

    return run, models


def config(version=None, **overrides):
    values = {"algorithm": "hybrid", "architecture_version": version, "width": 8, "graph_layers": 0,
              "auxiliary_updates": 0, "search": False, "shaping_coefficient": 0.0, "validation_every": 0}
    values.update(overrides)
    return TrainConfig(**values)


def load_checkpoint(directory):
    return torch.load(Path(directory) / "checkpoint.pt", map_location="cpu", weights_only=True)


@pytest.mark.parametrize("version", [None, 4, 5])
def test_new_run_saves_the_requested_version_without_automatic_upgrade(tmp_path, stopped_runner, version):
    run, models = stopped_runner
    run(config(version), directory=tmp_path)
    payload = load_checkpoint(tmp_path)
    assert payload["train_config"]["architecture_version"] == version
    assert payload["model_config"]["architecture_version"] == (4 if version is None else version)
    assert payload["completed_episodes"] == 0 and not payload["optimizer_state"]["state"]
    assert models[-1].lazy_inference == config(version).lazy_inference


def test_old_v4_checkpoint_without_train_architecture_field_keeps_default(tmp_path, stopped_runner):
    run, _ = stopped_runner
    run(config(), directory=tmp_path)
    payload = load_checkpoint(tmp_path)
    payload["train_config"].pop("architecture_version")
    torch.save(payload, tmp_path / "checkpoint.pt")
    resolved = cli.resolve_training_config({}, resume=tmp_path)
    assert resolved.architecture_version is None and resolved.resolved_architecture_version == 4
    # Explicitly naming the same architecture must not look like a learning change.
    run(replace(resolved, architecture_version=4), resume=tmp_path)
    assert load_checkpoint(tmp_path)["model_config"]["architecture_version"] == 4


def test_v5_resume_reads_its_explicit_version_and_rejects_downgrade(tmp_path, stopped_runner):
    run, _ = stopped_runner
    run(config(5), directory=tmp_path)
    resolved = cli.resolve_training_config({}, resume=tmp_path)
    assert resolved.architecture_version == 5 and not resolved.search and resolved.auxiliary_updates == 0
    run(resolved, resume=tmp_path)
    with pytest.raises(ValueError, match="resume config differs at architecture_version"):
        run(replace(resolved, architecture_version=None), resume=tmp_path)


def test_resume_cannot_upgrade_v4_weights_to_v5(tmp_path, stopped_runner):
    run, models = stopped_runner
    run(config(), directory=tmp_path)
    before = {name: (tmp_path / name).read_bytes() for name in ("manifest.json", "checkpoint.pt")}
    count = len(models)
    with pytest.raises(ValueError, match="resume config differs at architecture_version"):
        run(config(5), resume=tmp_path)
    assert len(models) == count
    assert all((tmp_path / name).read_bytes() == value for name, value in before.items())


def test_inconsistent_checkpoint_model_and_training_versions_fail_before_mutating_run(tmp_path, stopped_runner):
    run, models = stopped_runner
    run(config(5), directory=tmp_path)
    payload = load_checkpoint(tmp_path)
    payload["model_config"]["architecture_version"] = 4
    torch.save(payload, tmp_path / "checkpoint.pt")
    before = {name: (tmp_path / name).read_bytes() for name in ("manifest.json", "checkpoint.pt")}
    count = len(models)
    with pytest.raises(ValueError, match="checkpoint model architecture_version differs"):
        run(config(5), resume=tmp_path)
    assert len(models) == count
    assert all((tmp_path / name).read_bytes() == value for name, value in before.items())


@pytest.mark.parametrize("source_version,destination_version", [(4, 5), (5, None)])
def test_initial_checkpoint_never_changes_its_architecture_implicitly(
        tmp_path, stopped_runner, source_version, destination_version):
    run, _ = stopped_runner
    source, destination = tmp_path / "source", tmp_path / "new"
    run(config(source_version), directory=source)
    with pytest.raises(ValueError, match="checkpoint model architecture_version differs"):
        run(config(destination_version, initial_checkpoint=str(source / "checkpoint.pt")), directory=destination)
    assert not (destination / "manifest.json").exists()
    assert not (destination / "checkpoint.pt").exists()


def test_matching_v5_initialization_keeps_weights_with_fresh_optimizer(tmp_path, stopped_runner):
    run, _ = stopped_runner
    source, destination = tmp_path / "source", tmp_path / "new"
    run(config(5), directory=source)
    run(config(5, initial_checkpoint=str(source / "checkpoint.pt")), directory=destination)
    original, initialized = load_checkpoint(source), load_checkpoint(destination)
    assert initialized["model_config"]["architecture_version"] == 5
    assert not initialized["optimizer_state"]["state"]
    assert all(torch.equal(value, initialized["model_state"][name]) for name, value in original["model_state"].items())
    manifest = json.loads((destination / "manifest.json").read_text())
    assert manifest["initialization"]["optimizer"] == "fresh"
