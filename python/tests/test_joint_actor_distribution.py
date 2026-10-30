"""Optional candidate-aware actor probabilities; no simulator rollouts."""
from dataclasses import replace
import json
import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from minimetro_agent import cli, runs, training
from minimetro_agent.hierarchical import select_hierarchical
from minimetro_agent.model import ModelConfig, NeuralPolicy, build_model, load_policy, model_payload
from minimetro_agent.plans import FAMILIES, family
from minimetro_agent.ppo import exploration_entropy
from minimetro_agent.training import TrainConfig

from test_architecture_version_config import (config as train_config, load_checkpoint,
                                               stopped_runner)  # noqa: F401
from test_lazy_inference import inputs


@pytest.fixture(autouse=True)
def one_torch_thread():
    torch.set_num_threads(1)


def candidate(kind, line, slot):
    return {"type": "plan", "family": kind, "duration": 1, "grammar_version": 1,
            "actions": [{"type": "set_line", "line": line, "stops": [1, 2], "closed": False}],
            "slot": slot}


class ReadOperand(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.width = width

    def forward(self, value):
        return value[:, self.width:self.width + 1]


def controlled_model(monkeypatch, energies, *, distribution="joint", object_values=None):
    """Use real actor normalization with symbolic plan scores, not dynamics."""
    model = build_model(ModelConfig(width=8, graph_layers=0, architecture_version=4,
                                    shaping_coefficient=0., actor_distribution=distribution))
    model.register_parameter("test_plan_energies", nn.Parameter(torch.tensor(energies, dtype=torch.float32)))
    model.action_head = ReadOperand(8)
    model.object_head = ReadOperand(8)
    with torch.no_grad():
        model.family_head.weight.zero_()
        model.family_head.bias.zero_()

    def embeddings(observations, action_lists, encoded):
        actions = [action for values in action_lists for action in values]
        raw = model.test_plan_energies[[action["slot"] for action in actions]].unsqueeze(1)
        embedded = torch.cat((raw, raw.new_zeros(len(actions), 7)), 1)
        graph_ids = torch.tensor([index for index, values in enumerate(action_lists) for _ in values])
        objects = raw.new_zeros(len(actions), 8)
        if object_values is not None:
            objects[:, 0] = raw.new_tensor([object_values[action["actions"][0]["line"]] for action in actions])
        return embedded, graph_ids, objects

    monkeypatch.setattr(model, "plan_embeddings", embeddings)
    return model


def score(model, action_lists):
    return model.score_batch([{}] * len(action_lists), action_lists, None,
                             model.initial_state(len(action_lists)))[0]


@pytest.mark.parametrize("version", [1, 2, 3, 6])
def test_joint_distribution_rejects_non_transport_architectures(version):
    with pytest.raises(ValueError, match="joint actor_distribution requires architecture_version"):
        ModelConfig(architecture_version=version, shaping_coefficient=0., actor_distribution="joint")


@pytest.mark.parametrize("distribution", ["typo", "", None, [], {}])
def test_distribution_name_is_validated(distribution):
    with pytest.raises(ValueError, match="actor_distribution must"):
        ModelConfig(actor_distribution=distribution)
    with pytest.raises(ValueError, match="actor_distribution must"):
        TrainConfig(actor_distribution=distribution)


@pytest.mark.parametrize("algorithm,version", [("legacy", 2), ("ppo", 3), ("pqn", 6)])
def test_training_rejects_joint_legacy_and_q(algorithm, version):
    with pytest.raises(ValueError, match="joint actor_distribution requires architecture_version"):
        TrainConfig(algorithm=algorithm, architecture_version=version, actor_distribution="joint",
                    shaping_coefficient=0., auxiliary_updates=0, teacher_coefficient=0.)


@pytest.mark.parametrize("version", [4, 5])
def test_joint_requires_explicit_full_catalog_training_and_cli(version):
    with pytest.raises(ValueError, match="requires lazy_inference=False"):
        TrainConfig(algorithm="hybrid", architecture_version=version, actor_distribution="joint",
                    auxiliary_updates=0, search=False)
    arguments = cli.parser().parse_args([
        "train", "--algorithm", "hybrid", "--architecture-version", str(version),
        "--actor-distribution", "joint", "--no-lazy-inference", "--no-search", "--auxiliary-updates", "0"])
    overrides = {name: getattr(arguments, name) for name in (
        "algorithm", "architecture_version", "actor_distribution", "lazy_inference", "search", "auxiliary_updates")}
    config = cli.resolve_training_config(overrides)
    assert config.actor_distribution == "joint" and not config.lazy_inference
    assert config.resolved_architecture_version == version
    assert TrainConfig().actor_distribution == cli.resolve_training_config({}).actor_distribution == "hierarchical"


def test_joint_can_prefer_extend_a_and_remove_b_where_shared_object_head_cannot(monkeypatch):
    actions = [candidate("extend", 0, 0), candidate("extend", 1, 1),
               candidate("remove", 0, 2), candidate("remove", 1, 3)]
    joint = controlled_model(monkeypatch, [math.log(9), 0., 0., math.log(9)])
    probabilities = score(joint, [actions])[0].exp()
    torch.testing.assert_close(probabilities, torch.tensor([.45, .05, .05, .45]))
    assert float((probabilities[0] / probabilities[1]).detach()) == pytest.approx(9.)
    assert float((probabilities[2] / probabilities[3]).detach()) == pytest.approx(1 / 9)
    hierarchical = controlled_model(monkeypatch, [math.log(9), 0., 0., math.log(9)], distribution="hierarchical")
    torch.testing.assert_close(score(hierarchical, [actions])[0].exp(), torch.full((4,), .25))


@pytest.mark.parametrize("distribution,nonzero", [("hierarchical", False), ("joint", True)])
def test_singleton_object_raw_score_gradient(distribution, nonzero, monkeypatch):
    model = controlled_model(monkeypatch, [1., -1.], distribution=distribution)
    actions = [candidate("extend", 0, 0), candidate("extend", 1, 1)]
    (-score(model, [actions])[0][0]).backward()
    gradient = model.test_plan_energies.grad
    assert torch.isfinite(gradient).all()
    assert bool(gradient.abs().sum() > 0) is nonzero


def test_joint_plan_quality_changes_family_marginals(monkeypatch):
    model = controlled_model(monkeypatch, [2., 2., 0., 0.])
    actions = [candidate("extend", 0, 0), candidate("extend", 1, 1),
               candidate("remove", 0, 2), candidate("remove", 1, 3)]
    probabilities = score(model, [actions])[0].exp()
    assert float(probabilities[:2].detach().sum()) == pytest.approx(1 / (1 + math.exp(-2)))


def test_joint_sums_nonzero_plan_family_and_object_energies_exactly_once(monkeypatch):
    model = controlled_model(monkeypatch, [.7, -.5, 1.2, -.1], object_values={0: .3, 1: -.7})
    actions = [candidate("extend", 0, 0), candidate("extend", 1, 1),
               candidate("remove", 0, 2), candidate("remove", 1, 3)]
    with torch.no_grad():
        model.family_head.bias[FAMILIES.index("extend")] = .2
        model.family_head.bias[FAMILIES.index("remove")] = -.8
    expected = torch.tensor([.7, -.5, 1.2, -.1]) + torch.tensor([.2, .2, -.8, -.8])
    expected = expected + torch.tensor([.3, -.7, .3, -.7]) + model.exploration_prior(actions).log()
    actual = score(model, [actions])[0]
    torch.testing.assert_close(actual, expected.log_softmax(0))
    (-actual[0]).backward()
    assert model.family_head.bias.grad[FAMILIES.index("extend")] != 0
    assert model.test_plan_energies.grad[0] != 0


def test_joint_zero_energies_preserve_typed_prior_and_relative_entropy(monkeypatch):
    model = controlled_model(monkeypatch, [0.] * 5)
    actions = [candidate("extend", 0, 0), candidate("extend", 0, 1), candidate("extend", 1, 2),
               candidate("remove", 0, 3), candidate("remove", 1, 4)]
    probabilities = score(model, [actions])[0].exp()
    prior = model.exploration_prior(actions)
    torch.testing.assert_close(probabilities, prior)
    entropy, bonus = exploration_entropy(probabilities, prior, balanced=True)
    assert float(bonus.detach()) == pytest.approx(0., abs=1e-7)
    assert float(entropy.detach()) > 0
    # Only supplied candidates participate. Absent-family logits cannot affect
    # normalization, and unequal object/plan counts retain their typed prior.
    with torch.no_grad():
        model.family_head.bias[-1] = 10000.
    subset = actions[:-1]
    torch.testing.assert_close(score(model, [subset])[0].exp(), model.exploration_prior(subset))


def test_joint_probabilities_are_independent_per_graph_and_permutation_equivariant(monkeypatch):
    model = controlled_model(monkeypatch, [.7, -.5, 1.2, -.1])
    first = [candidate("extend", 0, 0), candidate("extend", 1, 1), candidate("remove", 0, 2)]
    second = [candidate("remove", 1, 3)]
    together = score(model, [first, second])
    torch.testing.assert_close(together[0], score(model, [first])[0])
    torch.testing.assert_close(together[1], torch.zeros(1))
    assert all(float(logp.detach().exp().sum()) == pytest.approx(1., abs=1e-6) for logp in together)
    permutation = [2, 0, 1]
    changed = score(model, [[first[index] for index in permutation]])[0]
    torch.testing.assert_close(changed, together[0][permutation])


@pytest.mark.parametrize("version", [4, 5])
def test_distribution_switch_adds_no_parameters_or_initialization_draws(version):
    torch.manual_seed(331)
    baseline = build_model(ModelConfig(width=8, graph_layers=0, architecture_version=version))
    torch.manual_seed(331)
    joint = build_model(ModelConfig(width=8, graph_layers=0, architecture_version=version, actor_distribution="joint"))
    assert baseline.state_dict().keys() == joint.state_dict().keys()
    assert all(torch.equal(tensor, joint.state_dict()[name]) for name, tensor in baseline.state_dict().items())
    assert baseline.lazy_inference and not joint.lazy_inference


def test_joint_does_not_change_existing_hierarchical_modal_decoder():
    model = build_model(ModelConfig(width=8, graph_layers=0, architecture_version=4, actor_distribution="joint"))
    actions = [candidate("extend", 0, 0), candidate("extend", 1, 1), candidate("extend", 2, 2),
               candidate("remove", 0, 3)]
    probabilities = [.2, .2, .2, .4]
    assert model.select_deterministic(actions, probabilities) == 0
    assert max(range(4), key=probabilities.__getitem__) == 3


@pytest.mark.parametrize("version", [4, 5])
def test_joint_policy_records_actual_mixture_log_probability_and_forbids_lazy(monkeypatch, version):
    visible, actions = inputs()
    model = build_model(ModelConfig(width=8, graph_layers=0, architecture_version=version,
                                    shaping_coefficient=0., actor_distribution="joint"))
    policy = NeuralPolicy(model, seed=17, exploration=.37)
    monkeypatch.setattr(policy, "available_candidates", lambda observation: actions)
    with torch.no_grad():
        logp, _, _ = model.forward_batch([visible], [actions], model.initial_state(), contexts=[[0.] * 32])
        mixture = .63 * logp[0].softmax(0) + .37 * model.exploration_prior(actions)
    decision = policy.act(visible)
    index = decision.training["action_index"]
    assert decision.training["log_probability"] == pytest.approx(float(mixture[index].log()), abs=2e-6)
    policy.reset()
    model.lazy_inference = True
    with pytest.raises(ValueError, match="requires lazy_inference=False"):
        policy.act(visible)
    with pytest.raises(ValueError, match="full-catalog inference"):
        select_hierarchical(model, [visible], [actions], model.initial_state(), contexts=[[0.] * 32],
                            explorations=[0.], uniforms=[.5], deterministic=False)


@pytest.mark.parametrize("version", [4, 5])
def test_joint_model_checkpoint_roundtrip_keeps_distribution_and_full_catalog(tmp_path, version):
    model = build_model(ModelConfig(width=8, graph_layers=0, architecture_version=version,
                                    shaping_coefficient=0., actor_distribution="joint"))
    path = tmp_path / "model.pt"
    torch.save({"schema_version": 1, **model_payload(model)}, path)
    policy, payload = load_policy(path)
    assert payload["model_config"]["actor_distribution"] == policy.model.config.actor_distribution == "joint"
    assert not policy.model.lazy_inference
    assert all(torch.equal(tensor, policy.model.state_dict()[name]) for name, tensor in model.state_dict().items())


def test_old_model_checkpoint_missing_distribution_is_bitwise_hierarchical(tmp_path):
    visible, actions = inputs()
    model = build_model(ModelConfig(width=8, graph_layers=0, architecture_version=4, shaping_coefficient=0.))
    payload = {"schema_version": 1, **model_payload(model)}
    payload["model_config"].pop("actor_distribution")
    path = tmp_path / "old.pt"
    torch.save(payload, path)
    restored, _ = load_policy(path)
    assert restored.model.config.actor_distribution == "hierarchical"
    original = NeuralPolicy(model, seed=91, exploration=.05)
    replica = NeuralPolicy(restored.model, seed=91, exploration=.05)
    original.available_candidates = replica.available_candidates = lambda observation: actions
    for deterministic in (False, True):
        original.reset()
        replica.reset()
        a, b = original.act(visible, deterministic=deterministic), replica.act(visible, deterministic=deterministic)
        assert a.plan == b.plan and a.training["log_probability"] == b.training["log_probability"]
        assert a.training["value"] == b.training["value"]
        assert torch.equal(original.hidden, replica.hidden)


def test_stopped_joint_training_saves_and_resumes_field(tmp_path, stopped_runner):
    run, _ = stopped_runner
    config = replace(train_config(), actor_distribution="joint", lazy_inference=False)
    run(config, directory=tmp_path)
    payload = load_checkpoint(tmp_path)
    assert payload["model_config"]["actor_distribution"] == payload["train_config"]["actor_distribution"] == "joint"
    resolved = cli.resolve_training_config({}, resume=tmp_path)
    assert resolved.actor_distribution == "joint" and not resolved.lazy_inference
    run(resolved, resume=tmp_path)


def test_old_training_checkpoint_missing_field_defaults_hierarchical(tmp_path, stopped_runner):
    run, _ = stopped_runner
    config = train_config()
    run(config, directory=tmp_path)
    payload = load_checkpoint(tmp_path)
    payload["model_config"].pop("actor_distribution")
    payload["train_config"].pop("actor_distribution")
    before = {name: value.clone() for name, value in payload["model_state"].items()}
    torch.save(payload, tmp_path / "checkpoint.pt")
    resolved = cli.resolve_training_config({}, resume=tmp_path)
    assert resolved.actor_distribution == "hierarchical"
    run(resolved, resume=tmp_path)
    assert all(torch.equal(tensor, load_checkpoint(tmp_path)["model_state"][name]) for name, tensor in before.items())


@pytest.mark.parametrize("allow_source_change", [False, True])
def test_resume_cannot_change_actor_distribution_even_with_source_override(tmp_path, stopped_runner, allow_source_change, monkeypatch):
    run, models = stopped_runner
    config = train_config()
    run(config, directory=tmp_path)
    before = {name: (tmp_path / name).read_bytes() for name in ("manifest.json", "checkpoint.pt")}
    def forbidden(*args, **kwargs):
        raise AssertionError("distribution mismatch reached RunStore")
    monkeypatch.setattr(training, "RunStore", forbidden)
    with pytest.raises(ValueError, match="resume config differs at actor_distribution"):
        training.train(replace(config, actor_distribution="joint", lazy_inference=False), resume=tmp_path,
                       allow_source_change=allow_source_change)
    assert len(models) == 1
    assert all((tmp_path / name).read_bytes() == value for name, value in before.items())


def test_model_training_distribution_mismatch_fails_before_run_store(tmp_path, stopped_runner, monkeypatch):
    run, models = stopped_runner
    config = replace(train_config(), lazy_inference=False)
    run(config, directory=tmp_path)
    payload = load_checkpoint(tmp_path)
    payload["model_config"]["actor_distribution"] = "joint"
    torch.save(payload, tmp_path / "checkpoint.pt")
    before = {name: (tmp_path / name).read_bytes() for name in ("manifest.json", "checkpoint.pt")}
    monkeypatch.setattr(training, "RunStore", lambda *args, **kwargs: pytest.fail("mismatch reached RunStore"))
    with pytest.raises(ValueError, match="checkpoint model actor_distribution differs"):
        run(config, resume=tmp_path)
    assert len(models) == 1
    assert all((tmp_path / name).read_bytes() == value for name, value in before.items())


def test_initialization_cannot_reinterpret_hierarchical_weights_as_joint(tmp_path, stopped_runner, monkeypatch):
    run, _ = stopped_runner
    source, destination = tmp_path / "source", tmp_path / "destination"
    run(train_config(), directory=source)
    monkeypatch.setattr(training, "RunStore", lambda *args, **kwargs: pytest.fail("mismatch reached RunStore"))
    with pytest.raises(ValueError, match="checkpoint model actor_distribution differs"):
        run(replace(train_config(), actor_distribution="joint", lazy_inference=False,
                    initial_checkpoint=str(source / "checkpoint.pt")), directory=destination)
    assert not (destination / "manifest.json").exists()


def test_evaluation_default_lazy_flag_cannot_override_joint_model(tmp_path, monkeypatch):
    from minimetro_agent import evaluation
    policy = SimpleNamespace(model=SimpleNamespace(
        config=ModelConfig(architecture_version=4, actor_distribution="joint"), lazy_inference=False))
    monkeypatch.setattr(evaluation, "make_policy", lambda *args, **kwargs: policy)
    monkeypatch.setattr(runs, "source_identity", lambda: {"source_sha256": "no-simulation-eval-fixture"})

    def episode(actual_policy, **kwargs):
        assert actual_policy is policy and not policy.model.lazy_inference
        return {"seed": kwargs["seed"], "score": 0., "terminal": True, "truncated": False,
                "planning_ticks": 0, "decision_ms_p95": 0.}, []

    monkeypatch.setattr(evaluation, "play_episode", episode)
    path = evaluation.evaluate(agent="policy", seeds=[1], directory=tmp_path / "evaluation", lazy_inference=True)
    manifest = json.loads((path / "manifest.json").read_text())
    assert manifest["config"]["lazy_inference"] is False


def test_service_default_lazy_flag_cannot_override_joint_model(tmp_path, monkeypatch):
    from minimetro_agent import service
    policy = SimpleNamespace(model=SimpleNamespace(
        config=ModelConfig(architecture_version=4, actor_distribution="joint"), lazy_inference=False))
    monkeypatch.setattr(service, "make_policy", lambda *args, **kwargs: policy)

    class ReachedBind(Exception):
        pass

    class FakeServer:
        def bind(self, path):
            assert not policy.model.lazy_inference
            raise ReachedBind

        def close(self):
            pass

    monkeypatch.setattr(service.socket, "socket", lambda *args, **kwargs: FakeServer())
    with pytest.raises(ReachedBind):
        service.serve(socket_path=tmp_path / "never-created.sock", agent="policy", lazy_inference=True)
