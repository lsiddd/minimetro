"""Frozen-policy likelihoods, temporal credit, and bounded PPO updates."""
from copy import deepcopy
from dataclasses import replace

import pytest
import torch

from minimetro_agent.actions import action_features, catalog
from minimetro_agent.model import ModelConfig, NeuralPolicy, ObjectPolicyValue, load_policy, model_payload
from minimetro_agent.ppo import (advantage_targets, clipped_policy_loss, exploration_entropy,
                                 fit_batch, sequence_scores, update_return_scale)
from minimetro_agent.training import TrainConfig


def observation(tick=0):
    return {"tick": tick, "score": 0, "terminal": False,
            "stations": [{"id": 1, "x": 0, "y": 0, "shape": "Circle", "queue": []},
                         {"id": 2, "x": 100, "y": 0, "shape": "Square", "queue": ["Circle"]},
                         {"id": 3, "x": 200, "y": 0, "shape": "Triangle", "queue": []}],
            "lines": [{"index": 0, "stops": [1, 2], "closed": False}],
            "trains": [{"id": 7, "line": 0, "carriages": 0}],
            "stock": {"locomotives": 1, "unlocked_lines": 1}}


def trajectory():
    torch.set_num_threads(1)
    torch.manual_seed(31)
    model = ObjectPolicyValue(ModelConfig(width=16, graph_layers=1))
    policy = NeuralPolicy(model, seed=42, exploration=0.2)
    trace = [{"observation": observation(tick), "decision": policy.act(observation(tick)),
              "reward": reward, "teacher": None}
             for tick, reward in zip(range(0, 300, 60), (0.0, 1.0, 0.0, 5.0, 2.0))]
    return model, trace


def test_gae_respects_terminal_boundary_and_technical_bootstrap():
    advantages, returns = advantage_targets([1, 2], [.5, 1], terminal=False, bootstrap_value=7,
                                            gae_lambda=.5)
    assert advantages == [5.5, 8.0]
    assert returns == [10.0, 9.0]
    advantages, returns = advantage_targets([1, 2], [.5, 1], terminal=True, bootstrap_value=700,
                                            gae_lambda=.5)
    assert advantages == [2.0, 1.0] and returns == [3.0, 2.0]
    assert advantage_targets([1], [0], terminal=False, bootstrap_value=None) is None
    with pytest.raises(ValueError, match="finite"):
        advantage_targets([1], [0], terminal=False, bootstrap_value=float("nan"))


def test_ppo_clips_both_positive_and_negative_advantages():
    log_probability = torch.tensor([2.0, .5]).log().requires_grad_()
    loss, kl, clipped = clipped_policy_loss(log_probability, torch.zeros(2), torch.tensor([1., -1.]), .2)
    assert float(loss.detach()) == pytest.approx(-.2)  # -(1.2 - .8) / 2
    loss.backward()
    torch.testing.assert_close(log_probability.grad, torch.zeros(2))
    assert float(kl) > 0 and float(clipped) == 1


def test_recorded_likelihoods_match_recurrent_unroll_before_any_updates():
    model, trace = trajectory()
    chunk = {"trace": trace, "items": trace[2:], "start": 2}
    logits, values = sequence_scores(model, [chunk], burn_in=2)
    for scores, value, item in zip(logits, values, trace[2:]):
        training = item["decision"].training
        mixture = .8 * scores.softmax(0) + .2 * model.exploration_prior(training["catalog"])
        assert float(mixture[training["action_index"]].log().detach()) == pytest.approx(training["log_probability"], abs=1e-6)
        assert float(value.detach()) == pytest.approx(training["value"], abs=1e-6)


def test_value_normalization_preserves_predictions_and_adam_moments():
    model, trace = trajectory()
    optimizer = torch.optim.AdamW(model.parameters())
    visible = observation()
    actions = catalog(visible)
    _, value, _ = model(visible, actions)
    value.square().backward()
    optimizer.step()
    expected_logits, expected_value, _ = model(visible, actions)
    old_scale = float(model.return_scale)
    parameter = model.value_head[-1].weight
    old_moment = optimizer.state[parameter]["exp_avg"].clone()
    old_variance = optimizer.state[parameter]["exp_avg_sq"].clone()
    update_return_scale(model, optimizer, [100., 200.])
    actual_logits, actual_value, _ = model(visible, actions)
    torch.testing.assert_close(actual_logits, expected_logits)
    torch.testing.assert_close(actual_value, expected_value)
    factor = old_scale / float(model.return_scale)
    torch.testing.assert_close(optimizer.state[parameter]["exp_avg"], old_moment * factor)
    torch.testing.assert_close(optimizer.state[parameter]["exp_avg_sq"], old_variance * factor ** 2)


def test_batch_freezes_behavior_data_and_normalizes_across_games():
    model, trace = trajectory()
    second = deepcopy(trace)
    for item in second:
        item["reward"] += 2
    frozen = [(item["decision"].training["value"], item["decision"].training["log_probability"])
              for item in trace + second]
    before = deepcopy(model.state_dict())
    result = fit_batch(model, torch.optim.AdamW(model.parameters(), lr=.001), [trace, second],
                       [{"terminal": True}, {"terminal": False, "bootstrap_value": 7.0}],
                       TrainConfig(ppo_epochs=2, sequence_length=3, minibatch_size=12))
    assert result["value_samples"] == 10 and result["optimizer_steps"] == 2
    assert result["return_target_mean"] == pytest.approx((32 + 97) / 10)
    assert result["approx_kl"] < .02
    assert any(not torch.equal(value, before[key]) for key, value in model.state_dict().items())
    assert frozen == [(item["decision"].training["value"], item["decision"].training["log_probability"])
                      for item in trace + second]


def test_catalog_multiplicity_does_not_dominate_family_probability():
    model = ObjectPolicyValue(ModelConfig(width=8))
    actions = [{"type": "wait"}] + [{"type": "set_line", "line": 0, "stops": [1, 2]}] * 100
    prior = model.exploration_prior(actions)
    assert float(prior[0]) == pytest.approx(.5)
    assert float(prior[1:].sum()) == pytest.approx(.5)
    legacy = ObjectPolicyValue(ModelConfig(width=8, architecture_version=2))
    assert float(legacy.exploration_prior(actions)[0]) == pytest.approx(1 / 101)


def test_entropy_bonus_does_not_push_balanced_policy_into_largest_family():
    model = ObjectPolicyValue(ModelConfig(width=8))
    actions = [{"type": "wait"}] + [{"type": "set_line", "line": 0, "stops": [1, 2]}] * 100
    prior = model.exploration_prior(actions)
    scores = prior.log().detach().requires_grad_()
    entropy, bonus = exploration_entropy(scores.softmax(0), prior, balanced=True)
    # The previous entropy objective pushes probability away from wait solely
    # because route edits have more encodings, despite equal family mass.
    raw_gradient, = torch.autograd.grad(entropy, scores, retain_graph=True)
    assert float(raw_gradient[0]) < -.5
    bonus.backward()
    torch.testing.assert_close(scores.grad, torch.zeros_like(scores), atol=1e-7, rtol=0)
    assert float(bonus.detach()) == pytest.approx(0, abs=1e-6)
    uniform = torch.full_like(prior, 1 / len(prior))
    assert float(exploration_entropy(uniform, prior, balanced=True)[1]) < -.5
    raw, legacy_bonus = exploration_entropy(uniform, prior, balanced=False)
    torch.testing.assert_close(raw, legacy_bonus)


def test_v3_features_distinguish_connecting_and_removing_service():
    visible = observation()
    extension = {"type": "set_line", "line": 0, "stops": [1, 2, 3], "closed": False}
    deletion = {**extension, "stops": [1]}
    added = action_features(visible, extension, architecture_version=3)
    removed = action_features(visible, deletion, architecture_version=3)
    assert len(added) == 36
    assert added[24] > 0 and added[25] == 0
    assert removed[24] == 0 and removed[25] > 0


def test_v3_checkpoint_roundtrip_preserves_probabilities(tmp_path):
    model, _ = trajectory()
    path = tmp_path / "model.pt"
    torch.save({"schema_version": 1, **model_payload(model)}, path)
    restored, _ = load_policy(path)
    a = NeuralPolicy(model, seed=51)
    b = NeuralPolicy(restored.model, seed=51)
    assert a.act(observation()).plan == b.act(observation()).plan
    assert restored.model.config.architecture_version == 3


def test_potential_rewards_telescope_and_bootstrap_restores_score_units():
    model, _ = trajectory()
    first = observation()
    second = deepcopy(first)
    second["trains"] = []
    final = {**second, "terminal": True}
    assert model.potential(first) > model.potential(second)
    shaped = [3 + model.potential(second) - model.potential(first),
              4 + model.potential(final) - model.potential(second)]
    assert sum(shaped) == pytest.approx(7 - model.potential(first))
    assert model.potential(final) == 0
    # A technical horizon keeps the tail's potential until it is bootstrapped.
    tail_score = 20.0
    prefix = 3 + model.potential(second) - model.potential(first)
    tail = tail_score - model.potential(second)
    assert prefix + tail + model.potential(first) == pytest.approx(23)
    policy = NeuralPolicy(model)
    with torch.no_grad():
        _, shaped_value, _ = model(first, [{"type": "wait"}], policy.hidden)
    assert policy.value(first) == pytest.approx(float(shaped_value) + model.potential(first))


def test_partial_game_keeps_independent_teacher_labels_without_value_targets():
    model, trace = trajectory()
    trace[0]["teacher"] = {"actions": [{"type": "wait"}]}
    result = fit_batch(model, torch.optim.AdamW(model.parameters()), [trace], [{"terminal": False}], TrainConfig())
    assert result["value_samples"] == 0 and result["teacher_samples"] == 1
    assert result["optimizer_steps"] == 1 and result["return_estimator"] == "teacher_only"


@pytest.mark.parametrize("overrides", [{"ppo_epochs": 0}, {"gae_lambda": 2}, {"target_kl": 0},
                                       {"gamma": float("nan")}, {"learning_rate": float("inf")}])
def test_invalid_ppo_settings_fail_before_training(overrides):
    with pytest.raises(ValueError):
        replace(TrainConfig(), **overrides)
