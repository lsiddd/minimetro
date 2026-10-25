"""Technical horizons retain learning targets without inventing a defeat."""
from copy import deepcopy
import math

import pytest
import torch

from minimetro_agent.actions import catalog
from minimetro_agent.model import ModelConfig, NeuralPolicy, ObjectPolicyValue
from minimetro_agent.training import fit_episode


def observation(tick=0):
    return {"schema_version": 1, "tick": tick, "elapsed_seconds": tick / 60,
            "score": 0, "terminal": False, "revision": 0, "upgrade_offers": [],
            "stations": [{"id": 1, "x": 0, "y": 0, "shape": "Circle", "queue": []},
                         {"id": 2, "x": 100, "y": 0, "shape": "Square", "queue": ["Circle"]}],
            "lines": [{"index": 0, "stops": [], "closed": False}], "trains": [],
            "stock": {"locomotives": 2, "unlocked_lines": 1}}


def trajectory():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    model = ObjectPolicyValue(ModelConfig(width=16, graph_layers=1))
    policy = NeuralPolicy(model, seed=3, exploration=0.2)
    trace = []
    for index, reward in enumerate((1.0, 2.0)):
        current = observation(index * 60)
        trace.append({"observation": current, "decision": policy.act(current),
                      "reward": reward, "teacher": None})
    return model, trace


def test_truncated_episode_uses_frozen_tail_estimate_and_updates_weights():
    model, trace = trajectory()
    before = deepcopy(model.state_dict())
    result = fit_episode(model, torch.optim.AdamW(model.parameters()), trace,
                         terminal=False, bootstrap_value=7.0)
    # Rewards [1, 2] and a remaining value of 7 give returns [10, 9].
    assert result["return_target_mean"] == 9.5
    assert result["bootstrap_value"] == 7.0
    assert result["return_estimator"] == "bootstrapped"
    assert result["value_samples"] == 2 and result["optimizer_steps"] == 1
    assert any(not torch.equal(value, before[key]) for key, value in model.state_dict().items())


def test_terminal_return_ignores_the_remaining_value():
    model, trace = trajectory()
    result = fit_episode(model, torch.optim.AdamW(model.parameters()), trace,
                         terminal=True, bootstrap_value=700.0)
    assert result["return_estimator"] == "monte_carlo"
    assert result["return_target_mean"] == 2.5  # Complete returns [3, 2].
    assert result["bootstrap_value"] == 0.0


def test_unfinished_episode_can_distill_teacher_without_fabricated_value_targets():
    model, trace = trajectory()
    action = next(action for action in catalog(trace[0]["observation"])
                  if action["type"] == "set_line")
    trace[0]["teacher"] = {"actions": [action]}
    result = fit_episode(model, torch.optim.AdamW(model.parameters()), trace, terminal=False)
    assert result["optimizer_steps"] == 1 and result["teacher_samples"] == 1
    assert result["value_samples"] == 0 and result["return_estimator"] == "teacher_only"
    assert result["return_target_mean"] is None


@pytest.mark.parametrize("tail", [math.nan, math.inf, -math.inf])
def test_nonfinite_tail_is_rejected_before_mutating_model(tail):
    model, trace = trajectory()
    before = deepcopy(model.state_dict())
    with pytest.raises(ValueError, match="finite"):
        fit_episode(model, torch.optim.AdamW(model.parameters()), trace,
                    terminal=False, bootstrap_value=tail)
    assert all(torch.equal(value, before[key]) for key, value in model.state_dict().items())


def test_vectorized_chunk_preserves_recurrent_scalar_update():
    model, trace = trajectory()
    reference = deepcopy(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.01)
    reference.return_scale.fill_(10.0)
    hidden = trace[0]["decision"].training["hidden"].detach()
    terms = []
    for item, target in zip(trace, (10.0, 9.0)):
        training = item["decision"].training
        logits, value, hidden = reference(item["observation"], training["catalog"], hidden)
        probabilities = torch.softmax(logits, dim=0)
        epsilon = training["exploration"]
        mixture = (1 - epsilon) * probabilities + epsilon / len(probabilities)
        advantage = ((target - value.detach()) / reference.return_scale).clamp(-10, 10)
        entropy = -(mixture * mixture.clamp_min(1e-9).log()).sum()
        terms.append(-mixture[training["action_index"]].clamp_min(1e-9).log() * advantage
                     + 0.5 * ((value - target) / reference.return_scale).square() - 0.01 * entropy)
    torch.stack(terms).mean().backward()
    torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.0)
    reference_optimizer.step()
    fit_episode(model, optimizer, trace, terminal=False, bootstrap_value=7.0)
    for key, expected in reference.state_dict().items():
        torch.testing.assert_close(model.state_dict()[key], expected, atol=2e-6, rtol=2e-5)
