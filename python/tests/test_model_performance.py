"""Batched graph inference preserves state, gradients and route identity."""
import copy

import numpy as np
import pytest
import torch

from minimetro_agent.actions import action_features, catalog
from minimetro_agent.model import ModelConfig, NeuralPolicy, ObjectPolicyValue, load_policy, model_payload


def observation(offset=0):
    return {
        "tick": offset,
        "stations": [
            {"id": index, "x": x, "y": y, "shape": "circle", "queue": ["triangle"] * index}
            for index, (x, y) in enumerate(((-200, 0), (0, 100), (0, -100), (200, 0)))
        ],
        "lines": [{"index": 0, "stops": [0, 1, 3], "closed": False}],
        "trains": [],
        "stock": {"unlocked_lines": 1, "locomotives": 1},
    }


def test_ordered_route_encoder_distinguishes_equal_length_permutations():
    torch.manual_seed(42)
    model = ObjectPolicyValue(ModelConfig(width=16)).eval()
    visible = observation()
    first = {"type": "set_line", "line": 0, "stops": [0, 1, 2, 3], "closed": False}
    second = {**first, "stops": [0, 2, 1, 3]}
    # Endpoints, length and station set coincide: the old averaged encoding
    # could not represent these different traversals at all.
    assert action_features(visible, first) == action_features(visible, second)
    logits, _, _ = model(visible, [first, second])
    assert not torch.isclose(logits[0], logits[1], atol=1e-7, rtol=1e-6)


def test_upgrade_actions_describe_offered_resources_and_preserve_legacy_encoding():
    torch.manual_seed(14)
    model = ObjectPolicyValue(ModelConfig(width=16)).eval()
    first = {**observation(), "upgrade_offers": ["Line", "Carriage"]}
    second = {**first, "upgrade_offers": ["Carriage", "Line"]}
    choices = catalog(first)
    action = choices[0]
    assert action_features(first, action) == action_features(second, action)
    assert action_features(first, action, architecture_version=2)[12:16] == [1, 0, 0, 0]
    assert action_features(second, action, architecture_version=2)[12:16] == [0, 1, 0, 0]
    first_logits, first_value, _ = model(first, choices)
    second_logits, second_value, _ = model(second, choices)
    assert not torch.allclose(first_logits, second_logits, atol=1e-7, rtol=1e-6)
    # Swapping display positions does not change the set of available rewards.
    torch.testing.assert_close(first_value, second_value)
    legacy = ObjectPolicyValue(ModelConfig(width=16, architecture_version=1)).eval()
    for before, after in zip(legacy(first, choices), legacy(second, choices)):
        torch.testing.assert_close(before, after)


def test_disjoint_batch_matches_single_graph_values_memory_and_gradients():
    torch.manual_seed(7)
    batched = ObjectPolicyValue(ModelConfig(width=16))
    separate = copy.deepcopy(batched)
    observations = [observation(12), observation(34)]
    observations[1]["stations"].append({"id": 4, "x": 340, "y": 100, "shape": "square", "queue": []})
    actions = [catalog(observations[0], limit=12), catalog(observations[1], limit=19)]
    hidden = torch.randn(2, 16)
    logits, values, memory = batched.forward_batch(observations, actions, hidden)
    singles = [separate(visible, choices, hidden[index:index + 1])
               for index, (visible, choices) in enumerate(zip(observations, actions))]
    for index, (scores, value, next_hidden) in enumerate(singles):
        torch.testing.assert_close(logits[index], scores, atol=2e-7, rtol=2e-5)
        torch.testing.assert_close(values[index], value, atol=2e-7, rtol=2e-5)
        torch.testing.assert_close(memory[index:index + 1], next_hidden, atol=2e-7, rtol=2e-5)
    (sum(scores.square().sum() for scores in logits) + values.square().sum()).backward()
    sum(scores.square().sum() + value.square().sum() for scores, value, _ in singles).backward()
    for (name, parameter), (_, reference) in zip(batched.named_parameters(), separate.named_parameters()):
        assert parameter.grad is not None, name
        torch.testing.assert_close(parameter.grad, reference.grad, atol=2e-5, rtol=3e-4)


def test_shared_encoder_preserves_recurrent_sequence_gradients():
    torch.manual_seed(11)
    together = ObjectPolicyValue(ModelConfig(width=16))
    sequential = copy.deepcopy(together)
    observations = [observation(tick) for tick in (0, 60, 120)]
    actions = [catalog(visible, limit=8) for visible in observations]
    encoded = together.encode_batch(observations)
    hidden = together.initial_state()
    memories = []
    for index in range(len(observations)):
        hidden = together.memory(encoded[2][index:index + 1], hidden)
        memories.append(hidden)
    logits, values = together.score_batch(observations, actions, encoded, torch.cat(memories))
    hidden = sequential.initial_state()
    reference_logits, reference_values = [], []
    for visible, choices in zip(observations, actions):
        scores, value, hidden = sequential(visible, choices, hidden)
        reference_logits.append(scores)
        reference_values.append(value)
    torch.testing.assert_close(values, torch.stack(reference_values), atol=2e-7, rtol=2e-5)
    for scores, reference in zip(logits, reference_logits):
        torch.testing.assert_close(scores, reference, atol=2e-7, rtol=2e-5)
    (sum(scores.square().sum() for scores in logits) + values.square().sum()).backward()
    (sum(scores.square().sum() for scores in reference_logits)
     + torch.stack(reference_values).square().sum()).backward()
    for (name, parameter), (_, reference) in zip(together.named_parameters(), sequential.named_parameters()):
        assert parameter.grad is not None, name
        torch.testing.assert_close(parameter.grad, reference.grad, atol=2e-5, rtol=3e-4)


@pytest.mark.parametrize("deterministic", [False, True])
def test_policy_batch_keeps_independent_rng_and_recurrent_histories(deterministic):
    torch.manual_seed(9)
    model = ObjectPolicyValue(ModelConfig(width=16)).eval()
    singles = [NeuralPolicy(model, seed=seed, exploration=.2) for seed in (3, 15)]
    batches = [policy.fork() for policy in singles]
    for step in range(3):
        observations = [observation(step * 60), observation(step * 60 + 10)]
        expected = [policy.act(visible, deterministic=deterministic)
                    for policy, visible in zip(singles, observations)]
        actual = NeuralPolicy.act_batch(batches, observations, deterministic=deterministic)
        for single, batch, first, second in zip(singles, batches, expected, actual):
            assert first.plan == second.plan
            assert first.training["action_index"] == second.training["action_index"]
            np.testing.assert_equal(single.rng.bit_generator.state, batch.rng.bit_generator.state)
            torch.testing.assert_close(single.hidden, batch.hidden, atol=2e-7, rtol=2e-5)
            torch.testing.assert_close(first.training["hidden"], second.training["hidden"], atol=2e-7, rtol=2e-5)


def test_model_checkpoint_versions_are_explicit_and_roundtrip(tmp_path):
    visible = observation()
    choices = catalog(visible, limit=10)
    for version in (1, 2):
        model = ObjectPolicyValue(ModelConfig(width=16, architecture_version=version)).eval()
        payload = {"schema_version": 1, **model_payload(model)}
        if version == 1:
            del payload["model_config"]["architecture_version"]
        path = tmp_path / f"model-v{version}.pt"
        torch.save(payload, path)
        if version == 1:
            with pytest.warns(UserWarning, match="legacy model architecture v1"):
                policy, _ = load_policy(path)
        else:
            policy, _ = load_policy(path)
        assert policy.model.config.architecture_version == version
        assert hasattr(policy.model, "route_segments") == (version == 2)
        for before, after in zip(model(visible, choices), policy.model(visible, choices)):
            torch.testing.assert_close(before, after)
    with pytest.raises(ValueError, match="unsupported model architecture"):
        ModelConfig.from_checkpoint({"architecture_version": 999})


def test_batch_rejects_shared_mutable_policy_slots_and_mixed_models():
    policy = NeuralPolicy(ObjectPolicyValue(ModelConfig(width=8)))
    with pytest.raises(ValueError, match="independent policy state"):
        NeuralPolicy.act_batch([policy, policy], [observation(), observation()])
    other = NeuralPolicy(ObjectPolicyValue(ModelConfig(width=8)))
    with pytest.raises(ValueError, match="share the same model"):
        NeuralPolicy.act_batch([policy, other], [observation(), observation()])
