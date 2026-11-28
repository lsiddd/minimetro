"""Lazy scoring preserves the full joint policy and its PPO behavior records."""
import math
import random
from collections import defaultdict
from copy import deepcopy

import numpy as np
import pytest
import torch
from minimetro_agent.contracts import RULES_VERSION
from minimetro_agent.features.plans import family, object_key
from minimetro_agent.policy.distribution import choose_interval, select_hierarchical
from minimetro_agent.policy.loading import (
    ModelConfig,
    NeuralPolicy,
    build_model,
    load_policy,
    model_payload,
)


def inputs():
    shapes = ("Circle", "Square", "Triangle")
    observation = {
        "schema_version": 2, "rules_version": RULES_VERSION, "map": "London", "mode": "Normal", "tick": 0,
        "elapsed_seconds": 0.0, "score": 0, "terminal": False, "revision": 0,
        "upgrade_offers": [],
        "stations": [{"id": index, "x": index * 100 - 200, "y": (index % 2) * 200 - 100,
                      "shape": shapes[index - 1], "queue": ["Circle"] * (index - 1),
                      "pressure": .1 * index, "interchange": False} for index in range(1, 4)],
        "lines": [{"index": 0, "stops": [1, 2], "closed": False},
                  {"index": 1, "stops": [], "closed": False}],
        "trains": [],
        "stock": {"unlocked_lines": 2, "tunnels": 3, "locomotives": 2,
                  "carriages": 1, "interchanges": 0},
    }

    def candidate(kind, action, duration=1):
        return {"type": "plan", "family": kind, "actions": [action],
                "duration": duration, "grammar_version": 1}

    def wait(duration):
        return candidate("wait", {"type": "wait"}, duration)

    def route(line, stops):
        return candidate("extend", {"type": "set_line", "line": line,
                                    "stops": stops, "closed": False})

    def deploy(line):
        return candidate("deploy_train", {"type": "deploy_train", "line": line})

    # Interleaved groups expose accidental use of the flat catalog's CDF order.
    actions = [wait(1), route(0, [1, 3]), deploy(1), route(1, [2, 3]), wait(2),
               route(0, [1, 2, 3]), deploy(0), route(1, [1, 3]), wait(4), route(1, [1, 2, 3])]
    return observation, actions


def model():
    torch.set_num_threads(1)
    torch.manual_seed(7)
    return build_model(ModelConfig(width=16, graph_layers=2, architecture_version=7)).eval()


def grouped_indices(actions):
    groups = defaultdict(lambda: defaultdict(list))
    for index, action in enumerate(actions):
        groups[family(action)][object_key(action)].append(index)
    return groups


@pytest.mark.parametrize("epsilon", [0.0, 0.005, 0.37, 1.0])
def test_selected_joint_log_probability_matches_full_distribution_at_every_candidate(epsilon):
    network = model()
    observation, actions = inputs()
    original = deepcopy((observation, actions))
    hidden, context = network.initial_state(), [.1] * 32
    with torch.no_grad():
        logits, values, next_hidden = network.forward_batch(
            [observation], [actions], hidden, contexts=[context])
        mixture = (1 - epsilon) * logits[0].softmax(0) + epsilon * network.exploration_prior(actions)
        intervals, threshold = [], 0.0
        for objects in grouped_indices(actions).values():
            for indices in objects.values():
                for index in indices:
                    intervals.append((index, threshold + float(mixture[index]) / 2))
                    threshold += float(mixture[index])
        selected, logs, lazy_values, lazy_hidden = select_hierarchical(
            network, [observation] * len(intervals), [actions] * len(intervals),
            hidden.repeat(len(intervals), 1), contexts=[context] * len(intervals),
            explorations=[epsilon] * len(intervals),
            uniforms=[uniform for _, uniform in intervals], deterministic=False)
    assert selected == [index for index, _ in intervals]
    for index, log in zip(selected, logs):
        assert log == pytest.approx(math.log(float(mixture[index])), abs=2e-6)
    torch.testing.assert_close(lazy_values, values.repeat(len(intervals)), atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(lazy_hidden, next_hidden.repeat(len(intervals), 1), atol=2e-6, rtol=2e-5)
    assert (observation, actions) == original


@pytest.mark.parametrize("epsilon", [0.0, 0.005, 0.37])
def test_deterministic_decision_matches_full_hierarchical_decoder(epsilon):
    network = model()
    observation, actions = inputs()
    hidden, context = network.initial_state(), [0.0] * 32
    with torch.no_grad():
        logits, _, _ = network.forward_batch([observation], [actions], hidden, contexts=[context])
        mixture = (1 - epsilon) * logits[0].softmax(0) + epsilon * network.exploration_prior(actions)
        expected = network.select_deterministic(actions, mixture)
        selected, logs, _, _ = select_hierarchical(
            network, [observation], [actions], hidden, contexts=[context],
            explorations=[epsilon], uniforms=[None], deterministic=True)
    assert selected == [expected]
    assert logs[0] == pytest.approx(math.log(float(mixture[expected])), abs=2e-6)


def test_nested_cdf_frequencies_match_full_interleaved_joint_law():
    network = model()
    observation, actions = inputs()
    epsilon = .37
    with torch.no_grad():
        logits, _, _ = network.forward_batch([observation], [actions], contexts=[[0.0] * 32])
        mixture = ((1 - epsilon) * logits[0].softmax(0)
                   + epsilon * network.exploration_prior(actions)).tolist()
    groups = [list(objects.values()) for objects in grouped_indices(actions).values()]
    family_masses = [sum(mixture[index] for indices in objects for index in indices) for objects in groups]
    rng, counts, samples = random.Random(71), [0] * len(actions), 25000
    for _ in range(samples):
        family_index, uniform = choose_interval(family_masses, rng.random())
        objects = groups[family_index]
        object_index, uniform = choose_interval(
            [sum(mixture[index] for index in indices) for indices in objects], uniform)
        indices = objects[object_index]
        plan_index, _ = choose_interval([mixture[index] for index in indices], uniform)
        counts[indices[plan_index]] += 1
    assert max(abs(count / samples - expected) for count, expected in zip(counts, mixture)) < .015


def test_lazy_policy_keeps_complete_ppo_catalog_and_consumes_one_rng_draw(monkeypatch):
    network = model()
    observation, actions = inputs()
    policy = NeuralPolicy(network, seed=71, exploration=.37)
    monkeypatch.setattr(policy, "available_candidates", lambda _: actions)
    random_reference = np.random.default_rng(71)
    random_reference.random()
    decision = policy.act(observation)
    assert policy.rng.bit_generator.state == random_reference.bit_generator.state
    assert decision.training["catalog"] == actions
    assert decision.plan == network.candidate_plan(actions[decision.training["action_index"]])
    assert decision.training["hidden"].shape == (1, network.config.width)
    with torch.no_grad():
        logits, _, _ = network.forward_batch(
            [observation], [actions], decision.training["hidden"],
            contexts=[decision.training["context"]])
        mixture = .63 * logits[0].softmax(0) + .37 * network.exploration_prior(actions)
    expected = math.log(float(mixture[decision.training["action_index"]]))
    assert decision.training["log_probability"] == pytest.approx(expected, abs=2e-6)


@pytest.mark.parametrize("kind", ["terminal", "upgrade"])
@pytest.mark.parametrize("epsilon", [0.0, 1.0])
def test_singleton_terminal_and_upgrade_catalogs_preserve_joint_law(kind, epsilon):
    network = model()
    observation, _ = inputs()
    if kind == "terminal":
        observation["terminal"] = True
    else:
        observation["upgrade_offers"] = ["Tunnels", "Carriage"]
    actions = network.candidates(observation)
    hidden, context = network.initial_state(), [0.0] * 32
    with torch.no_grad():
        logits, values, next_hidden = network.forward_batch(
            [observation], [actions], hidden, contexts=[context])
        mixture = (1 - epsilon) * logits[0].softmax(0) + epsilon * network.exploration_prior(actions)
        selected, logs, lazy_values, lazy_hidden = select_hierarchical(
            network, [observation], [actions], hidden, contexts=[context],
            explorations=[epsilon], uniforms=[.71], deterministic=False)
    assert logs[0] == pytest.approx(math.log(float(mixture[selected[0]])), abs=2e-6)
    torch.testing.assert_close(lazy_values, values)
    torch.testing.assert_close(lazy_hidden, next_hidden)
    if kind == "terminal":
        assert selected == [0] and logs == [0.0]


def test_uniform_prior_ties_follow_first_hierarchy_entry_without_changing_joint_mass():
    network = model()
    observation, actions = inputs()
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.zero_()
        selected, logs, _, _ = select_hierarchical(
            network, [observation], [actions], network.initial_state(),
            contexts=[[0.0] * 32], explorations=[1.0], uniforms=[None], deterministic=True)
    # Flat float32 sums can break equal-family ties according to catalog size.
    # The nested decoder uses the first family/object/plan on an exact tie.
    assert selected == [0]
    assert logs[0] == pytest.approx(math.log(1 / 9), abs=2e-7)


def test_checkpoint_roundtrip_width128_preserves_lazy_joint_likelihood(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(71)
    original = build_model(ModelConfig(width=128, graph_layers=4, architecture_version=7)).eval()
    path = tmp_path / "policy.pt"
    torch.save({"schema_version": 2, **model_payload(original)}, path)
    policy, _ = load_policy(path)
    network = policy.model
    assert network.lazy_inference and network.config.width == 128
    observation, actions = inputs()
    hidden, context = network.initial_state(), [0.0] * 32
    with torch.no_grad():
        logits, values, memory = network.forward_batch([observation], [actions], hidden, contexts=[context])
        mixture = .995 * logits[0].softmax(0) + .005 * network.exploration_prior(actions)
        expected = network.select_deterministic(actions, mixture)
        selected, logs, actual_values, actual_memory = select_hierarchical(
            network, [observation], [actions], hidden, contexts=[context],
            explorations=[.005], uniforms=[None], deterministic=True)
    assert selected == [expected]
    assert logs[0] == pytest.approx(math.log(float(mixture[expected])), abs=2e-6)
    torch.testing.assert_close(actual_values, values)
    torch.testing.assert_close(actual_memory, memory)


def test_lazy_opt_out_preserves_the_original_flat_seed_mapping(monkeypatch):
    network = model()
    network.lazy_inference = False
    observation, actions = inputs()
    policy = NeuralPolicy(network, seed=71, exploration=.37)
    monkeypatch.setattr(policy, "available_candidates", lambda _: actions)
    with torch.no_grad():
        logits, _, _ = network.forward_batch([observation], [actions], contexts=[[0.0] * 32])
        mixture = .63 * logits[0].softmax(0) + .37 * network.exploration_prior(actions)
    reference_rng = np.random.default_rng(71)
    expected = int(reference_rng.choice(len(actions), p=mixture.numpy()))

    def reject_lazy(*_args, **_kwargs):
        raise AssertionError("lazy scorer used despite opt-out")

    monkeypatch.setattr("minimetro_agent.policy.distribution.select_hierarchical", reject_lazy)
    decision = policy.act(observation)
    assert decision.training["action_index"] == expected
    assert policy.rng.bit_generator.state == reference_rng.bit_generator.state
