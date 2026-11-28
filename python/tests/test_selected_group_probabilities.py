"""Tiny differentiable actor tests; no native features, simulator, rollout or benchmark."""
import math
from collections import defaultdict
from copy import deepcopy

import pytest
import torch
from minimetro_agent.contracts import RULES_VERSION
from minimetro_agent.engine import native as native
from minimetro_agent.features.plan_features import reference_plan_features
from minimetro_agent.features.plans import FAMILIES, family, object_key
from minimetro_agent.learning.ppo import clipped_policy_loss
from minimetro_agent.policy.loading import ModelConfig, NeuralPolicy, build_model
from minimetro_agent.policy.network import PlanPolicyValue


@pytest.fixture(autouse=True)
def reference_features_only(monkeypatch):
    torch.set_num_threads(1)

    def forbidden(*args, **kwargs):
        raise AssertionError("this toy test must not access the native module")

    monkeypatch.setattr(native, "native_module", forbidden)
    monkeypatch.setattr(PlanPolicyValue, "_plan_features",
                        staticmethod(reference_plan_features))


def scene(tick=60):
    return {"schema_version": 2, "rules_version": RULES_VERSION, "map": "London", "mode": "Normal", "tick": tick,
            "elapsed_seconds": tick / 60, "score": tick / 60, "terminal": False,
            "stations": [{"id": index, "x": x, "y": y, "shape": shape,
                          "queue": ["Square"] if index == 1 else [], "pressure": index / 16,
                          "interchange": index == 4}
                         for index, x, y, shape in ((1, -120., -80., "Circle"),
                                                    (2, 80., 30., "Square"),
                                                    (3, 160., 70., "Triangle"),
                                                    (4, -40., 150., "Circle"))],
            "lines": [{"index": 0, "stops": [1, 2, 3], "closed": False},
                      {"index": 1, "stops": [1, 3, 4], "closed": False},
                      {"index": 2, "stops": [2, 4], "closed": False}],
            "trains": [{"id": identity, "line": line, "x": x, "y": y, "angle": 0.,
                        "carriages": 1, "passengers": []}
                       for identity, line, x, y in ((11, 0, -100., -50.), (22, 0, 140., 60.),
                                                    (33, 1, -20., 120.))],
            "stock": {"unlocked_lines": 3, "locomotives": 1, "carriages": 1,
                      "tunnels": 3, "interchanges": 1}}


def plan(kind, *actions, duration=1):
    return {"type": "plan", "actions": list(actions), "family": kind,
            "duration": duration, "grammar_version": 1}


def route(line, stops):
    return {"type": "set_line", "line": line, "stops": stops, "closed": False}


def catalog():
    # Interleaved groups, identical objects in different families, singleton
    # groups, and ordered/source-target operands all occur in this support.
    return [plan("wait", {"type": "wait"}),
            plan("extend", route(0, [1, 2, 3, 4])),
            plan("remove", route(1, [1, 3])),
            plan("extend", route(1, [1, 3, 4, 2])),
            plan("wait", {"type": "wait"}, duration=4),
            plan("extend", route(0, [4, 1, 2, 3]), duration=2),
            plan("remove", route(0, [1, 2])),
            plan("remove", route(1, [3, 4]), duration=4),
            plan("reorder", route(0, [2, 1, 3])),
            plan("move_train", {"type": "move_train", "train": 11, "line": 1}),
            plan("move_carriage", {"type": "move_carriage", "train": 11, "target": 22}),
            plan("move_carriage", {"type": "move_carriage", "train": 22, "target": 11}),
            plan("move_train", {"type": "move_train", "train": 22, "line": 1}, duration=2),
            plan("attach_carriage", {"type": "attach_carriage", "train": 33}),
            plan("install_interchange", {"type": "install_interchange", "station": 2}),
            plan("install_interchange", {"type": "install_interchange", "station": 3}),
            plan("route_fleet", route(2, [2, 4, 3]), {"type": "deploy_train", "line": 2})]


def masked_catalogs(kind):
    actions = catalog()
    if kind == "full":
        return [deepcopy(actions), deepcopy(actions[:-3]), deepcopy(actions[2:10])]
    if kind == "masked":
        return [[deepcopy(actions[index]) for index in indices]
                for indices in ((0, 1, 3, 4, 5, 6, 8, 10, 15), (1, 2, 6, 7), (4,))]
    seen, singletons = set(), []
    for action in actions:
        group = family(action), object_key(action)
        if group not in seen:
            singletons.append(deepcopy(action))
            seen.add(group)
    return [singletons, deepcopy(singletons[1:8]), deepcopy(singletons[4:])]


def history(before, previous):
    return {"schema_version": 2, "transition": [index / 1000 for index in range(32)],
            "previous_observation": deepcopy(before), "previous_candidate": deepcopy(previous)}


def inputs(version, kind):
    observations = [scene(tick) for tick in (60, 120, 180)]
    catalogs = masked_catalogs(kind)
    contexts = ([history(scene(0), catalog()[11]), history(scene(60), catalog()[16]),
                 history(scene(120), catalog()[9])] if version == 5
                else [[(index + graph) / 1000 for index in range(32)] for graph in range(3)])
    return observations, catalogs, contexts


def network(version):
    torch.manual_seed(71)
    return build_model(ModelConfig(width=8, graph_layers=1, architecture_version=version,
                                   shaping_coefficient=0.)).eval()


def encode(model, observations, contexts):
    encoded = model.encode_batch(observations, contexts=contexts)
    previous = torch.linspace(-.2, .3, len(observations) * 8).reshape(-1, 8).requires_grad_()
    hidden = model.memory(encoded[2], previous)
    return encoded, hidden, previous


def full_selected(model, observations, catalogs, selected, encoded, hidden, epsilons):
    scores, _ = model.score_batch(observations, catalogs, encoded, hidden)
    return torch.stack([((1 - epsilon) * score.softmax(0) + epsilon * model.exploration_prior(actions))[index]
                        .clamp_min(1e-12).log()
                        for score, actions, index, epsilon in zip(scores, catalogs, selected, epsilons)])


@pytest.mark.parametrize("version", [7])
@pytest.mark.parametrize("epsilon", [0., .005, .2, 1.])
@pytest.mark.parametrize("kind", ["full", "masked", "singletons"])
def test_selected_logprob_ppo_loss_and_every_parameter_gradient_match_full(version, epsilon, kind):
    full, partial = network(version), network(version)
    observations, catalogs, contexts = inputs(version, kind)
    untouched = deepcopy((observations, catalogs, contexts))
    selected = [min(index, len(actions) - 1) for index, actions in zip((5, 2, 6), catalogs)]
    epsilons = [epsilon] * len(catalogs)
    encoded, hidden, previous = encode(full, observations, contexts)
    reference = full_selected(full, observations, catalogs, selected, encoded, hidden, epsilons)
    encoded, hidden, previous_partial = encode(partial, observations, contexts)
    result = partial.selected_log_probabilities(observations, catalogs, selected, encoded, hidden,
                                                 explorations=epsilons)
    torch.testing.assert_close(result["log_probability"], reference, atol=5e-7, rtol=2e-6)
    old = reference.detach() + reference.new_tensor([.3, -.2, .01])
    advantages = reference.new_tensor([1.1, -.7, .2])
    full_loss = clipped_policy_loss(reference, old, advantages, .2)[0]
    partial_loss = clipped_policy_loss(result["log_probability"], old, advantages, .2)[0]
    torch.testing.assert_close(partial_loss, full_loss, atol=5e-7, rtol=2e-6)
    weights = reference.new_tensor([.3, -.7, 1.1])
    (full_loss + (reference * weights).sum()).backward()
    (partial_loss + (result["log_probability"] * weights).sum()).backward()
    for (name, parameter), (other, candidate) in zip(full.named_parameters(), partial.named_parameters()):
        assert name == other
        assert (parameter.grad is None) == (candidate.grad is None), name
        if parameter.grad is not None:
            torch.testing.assert_close(candidate.grad, parameter.grad, atol=2e-6, rtol=5e-5, msg=name)
    torch.testing.assert_close(previous_partial.grad, previous.grad, atol=2e-6, rtol=5e-5)
    assert (observations, catalogs, contexts) == untouched
    if kind == "singletons":
        assert torch.count_nonzero(result["conditional_log_probability"]) == 0
        assert partial.action_head[0].weight.grad.abs().max() < 1e-7
        if epsilon < 1:
            assert partial.family_head.weight.grad.abs().sum() > 0
            assert partial.object_head[0].weight.grad.abs().sum() > 0
    if version == 5 and epsilon < 1:
        assert partial.previous_action_project[0].weight.grad.abs().sum() > 0
        assert partial.operand_project[0].weight.grad.abs().sum() > 0


@pytest.mark.parametrize("version", [7])
def test_every_action_and_parent_metadata_match_the_full_distribution(version):
    model = network(version)
    actions = catalog()
    observations = [scene()] * len(actions)
    catalogs = [actions] * len(actions)
    contexts = [history(scene(0), actions[11])] * len(actions) if version == 5 else [[0.] * 32] * len(actions)
    encoded, hidden, _ = encode(model, observations, contexts)
    result = model.selected_log_probabilities(observations, catalogs, list(range(len(actions))), encoded, hidden,
                                               explorations=[.005] * len(actions))
    scores, _ = model.score_batch(observations, catalogs, encoded, hidden)
    groups = defaultdict(list)
    for index, action in enumerate(actions):
        groups[(family(action), object_key(action))].append(index)
    for row, selected in enumerate(range(len(actions))):
        prior = model.exploration_prior(actions)
        expected = ((1 - .005) * scores[row].softmax(0) + .005 * prior)[selected].log()
        torch.testing.assert_close(result["log_probability"][row], expected, atol=5e-7, rtol=2e-6)
        indices = groups[(family(actions[selected]), object_key(actions[selected]))]
        assert result["selected_candidate_indices"][row] == tuple(indices)
        assert int(result["selected_local_indices"][row]) == indices.index(selected)
        torch.testing.assert_close(result["conditional_log_probabilities"][row].exp(),
                                   scores[row][indices].softmax(0), atol=2e-7, rtol=2e-6)
        torch.testing.assert_close(result["log_prior"][row], prior[selected].log())
        for group in (result["group_graph_indices"] == row).nonzero().flatten().tolist():
            # Family identifiers are global grammar enums, not node identities.
            key = FAMILIES[int(result["group_family_indices"][group])], result["group_object_keys"][group]
            expected_indices = groups[key]
            torch.testing.assert_close(result["group_policy_log_probabilities"][group].exp(),
                                       scores[row][expected_indices].exp().sum(), atol=2e-7, rtol=2e-6)
            torch.testing.assert_close(result["group_log_priors"][group].exp(), prior[expected_indices].sum())
            assert int(result["group_sizes"][group]) == len(expected_indices)
        total = result["family_log_probability"][row] + result["object_log_probability"][row] \
            + result["conditional_log_probability"][row]
        torch.testing.assert_close(result["policy_log_probability"][row], total)


@pytest.mark.parametrize("version", [7])
def test_only_selected_groups_are_embedded_and_cpu_caches_do_not_cache_learned_tensors(monkeypatch, version):
    model = network(version)
    observations, catalogs, contexts = inputs(version, "full")
    from minimetro_agent.features.prepared import freeze
    observations, catalogs, contexts = freeze(observations), freeze(catalogs), freeze(contexts)
    encoded, hidden, _ = encode(model, observations, contexts)
    selected = [5, 2, 2]
    actual_embeddings, captured = model.plan_embeddings, []

    def observe(observations, actions, encoded):
        captured.append(actions)
        return actual_embeddings(observations, actions, encoded)

    monkeypatch.setattr(model, "plan_embeddings", observe)
    with model.cached_features():
        first = model.selected_log_probabilities(observations, catalogs, selected, encoded, hidden)
        first_groups = captured[-1]
        assert sum(map(len, first_groups)) < sum(map(len, catalogs))
        for actions, original, index in zip(first_groups, catalogs, selected):
            expected = [action for action in original
                        if (family(action), object_key(action)) == (family(original[index]), object_key(original[index]))]
            assert actions == expected
        # Same CPU input lists survive; no learned embedding/score does.
        before = first["log_probability"].detach().clone()
        with torch.no_grad():
            model.action_head[-1].weight.add_(torch.linspace(-.1, .2, 8))
        second = model.selected_log_probabilities(observations, catalogs, selected, encoded, hidden)
        assert all(first is second for first, second in zip(first_groups, captured[-1]))
        assert not torch.equal(before, second["log_probability"])
        grouped = [entry[1] for key, entry in model._feature_caches.entries.items()
                   if key[0] == "candidate_group"]
        assert len(grouped) == len(selected)
        assert all(isinstance(action, dict) for group in grouped for action in group)
    assert model._feature_caches is None


@pytest.mark.parametrize("version", [7])
def test_route_factorization_threshold_differs_but_all_parameter_gradients_agree(monkeypatch, version):
    full, partial = network(version), network(version)
    observations, contexts = [scene()], [[0.] * 32]
    actions = []
    for kind, routes in (("extend", ([1, 2, 3, 4], [4, 1, 2, 3])),
                         ("remove", ([1, 2], [2, 3])),
                         ("reorder", ([1, 3, 2], [3, 2, 1])),
                         ("close", ([1, 2, 3], [3, 2, 1]))):
        for line in range(3):
            for stops in routes:
                command = {**route(line, list(stops)), "closed": kind == "close"}
                actions.append(plan(kind, command))
    branches = []
    for model in (full, partial):
        original = model._route_embeddings

        def capture(nodes, starts, ends, positions, original=original):
            branches.append(len(starts) > 2 * len(nodes))
            return original(nodes, starts, ends, positions)

        monkeypatch.setattr(model, "_route_embeddings", capture)
    encoded, hidden, _ = encode(full, observations, contexts)
    reference = full_selected(full, observations, [actions], [1], encoded, hidden, [.005])
    encoded, hidden, _ = encode(partial, observations, contexts)
    actual = partial.selected_log_probabilities(observations, [actions], torch.tensor([1]), encoded, hidden,
                                                explorations=torch.tensor([.005]))["log_probability"]
    assert branches == [True, False]
    torch.testing.assert_close(actual, reference, atol=5e-7, rtol=2e-6)
    reference.sum().backward()
    actual.sum().backward()
    for (name, parameter), (_, other) in zip(full.named_parameters(), partial.named_parameters()):
        assert (parameter.grad is None) == (other.grad is None), name
        if parameter.grad is not None:
            torch.testing.assert_close(parameter.grad, other.grad, atol=2e-6, rtol=5e-5, msg=name)


@pytest.mark.parametrize("version", [7])
def test_catalog_permutation_preserves_selected_probability_and_gradients(version):
    model, permuted = network(version), network(version)
    observations, catalogs, contexts = inputs(version, "full")
    selected = [5, 2, 6]
    order = [list(reversed(range(len(actions)))) for actions in catalogs]
    shuffled = [[actions[index] for index in indices] for actions, indices in zip(catalogs, order)]
    relocated = [indices.index(index) for indices, index in zip(order, selected)]
    encoded, hidden, _ = encode(model, observations, contexts)
    first = model.selected_log_probabilities(observations, catalogs, selected, encoded, hidden,
                                              explorations=[.005, .2, 1.])
    encoded, hidden, _ = encode(permuted, observations, contexts)
    second = permuted.selected_log_probabilities(observations, shuffled, relocated, encoded, hidden,
                                                  explorations=[.005, .2, 1.])
    torch.testing.assert_close(first["log_probability"], second["log_probability"], atol=5e-7, rtol=2e-6)
    first["log_probability"].sum().backward()
    second["log_probability"].sum().backward()
    for (name, parameter), (_, other) in zip(model.named_parameters(), permuted.named_parameters()):
        assert (parameter.grad is None) == (other.grad is None), name
        if parameter.grad is not None:
            torch.testing.assert_close(parameter.grad, other.grad, atol=2e-6, rtol=5e-5, msg=name)


@pytest.mark.parametrize("version", [7])
def test_utility_preserves_decoder_model_state_and_all_rng_streams(version):
    model = network(version)
    from minimetro_agent.features.prepared import freeze
    visible, actions = freeze(scene()), freeze(catalog())
    direct, after = NeuralPolicy(model, seed=13, exploration=.005), NeuralPolicy(model, seed=13, exploration=.005)
    direct.available_candidates = after.available_candidates = lambda observation: actions
    if version == 5:
        direct.context = history(scene(0), actions[11])
        after.context = deepcopy(direct.context)
    rng, weights = torch.get_rng_state().clone(), deepcopy(model.state_dict())
    first = direct.act(visible)
    encoded = model.encode_batch([visible], contexts=[after.context])
    hidden = model.memory(encoded[2], after.hidden)
    model.selected_log_probabilities([visible], [actions], [3], encoded, hidden, explorations=[.005])
    second = after.act(visible)
    assert first.plan == second.plan and first.diagnostics == second.diagnostics
    assert first.training["log_probability"] == second.training["log_probability"]
    assert direct.rng.bit_generator.state == after.rng.bit_generator.state
    assert torch.equal(direct.hidden, after.hidden) and torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(value, weights[name]) for name, value in model.state_dict().items())


@pytest.mark.parametrize("version,distribution", [(4, "joint"), (5, "joint"), (6, "hierarchical")])
def test_unsupported_actor_families_fail_before_any_encoding(version, distribution):
    with pytest.raises(ValueError, match="unsupported architecture"):
        ModelConfig(width=8, graph_layers=0, architecture_version=version,
                    actor_distribution=distribution, shaping_coefficient=0.)



@pytest.mark.parametrize("selected,epsilon", [([100], [0.]), ([-1], [0.]), ([True], [0.]),
                                             ([0], [-.1]), ([0], [1.1]), ([0], [math.nan]),
                                             ([0], []), ([], [0.])])
def test_malformed_indices_and_exploration_are_rejected(selected, epsilon):
    model = network(7)
    visible = scene()
    encoded, hidden, _ = encode(model, [visible], [[0.] * 32])
    with pytest.raises(ValueError):
        model.selected_log_probabilities([visible], [catalog()], selected, encoded, hidden,
                                         explorations=epsilon)


@pytest.mark.parametrize("target_kl", [0.2, 1e-6])
def test_complete_selected_group_update_preserves_adam_rng_and_early_stop(target_kl):
    from dataclasses import replace

    from minimetro_agent.learning.config import TrainConfig
    from minimetro_agent.learning.ppo import fit_batch

    full = network(7)
    full.lazy_inference = False
    # Select wait while the full support still evaluates route parameters.
    with torch.no_grad():
        full.family_head.weight.zero_()
        full.family_head.bias.fill_(-2)
        full.family_head.bias[FAMILIES.index("wait")] = 2
    full_optimizer = torch.optim.AdamW(full.parameters(), lr=1e-3, weight_decay=.01)
    # Existing momentum is essential: an absent gradient and a zero gradient
    # produce different Adam updates even when the policy derivative is zero.
    for parameter in full.parameters():
        parameter.grad = torch.randn_like(parameter) * .01
    full_optimizer.step()
    full_optimizer.zero_grad(set_to_none=True)
    full.parameter_version += 1
    policy = NeuralPolicy(full, seed=83)
    policy.available_candidates = lambda _: catalog()
    trace = []
    for index, reward in enumerate((1., 0., 3., 2.)):
        before, after = scene(60 * index), scene(60 * (index + 1))
        policy.hold_until = -1
        decision = policy.act(before, deterministic=True)
        assert family(decision.training["catalog"][decision.training["action_index"]]) == "wait"
        if target_kl < .01:
            decision.training["log_probability"] += .1  # controlled pre-update KL stop
        trace.append({"observation": before, "next_observation": after,
                      "decision": decision, "reward": reward, "executed_ticks": 60})
        policy.observe_transition(before, decision, after, [{"accepted": True}], 60)
    partial = network(7)
    partial.load_state_dict(deepcopy(full.state_dict()))
    partial_optimizer = torch.optim.AdamW(partial.parameters(), lr=1e-3, weight_decay=.01)
    partial_optimizer.load_state_dict(deepcopy(full_optimizer.state_dict()))
    config = TrainConfig(ppo_epochs=3, sequence_length=2, minibatch_size=4,
                         entropy_coefficient=0, target_kl=target_kl,
                         selected_group_likelihood=False)
    rng = torch.get_rng_state().clone()
    expected = fit_batch(full, full_optimizer, [trace], [{"terminal": True}], config)
    rng_after = torch.get_rng_state().clone()
    torch.set_rng_state(rng)
    actual = fit_batch(partial, partial_optimizer, [trace], [{"terminal": True}],
                       replace(config, selected_group_likelihood=True))
    assert expected["optimizer_steps"] == actual["optimizer_steps"] == (0 if target_kl < .01 else 3)
    assert expected["kl_early_stop"] == actual["kl_early_stop"] == (target_kl < .01)
    assert expected["epochs_completed"] == actual["epochs_completed"]
    assert torch.equal(torch.get_rng_state(), rng_after)
    torch.testing.assert_close(partial.state_dict(), full.state_dict(), atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(partial_optimizer.state_dict(), full_optimizer.state_dict(),
                               atol=2e-8, rtol=2e-5)
