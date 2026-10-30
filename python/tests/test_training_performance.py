"""Numerical and lifecycle contracts for the optimized execution paths."""
from copy import deepcopy

import pytest
import torch

from minimetro_agent.actions import action_aggregates, action_context, action_features, preview
from minimetro_agent.contracts import Decision
from minimetro_agent.episodes import play_batch, play_episode
from minimetro_agent.model import ModelConfig, NeuralPolicy, build_model
from minimetro_agent.ppo import current_prefix_memories
from minimetro_agent.transport_model import grouped_log_softmax


def network():
    torch.set_num_threads(1)
    torch.manual_seed(71)
    return build_model(ModelConfig(width=16, graph_layers=2, architecture_version=4)).eval()


def visible(tick=0):
    return {"tick": tick, "elapsed_seconds": tick / 60, "score": 0,
            "stations": [{"id": 1, "x": 0, "y": 0, "shape": "Circle", "queue": []},
                         {"id": 2, "x": 100, "y": 0, "shape": "Square", "queue": ["Circle"]},
                         {"id": 3, "x": 100, "y": 100, "shape": "Triangle", "queue": []}],
            "lines": [{"index": 0, "stops": [1, 2], "closed": False}], "trains": [],
            "stock": {"locomotives": 2, "unlocked_lines": 2, "interchanges": 1}}


def test_plan_row_gathers_preserve_joint_scores_memory_and_parameter_gradients(monkeypatch):
    optimized = network()
    reference = deepcopy(optimized)
    observations = [visible(), visible(60)]
    observations[1]["trains"] = [{"id": 9, "line": 0, "carriages": 1,
                                   "x": 50, "y": 0, "passengers": []}]
    actions = [optimized.candidates(observation) for observation in observations]
    hidden = torch.randn(2, optimized.config.width)
    initial_rng = torch.get_rng_state().clone()
    actual = optimized.forward_batch(observations, actions, hidden)
    original_select = torch.Tensor.index_select
    # The previous row gather used advanced indexing. Repeated node/route
    # indices exercise accumulation into the same graph-node gradients.
    with monkeypatch.context() as context:
        context.setattr(torch.Tensor, "index_select",
                        lambda value, dimension, indices: value[indices] if dimension == 0
                        else original_select(value, dimension, indices))
        expected = reference.forward_batch(observations, actions, hidden)
        (sum(row.square().mean() for row in expected[0])
         + expected[1].square().sum() + expected[2].square().mean()).backward()
    (sum(row.square().mean() for row in actual[0])
     + actual[1].square().sum() + actual[2].square().mean()).backward()
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
    for (name, parameter), (_, previous) in zip(optimized.named_parameters(), reference.named_parameters()):
        assert (parameter.grad is None) == (previous.grad is None), name
        if parameter.grad is not None:
            torch.testing.assert_close(parameter.grad, previous.grad, rtol=3e-4, atol=2e-5, msg=name)
    assert torch.equal(initial_rng, torch.get_rng_state())


@pytest.mark.parametrize("segments", [0, 4, 400])
def test_shared_route_projection_preserves_values_and_node_parameter_gradients(segments):
    optimized = network()
    reference = deepcopy(optimized)
    nodes = torch.randn(31, optimized.config.width, requires_grad=True)
    previous_nodes = nodes.detach().clone().requires_grad_()
    starts = torch.randint(0, len(nodes), (segments,))
    ends = torch.randint(0, len(nodes), (segments,))
    positions = torch.randn(segments, 2)
    actual = optimized._route_embeddings(nodes, starts, ends, positions)
    expected = reference.route_segments(torch.cat((previous_nodes[starts], previous_nodes[ends], positions), 1))
    weights = torch.randn_like(actual) / max(1, segments)
    (actual * weights).sum().backward()
    (expected * weights).sum().backward()
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(nodes.grad, previous_nodes.grad, rtol=3e-4, atol=2e-5)
    for parameter, previous in zip(optimized.route_segments.parameters(), reference.route_segments.parameters()):
        torch.testing.assert_close(parameter.grad, previous.grad, rtol=3e-4, atol=2e-5)


def test_grouped_log_softmax_matches_independent_distributions_and_gradients():
    groups = torch.tensor([2, 0, 2, 1, 0, 2])
    values = torch.tensor([1000., -1000., 999., 0., -1001., 1000.], requires_grad=True)
    reference = values.detach().clone().requires_grad_()
    expected = torch.empty_like(reference)
    for index in range(3):
        mask = groups == index
        expected[mask] = reference[mask].log_softmax(0)
    actual = grouped_log_softmax(values, groups, 3)
    torch.testing.assert_close(actual, expected)
    weights = torch.arange(1., 7.)
    (actual * weights).sum().backward()
    (expected * weights).sum().backward()
    torch.testing.assert_close(values.grad, reference.grad)


def test_shared_preview_matches_isolated_edits_without_mutating_inputs():
    observation = visible()
    original = deepcopy(observation)
    shared = isolated = observation
    actions = [{"type": "set_line", "line": 0, "stops": [3, 2, 1], "closed": True},
               {"type": "set_line", "line": 1, "stops": [2, 3]},
               {"type": "deploy_train", "line": 1}, {"type": "attach_carriage", "line": 1},
               {"type": "install_interchange", "station": 3}]
    for action in actions:
        before = deepcopy(shared)
        shared, isolated = preview(shared, action, isolate=False), preview(isolated, action)
        assert shared == isolated
        assert observation == original
        assert before != shared


def test_aggregated_action_features_preserve_shared_station_coverage():
    observation = visible()
    observation["lines"].append({"index": 1, "stops": [2, 3], "closed": False})
    stations = {row["id"]: row for row in observation["stations"]}
    context = action_context(observation)
    aggregates = action_aggregates(stations, context)
    for line in (0, 1, 2, None):
        action = {"type": "set_line", "line": line, "stops": [1, 3]}
        if line is None:
            action = {"type": "wait"}
        assert action_features(observation, action, architecture_version=3, context=context) == action_features(
            observation, action, architecture_version=3, context=context, aggregates=aggregates)


def test_shared_scenario_pool_keeps_teachers_independent_and_preserves_ownership():
    from minimetro_agent.counterfactual import CounterfactualTeacher, PredictionCalibration, TeacherBudget
    from minimetro_agent.native import NativeBatch, ScenarioPool
    model = network()
    with NativeBatch([42]) as engine:
        observation = engine.observe()[0]
        decision = NeuralPolicy(model, seed=12).act(observation)
    pool = ScenarioPool(workers=2)
    results = []
    try:
        for _ in range(2):
            teacher = CounterfactualTeacher(model, calibration=PredictionCalibration(), budget=TeacherBudget(4000),
                                            seed=7, candidates=4, particles=2, horizons=(60,), pool=pool)
            results.append(teacher.compare(observation, deepcopy(decision)))
            teacher.close()
            assert pool.batch is not None
        assert results[0] == results[1]
    finally:
        pool.close()
    assert pool.batch is None


def test_feature_cache_preserves_outputs_gradients_and_refreshes_after_weight_updates():
    cached = network()
    uncached = deepcopy(cached)
    observations = [visible(), visible(60)]
    # Heterogeneous catalogs include multi-command plans and a segment-free row.
    actions = [cached.candidates(observations[0]), [{"type": "wait"}]]
    contexts = [[0.] * 32, [.1] * 32]
    with cached.cached_features():
        for _ in range(2):
            actual = cached.forward_batch(observations, actions, contexts=contexts)
            expected = uncached.forward_batch(observations, actions, contexts=contexts)
            for a, b in zip([*actual[0], *actual[1:]], [*expected[0], *expected[1:]]):
                torch.testing.assert_close(a, b)
            for model, output in ((cached, actual), (uncached, expected)):
                model.zero_grad(set_to_none=True)
                loss = sum(row[0] for row in output[0]) + output[1].square().mean()
                loss.backward()
            for a, b in zip(cached.parameters(), uncached.parameters()):
                if a.grad is not None:
                    torch.testing.assert_close(a.grad, b.grad)
                    with torch.no_grad():
                        a.add_(a.grad, alpha=-.001)
                        b.add_(b.grad, alpha=-.001)
        # Reordering cached observations must also relocate their node indices.
        actual = cached.forward_batch(observations[::-1], actions[::-1], contexts=contexts[::-1])
        expected = uncached.forward_batch(observations[::-1], actions[::-1], contexts=contexts[::-1])
        for a, b in zip(actual[0], expected[0]):
            torch.testing.assert_close(a, b)
    assert cached._feature_caches is None
    with pytest.raises(RuntimeError, match="test"):
        with cached.cached_features():
            raise RuntimeError("test")
    assert cached._feature_caches is None


def test_prefix_rebuild_shares_work_only_within_current_weight_version(monkeypatch):
    model = network()
    trace = [{"observation": visible(index * 60), "decision": Decision({}, training={"context": [.01 * index] * 32})}
             for index in range(12)]
    requests = [(trace, 8), (trace, 4), (trace, 0), (trace, 10), (trace, 8)]
    original = model.encode_batch
    encoded_rows = []
    def counted(observations, **kwargs):
        encoded_rows.extend(observations)
        return original(observations, **kwargs)
    monkeypatch.setattr(model, "encode_batch", counted)
    actual = current_prefix_memories(model, requests)
    assert len(encoded_rows) == 10  # 8 + 4 + 10 + 8 would repeat the same prefix.
    hidden, expected = model.initial_state(), [model.initial_state()]
    with torch.no_grad():
        for row in trace:
            encoded = original([row["observation"]], contexts=[row["decision"].training["context"]])
            hidden = model.memory(encoded[2], hidden)
            expected.append(hidden)
    for state, (_, end) in zip(actual, requests):
        torch.testing.assert_close(state, expected[end], atol=1e-6, rtol=1e-5)
        assert not state.requires_grad
    with torch.no_grad():
        model.memory.bias_ih.add_(.3)
    assert not torch.allclose(current_prefix_memories(model, requests)[0], actual[0])


def test_sequence_gru_preserves_parameters_rng_outputs_and_gradients():
    from minimetro_agent.ppo import recurrent_sequences
    torch.manual_seed(19)
    cell = torch.nn.GRUCell(7, 7)
    reference = deepcopy(cell)
    sequences = [torch.randn(length, 7, requires_grad=True) for length in (5, 2, 1)]
    originals = [value.detach().clone().requires_grad_() for value in sequences]
    initial = torch.randn(3, 7, requires_grad=True)
    initial_reference = initial.detach().clone().requires_grad_()
    rng = torch.get_rng_state().clone()
    actual = recurrent_sequences(cell, sequences, initial)
    assert torch.equal(torch.get_rng_state(), rng)
    expected = []
    for index, sequence in enumerate(originals):
        hidden, states = initial_reference[index:index + 1], []
        for row in sequence:
            hidden = reference(row.unsqueeze(0), hidden)
            states.append(hidden)
        expected.append(torch.cat(states))
    for left, right in zip(actual, expected):
        torch.testing.assert_close(left, right)
    sum(value.square().sum() for value in actual).backward()
    sum(value.square().sum() for value in expected).backward()
    for left, right in zip([*cell.parameters(), *sequences, initial],
                           [*reference.parameters(), *originals, initial_reference]):
        torch.testing.assert_close(left.grad, right.grad)
    assert set(cell.state_dict()) == set(reference.state_dict())


def test_prefix_workspace_reuses_intermediate_states_and_invalidates_weights(monkeypatch):
    from minimetro_agent.ppo import recurrent_workspace
    model = network()
    trace = [{"observation": visible(index * 60), "context": [0.] * 32} for index in range(12)]
    calls = []
    encode = model.encode_batch
    def counted(observations, **kwargs):
        calls.append(len(observations))
        return encode(observations, **kwargs)
    monkeypatch.setattr(model, "encode_batch", counted)
    with recurrent_workspace(model):
        first = current_prefix_memories(model, [(trace, 10)])[0]
        current_prefix_memories(model, [(trace, 4), (trace, 8)])
        assert calls == [10]
        with torch.no_grad():
            model.memory.bias_ih.add_(.3)
        changed = current_prefix_memories(model, [(trace, 10)])[0]
        assert calls == [10, 10]
        assert not torch.allclose(first, changed)
    assert model._prefix_workspace is None


@pytest.mark.parametrize("lazy_inference", [False, True])
def test_collected_features_are_reused_without_retaining_weight_dependent_tensors(monkeypatch, lazy_inference):
    model = network()
    model.lazy_inference = lazy_inference
    observation = visible()
    decision = NeuralPolicy(model, retain_inputs=True).act(observation)
    prepare = model._plan_features
    prepare_graph = model._graph_tensors
    calls = []
    graph_calls = []
    def counted(*args):
        calls.append(1)
        return prepare(*args)
    def counted_graph(*args):
        graph_calls.append(1)
        return prepare_graph(*args)
    monkeypatch.setattr(model, "_plan_features", counted)
    monkeypatch.setattr(model, "_graph_tensors", counted_graph)
    with model.cached_features():
        model.reuse_collected_inputs()
        model(observation, decision.training["catalog"])
        # Lazy collection retains graph inputs; the complete PPO catalog is
        # first prepared here and then remains reusable across weight updates.
        expected = [1] if lazy_inference else []
        assert calls == expected and graph_calls == []
        with torch.no_grad():
            model.command_project[0].weight.add_(.01)
        model(observation, decision.training["catalog"])
        assert calls == expected and graph_calls == []
    assert not model._collected_features


def test_plan_keys_preserve_historical_json_and_catalog_sampling():
    import json
    from minimetro_agent import plans
    observation = visible(120)
    observation["stations"] += [{"id": value, "shape": "Circle", "x": value, "y": 0, "queue": []}
                                for value in (9, 10, 11, 100)]
    actual = plans.plan_catalog(observation, seed=81)
    def original(candidate):
        return json.dumps({"actions": plans.commands(candidate), "duration": candidate.get("duration", 1)},
                          sort_keys=True, separators=(",", ":"))
    assert [plans.key(candidate) for candidate in actual] == [original(candidate) for candidate in actual]
    from unittest.mock import patch
    with patch.object(plans, "key", original):
        assert plans.plan_catalog(observation, seed=81) == actual


@pytest.mark.parametrize("deterministic", [False, True])
def test_parallel_v4_collection_preserves_independent_games(deterministic):
    model = network()
    seeds = [71, 82, 93]
    sequential = [play_episode(NeuralPolicy(model, seed=seed), seed=seed, max_ticks=900,
                               deterministic=deterministic) for seed in seeds]
    metrics, traces, engine = play_batch([NeuralPolicy(model, seed=seed) for seed in seeds], seeds=seeds,
                                        max_ticks=900, simulation_workers=2, deterministic=deterministic)
    engine.close()
    for (expected, trace), actual, batched in zip(sequential, metrics, traces):
        assert [row["decision"].plan for row in trace] == [row["decision"].plan for row in batched]
        assert expected["score"] == actual["score"]
        assert trace[-1]["next_observation"] == batched[-1]["next_observation"]
        assert actual["collection_timing"]["simulation_seconds"] > 0
