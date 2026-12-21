"""Differential tests against the public Python grammar and feature definitions."""
import random
from copy import deepcopy

import pytest
import torch
from minimetro_agent.contracts import public_observation
from minimetro_agent.engine.native import NativeBatch, native_module
from minimetro_agent.features.actions import catalog
from minimetro_agent.features.plan_features import reference_plan_features
from minimetro_agent.features.plans import plan_catalog
from minimetro_agent.policy.loading import ModelConfig, build_model
from reference_catalog import reference_atomic_catalog, reference_plan_catalog


def observation(count, seed):
    rng = random.Random(seed)
    stations = [{"id": 10 + i * 3, "x": rng.uniform(-800, 800), "y": rng.uniform(-500, 500),
                 "shape": rng.choice(["Circle", "Triangle", "Square"]),
                 "queue": ["Circle"] * rng.randrange(7), "pressure": rng.random(),
                 "interchange": i % 11 == 0} for i in range(count)]
    ids = [row["id"] for row in stations]
    lines = [{"index": i, "stops": rng.sample(ids, min(len(ids), max(2, count // (i + 2)))),
              "closed": count > 5 and i == 0} for i in range(3)]
    return {"tick": seed * 17, "elapsed_seconds": 42.25, "stations": stations, "lines": lines,
            "trains": [{"id": 999 + i, "line": i, "carriages": i} for i in range(3)],
            "stock": {"locomotives": 2, "carriages": 1, "interchanges": 2, "unlocked_lines": 3}}


@pytest.mark.parametrize("count", [0, 2, 5, 18, 67, 350])
@pytest.mark.parametrize("seed", [0, 71, 2**42 + 13])
def test_native_catalog_matches_reference_sampling_and_features(count, seed):
    raw = observation(count, seed)
    original = deepcopy(raw)
    for limit in (3, 17, 192):
        assert catalog(raw, limit=limit, seed=seed) == reference_atomic_catalog(raw, limit=limit, seed=seed)
        actual = plan_catalog(raw, limit=limit, seed=seed)
        assert actual == reference_plan_catalog(raw, limit=limit, seed=seed)
    model = build_model(ModelConfig(width=8, graph_layers=0, architecture_version=7))
    _, identity, _ = model._graph_features(raw)
    actual_features = model._plan_features(raw, actual, identity)
    reference = reference_plan_features(raw, actual, identity)
    assert actual_features.keys() == reference.keys()
    for name in reference:
        torch.testing.assert_close(actual_features[name], reference[name], atol=1e-7, rtol=1e-6)
    assert raw == original


def test_special_catalogs_and_multi_command_previews():
    model = build_model(ModelConfig(width=8, graph_layers=0, architecture_version=7))
    raw = observation(5, 2)
    for extra in ({"terminal": True}, {"upgrade_offers": ["Carriage", "Interchange"]}):
        current = {**raw, **extra}
        assert plan_catalog(current) == reference_plan_catalog(current)
    actions = [{"type": "plan", "family": "route_fleet", "duration": 2, "grammar_version": 1,
                "actions": [{"type": "set_line", "line": 0, "stops": [10, 13, 16], "closed": True},
                            {"type": "deploy_train", "line": 0}, {"type": "attach_carriage", "line": 0}]}]
    _, identities, _ = model._graph_features(raw)
    actual = model._plan_features(raw, actions, identities)
    expected = reference_plan_features(raw, actions, identities)
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name])


def test_typed_object_bridge_keeps_active_slots_and_public_projection():
    native = native_module()
    left = native.SimBatch([71, 72], workers=2)
    with NativeBatch([71, 72]) as right:
        try:
            assert left.observe_objects() == right.observe()
            for ticks in ([0, 60], [120, 300], [600, 500]):
                actions = [{"actions": [{"type": "wait"}]}] * 2
                indices = [index for index, value in enumerate(ticks) if value]
                result = left.step_active(indices, [actions[i] for i in indices], [ticks[i] for i in indices])
                expected = right.step(actions, ticks)
                assert result.pop("indices") == indices
                for name, values in result.items():
                    assert values == [expected[name][i] for i in indices]
            assert left.reset_objects([3, 4]) == right.reset([3, 4])
        finally:
            left.close()
    with NativeBatch([71]) as engine:
        raw = engine.observe()[0]
        assert plan_catalog(raw) == reference_plan_catalog(raw)
        assert "shinkansens" in raw["stock"]
    left = native.SimBatch.scenario_from_objects([raw], [81, 82], workers=2)
    with NativeBatch.scenarios(raw, [81, 82]) as right:
        try:
            assert left.observe_objects() == right.observe()
            left.replace_scenario_objects([raw], [91, 92])
            right.replace_scenarios(raw, [91, 92])
            assert left.observe_objects() == right.observe()
        finally:
            left.close()
    contaminated = {**raw, "private": ["secret"]}
    contaminated["stations"][0]["latent"] = "secret"
    shared = public_observation(contaminated, copy=False)
    isolated = public_observation(contaminated)
    assert shared == isolated
    assert "private" not in shared and "latent" not in shared["stations"][0]
    isolated["stations"][0]["queue"].append("Square")
    assert isolated != shared


@pytest.mark.parametrize("old_rules", [2, 3, 4, 5])
def test_mismatched_rules_are_rejected_without_replacing_the_live_session(old_rules):
    with NativeBatch([42]) as engine:
        original = engine.observe()
        incompatible = deepcopy(original[0])
        incompatible["rules_version"] = old_rules
        with pytest.raises(RuntimeError, match="rules mismatch"):
            engine.replace_scenarios(incompatible, [71])
        assert engine.observe() == original


def test_osaka_rolling_stock_offers_are_identifiable_in_both_encoders():
    from minimetro_agent.features.graph import encode_objects
    from minimetro_agent.features.plan_features import plan_features

    raw = {**observation(4, 71), "map": "Osaka", "mode": "Normal",
           "upgrade_offers": ["Locomotives", "Shinkansen"]}
    nodes, identity, _ = encode_objects(raw)
    global_node = nodes[identity[("global", 0)]]
    other_nodes, _, _ = encode_objects({**raw, "upgrade_offers": ["Shinkansen", "Shinkansen"]})
    assert global_node != other_nodes[identity[("global", 0)]]
    for different in ({"map": "London"}, {"mode": "Extreme"}):
        assert nodes != encode_objects({**raw, **different})[0]
    plans = plan_catalog(raw)
    for prepare in (reference_plan_features, plan_features):
        features = prepare(raw, plans, identity)
        assert features["descriptors"][:, 16:18].tolist() == [[1., 0.], [0., 1.]]
