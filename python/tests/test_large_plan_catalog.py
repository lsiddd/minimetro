"""Expanded proposal catalogs preserve native sampling and bounded cost queries."""
from copy import deepcopy
import json
import random
from types import SimpleNamespace

import pytest

from minimetro_agent.contracts import plan
from minimetro_agent.engine.native import NativeBatch, native_module
from reference_catalog import reference_plan_catalog
from minimetro_agent.features.plans import as_plan, plan_catalog


@pytest.fixture
def public_city():
    with NativeBatch([42]) as engine:
        observation = engine.observe()[0]
    observation["stations"] = [
        {"id": index + 1, "x": float(index % 4 * 180 - 270),
         "y": float(index // 4 * 240 - 120),
         "shape": ("Circle", "Square", "Triangle")[index % 3],
         "queue": [], "pressure": 0.0, "interchange": False}
        for index in range(12)]
    observation["lines"] = [
        {"index": index, "stops": list(range(1 + index * 3, 7 + index * 3)), "closed": False}
        for index in range(3)]
    observation["trains"] = [
        {"id": 101 + index, "line": index, "x": 0.0, "y": 0.0,
         "angle": 0.0, "carriages": 0, "passengers": [[]]}
        for index in range(3)]
    observation["stock"].update(unlocked_lines=3, locomotives=2, carriages=2, interchanges=2, tunnels=4)
    return observation


def test_expanded_catalog_preserves_reference_order_sampling_and_observation(public_city):
    original = deepcopy(public_city)
    expanded = plan_catalog(public_city, limit=768, seed=71)
    assert len(expanded) == 768 > 256
    assert all("public_cost" in row for row in expanded)
    assert expanded == reference_plan_catalog(public_city, limit=768, seed=71)
    assert public_city == original


def test_default_catalog_still_uses_unchanged_native_path(public_city, monkeypatch):
    native = native_module()
    calls = []

    def generate(observation, limit, state):
        calls.append((observation, limit))
        return native.plan_catalog(observation, limit, state)

    def forbidden(*args):
        raise AssertionError("the default native path must retain its inline cost calculation")

    monkeypatch.setattr("minimetro_agent.engine.native.native_module", lambda: SimpleNamespace(
        plan_catalog=generate, public_plan_costs=forbidden))
    actual = plan_catalog(public_city, seed=71)
    expected = native.plan_catalog(public_city, 192, random.Random(71).getstate()[1])
    assert actual == expected
    assert len(calls) == 1 and calls[0][0] is public_city and calls[0][1] == 192


def test_expanded_cost_chunks_match_individual_public_costs(public_city, monkeypatch):
    native = native_module()
    # Costs are chunked inside Rust; Python receives one typed catalog result.
    def forbidden(*args):
        raise AssertionError("expanded catalog must not dispatch JSON cost requests from Python")

    monkeypatch.setattr("minimetro_agent.engine.native.native_module", lambda: SimpleNamespace(
        plan_catalog=native.plan_catalog, public_plan_costs=forbidden))
    expanded = plan_catalog(public_city, limit=768, seed=71)
    assert len(expanded) == 768
    encoded = json.dumps(public_city, allow_nan=False)
    for candidate in expanded:
        cost, baseline = json.loads(native.public_plan_costs(encoded, json.dumps([as_plan(candidate), plan()])))
        cost["estimated_additional_tunnels"] = max(0, cost["estimated_tunnels"] - baseline["estimated_tunnels"])
        assert candidate["public_cost"] == cost


@pytest.mark.parametrize("limit", [255, 256])
def test_cost_batch_boundary_matches_reference(public_city, limit):
    assert plan_catalog(public_city, limit=limit, seed=13) == reference_plan_catalog(
        public_city, limit=limit, seed=13)


@pytest.mark.parametrize("extra", [{"terminal": True}, {"upgrade_offers": ["Carriage", "Line"]}])
def test_expanded_special_catalogs_keep_native_output_without_costs(public_city, extra):
    public_city.update(extra)
    native = native_module()
    expected = native.plan_catalog(public_city, 768, random.Random(71).getstate()[1])
    actual = plan_catalog(public_city, limit=768, seed=71)
    assert actual == expected and all("public_cost" not in row for row in actual)
