from copy import deepcopy

import pytest
import torch
from minimetro_agent.features.plan_features import plan_features, reference_plan_features
from minimetro_agent.features.plans import plan_catalog

GLOBAL = {("global", 0): 0}  # Linear policies need no graph node indices.


def network():
    stations = [
        (1, 0, 0, "Circle", ["Square", "Circle", "Star", "Triangle"]),
        (2, 4, 4, "Square", ["Circle"]),
        (3, 0, 4, "Triangle", ["Square"]),
        (4, 4, 0, "Circle", ["Triangle"]),
        (5, 8, 0, "Star", ["Circle"]),
    ]
    return {
        "stations": [
            {"id": n, "x": x, "y": y, "shape": shape, "queue": queue}
            for n, x, y, shape, queue in stations
        ],
        "lines": [
            {"index": 0, "stops": [1, 2, 3, 4]},
            {"index": 1, "stops": [1, 5, 2]},
            {"index": 2, "stops": [3, 5]},
        ],
        "trains": [{"id": 101, "line": 0}, {"id": 102, "line": 1}],
        "stock": {"tunnels": 1, "carriages": 2, "locomotives": 2, "interchanges": 1},
    }


def plan(*actions, **cost):
    return {"type": "plan", "actions": list(actions), "family": "replace", "public_cost": cost}


def route(line, stops, closed=False):
    return {"type": "set_line", "line": line, "stops": stops, "closed": closed}


@pytest.mark.parametrize("prepare", [plan_features, reference_plan_features])
def test_route_context_uses_final_network_for_routes_fleet_and_interchanges(prepare):
    observation = network()
    proposals = [
        plan({"type": "wait"}),
        plan({"type": "choose_upgrade", "index": 1}),
        plan(route(0, [2, 3, 4, 1])),
        plan(route(0, [2, 3, 4, 1], True), estimated_additional_tunnels=4),
        plan({"type": "recall_train", "line": 0}),
        plan({"type": "move_train", "train": 101, "line": 1}),
        plan({"type": "move_carriage", "train": 101, "target": 102}),
        plan({"type": "install_interchange", "station": 1}),
        plan(route(0, [1, 2]), route(1, [2, 1]), {"type": "deploy_train", "line": 0}),
        plan(route(0, [1, 2]), route(0, []), estimated_tunnels=4, tunnel_budget=0),
    ]
    original = deepcopy((observation, proposals))
    baseline = prepare(observation, proposals, GLOBAL)
    actual = prepare(observation, proposals, GLOBAL, route_context=True)
    context = actual.pop("route_context")
    assert context.dtype == torch.float32
    assert context.tolist() == [
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 6, 3, 0],
        [1, 6, 3, 3],
        [1, 6, 3, 0],
        [1, 8, 4, 0],
        [1, 8, 4, 0],
        [1, 8, 4, 0],
        [0, 2, 2, 0],
        [0, 0, 0, 0],
    ]
    assert baseline.keys() == actual.keys()
    for key in baseline:
        assert torch.equal(baseline[key], actual[key])
    assert (observation, proposals) == original
    assert prepare(observation, [], GLOBAL, route_context=True)["route_context"].shape == (0, 4)


@pytest.mark.parametrize("prepare", [plan_features, reference_plan_features])
def test_offscreen_stops_preserve_gaps_and_supply_neither_queues_nor_destinations(prepare):
    observation = network()
    proposal = plan(route(0, [1, 99, 2, 3, 4]), estimated_additional_tunnels=1, tunnel_budget=2)
    assert prepare(observation, [proposal], GLOBAL, route_context=True)[
        "route_context"
    ].tolist() == [[0, 6, 3, 0]]
    hidden = observation["stations"].pop(1)
    observation["private_stations"] = [hidden]
    assert prepare(observation, [proposal], GLOBAL, route_context=True)[
        "route_context"
    ].tolist() == [[0, 3, 2, 0]]


def test_public_catalog_route_context_matches_reference_for_all_candidates():
    observation = network()
    proposals = plan_catalog(observation, seed=11, limit=192)
    native = plan_features(observation, proposals, GLOBAL, route_context=True)
    reference = reference_plan_features(observation, proposals, GLOBAL, route_context=True)
    torch.testing.assert_close(native["route_context"], reference["route_context"], rtol=0, atol=0)
