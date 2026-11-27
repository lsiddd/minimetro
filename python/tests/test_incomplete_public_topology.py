import json
from copy import deepcopy

import pytest
from minimetro_agent.contracts import plan
from minimetro_agent.engine.native import native_module
from minimetro_agent.features.plans import plan_catalog
from reference_catalog import _attach_public_costs, reference_plan_catalog


def public_observation(routes):
    return {"schema_version": 2, "rules_version": 2, "tick": 0, "elapsed_seconds": 0., "score": 0,
            "terminal": False, "upgrade_offers": [], "map": "Procedural", "mode": "Normal", "revision": 0,
            "stations": [{"id": 1, "x": -200., "y": -300., "shape": "Circle",
                          "queue": [], "pressure": 0., "interchange": False},
                         {"id": 2, "x": -200., "y": 300., "shape": "Triangle",
                          "queue": [], "pressure": 0., "interchange": False}],
            "lines": [{"index": index, "stops": stops, "closed": False}
                      for index, stops in enumerate(routes)], "trains": [],
            "stock": {"locomotives": 0, "carriages": 0, "tunnels": 0,
                      "interchanges": 0, "unlocked_lines": len(routes)}}


def set_line(index, stops):
    return {"type": "set_line", "line": index, "stops": stops, "closed": False}


@pytest.mark.parametrize("generate", [plan_catalog, reference_plan_catalog])
def test_offscreen_intermediate_ids_do_not_hide_the_structurally_valid_fifth_connection(generate):
    observation = public_observation([[1, 99, 2]] * 4 + [[]])
    before = deepcopy(observation)
    candidates = generate(observation, seed=71)
    direct = [row for row in candidates if row["actions"] == [set_line(4, [1, 2])]]
    assert direct
    for row in direct:
        cost = row["public_cost"]
        assert cost["structural_valid"] and not cost["complete_geometry"] and not cost["exact"]
        assert cost["estimated_tunnels"] == cost["estimated_additional_tunnels"] == 1
        assert cost["tunnel_budget"] == 0  # This estimate still must not become a resource mask.
    assert observation == before


@pytest.mark.parametrize("generate", [plan_catalog, reference_plan_catalog])
def test_true_four_shared_connections_remain_rejected_with_an_unrelated_offscreen_stop(generate):
    observation = public_observation([[1, 2]] * 4 + [[1, 99, 2]])
    candidates = generate(observation, seed=71)
    assert all(row["actions"] != [set_line(4, [1, 2])] for row in candidates)


def test_binding_preserves_partial_known_edges_without_inventing_a_hidden_bridge():
    observation = public_observation([[1, 99, 2]])
    costs = json.loads(native_module().public_plan_costs(
        json.dumps(observation), json.dumps([plan(), plan([set_line(0, [1, 2])])])))
    assert [row["estimated_tunnels"] for row in costs] == [0, 1]
    assert all(row["structural_valid"] and not row["complete_geometry"] for row in costs)


def test_uncertain_crossing_geometry_is_not_a_new_hard_mask():
    observation = public_observation([[]])
    coordinates = [(-200., -200.), (200., 200.), (-200., 200.), (200., -200.)]
    observation["stations"] = [
        {"id": index + 1, "x": x, "y": y, "shape": "Circle",
         "queue": [], "pressure": 0., "interchange": False}
        for index, (x, y) in enumerate(coordinates)]
    candidate = {"type": "plan", "actions": [set_line(0, [1, 2, 3, 4])],
                 "family": "replace", "duration": 1, "grammar_version": 1}
    result = _attach_public_costs(observation, [candidate])
    assert len(result) == 1
    cost = result[0]["public_cost"]
    assert cost["structural_valid"] and cost["complete_geometry"] and not cost["exact"]
    assert cost["estimated_additional_tunnels"] > cost["tunnel_budget"] == 0


def test_public_features_follow_transfers_at_offscreen_station_ids():
    from minimetro_agent.features.history import reachable_shapes, state_summary

    visible = public_observation([[1, 99], [99, 2, 100]])
    assert reachable_shapes(visible) == {
        1: {"circle", "triangle"},
        2: {"circle", "triangle"},
    }
    # All visible stations are covered, even though the routes list four IDs.
    assert state_summary(visible)[24] == 1.0
