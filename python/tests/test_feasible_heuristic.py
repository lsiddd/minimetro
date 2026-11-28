"""A public baseline must recover from rejection without claiming hidden legality."""
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
from minimetro_agent.contracts import RULES_VERSION, plan
from minimetro_agent.policy.baselines import FeasibleHeuristicPolicy, HeuristicPolicy, make_policy


@pytest.fixture
def observation():
    return {"schema_version": 2, "rules_version": RULES_VERSION, "tick": 0, "elapsed_seconds": 0., "score": 0,
            "terminal": False, "revision": 0, "upgrade_offers": [], "map": "London", "mode": "Normal",
            "stations": [{"id": index + 1, "x": x, "y": y, "shape": shape,
                          "queue": [], "pressure": 0., "interchange": False}
                         for index, (x, y, shape) in enumerate(
                             [(0., 0., "Circle"), (100., 0., "Square"), (200., 0., "Triangle")])],
            "lines": [{"index": 0, "stops": [], "closed": False}], "trains": [],
            "stock": {"locomotives": 1, "carriages": 0, "tunnels": 0,
                      "interchanges": 0, "unlocked_lines": 1}}


@pytest.fixture
def geometry(monkeypatch):
    calls = []

    def costs(raw_observation, raw_plans):
        visible, proposals = json.loads(raw_observation), json.loads(raw_plans)
        calls.append((visible, proposals))
        return json.dumps([{"structural_valid": True, "estimated_tunnels": 3,
                            "tunnel_budget": visible["stock"]["tunnels"],
                            "complete_geometry": True, "exact": False}
                           for _ in proposals])

    monkeypatch.setattr("minimetro_agent.engine.native.native_module", lambda: SimpleNamespace(public_plan_costs=costs))
    return calls


def test_preserves_the_original_preference_and_input_when_no_risk_is_estimated(observation, geometry):
    before = deepcopy(observation)
    expected = HeuristicPolicy().act(observation).plan
    decision = FeasibleHeuristicPolicy().act(observation)
    assert decision.plan == expected
    assert observation == before
    # Existing total use is three, but no ADDITIONAL tunnels are required.
    assert decision.diagnostics["estimated_additional_tunnels"] == 0
    assert not decision.diagnostics["approximate_geometry_risk"]
    assert not decision.diagnostics["legality_certified"]


def test_feedback_chooses_an_alternative_until_cooldown_or_resource_change(observation, geometry):
    policy = FeasibleHeuristicPolicy(retry_ticks=120)
    first = policy.act(observation)
    following = deepcopy(observation)
    following.update(tick=60, elapsed_seconds=1., score=7)
    following["stations"][0]["queue"] = ["Square"]
    # Camera zoom can shift the reported center of a stationary pixel.
    following["stations"][0]["x"] += 0.125
    policy.observe_transition(observation, first, following, [{"accepted": False}], 60)
    assert policy.act(following).plan != first.plan
    following["tick"] = 120
    assert policy.act(following).plan == first.plan
    policy.observe_transition(following, first, following, {"accepted": False}, 0)
    assert policy.act(following).plan != first.plan
    following["stock"]["tunnels"] += 1
    assert policy.act(following).plan == first.plan


def test_failed_transient_deploy_is_retried_and_history_resets(observation, geometry):
    observation["lines"][0]["stops"] = [1, 2]
    policy = FeasibleHeuristicPolicy(candidate_limit=1, retry_ticks=60)
    first = policy.act(observation)
    assert first.plan == plan([{"type": "deploy_train", "line": 0}])
    policy.observe_transition(observation, first, observation, {"accepted": False}, 0)
    assert policy.act(observation).plan != first.plan
    later = {**observation, "tick": 60}
    assert policy.act(later).plan == first.plan
    policy.reset()
    assert policy.act(observation).plan == first.plan
    policy.observe_transition(observation, first, observation, {"accepted": False}, 0)
    policy.reseed(123)
    assert policy.act(observation).plan == first.plan


def test_approximate_tunnel_shortage_does_not_erase_the_only_proposal(observation, monkeypatch):
    def uncertain_costs(_observation, proposals):
        return json.dumps([{"structural_valid": True, "estimated_tunnels":
                            4 if candidate != plan() else 3,
                            "complete_geometry": False, "exact": False}
                           for candidate in json.loads(proposals)])
    monkeypatch.setattr("minimetro_agent.engine.native.native_module", lambda: SimpleNamespace(
        public_plan_costs=uncertain_costs))
    decision = FeasibleHeuristicPolicy(candidate_limit=1).act(observation)
    assert decision.plan == HeuristicPolicy().act(observation).plan
    assert decision.diagnostics["approximate_geometry_risk"]
    assert not decision.diagnostics["legality_certified"]


def test_public_crossing_risk_prefers_an_alternative_insertion(observation, geometry):
    positions = [(-100., -100.), (100., 100.), (-100., 100.), (100., -100.)]
    observation["stations"].append({**observation["stations"][0], "id": 4})
    for station, (x, y) in zip(observation["stations"], positions):
        station.update(x=x, y=y)
    observation["lines"][0]["stops"] = [1, 2, 3]
    observation["trains"] = [{"id": 10, "line": 0, "carriages": 0}]
    observation["stock"]["locomotives"] = 0
    assert HeuristicPolicy().act(observation).plan["actions"][0]["stops"] == [1, 2, 3, 4]
    decision = FeasibleHeuristicPolicy().act(observation)
    assert 4 in decision.plan["actions"][0]["stops"]
    assert decision.plan["actions"][0]["stops"] != [1, 2, 3, 4]
    assert not decision.diagnostics["approximate_geometry_risk"]


def test_only_structural_invalidity_is_filtered_and_public_projection_is_used(observation, monkeypatch):
    original = HeuristicPolicy().act(observation).plan
    observation["hidden_rng"] = "not a public feature"
    observation["stations"][0]["demand_phase"] = 0.8
    def costs(raw_observation, proposals):
        visible = json.loads(raw_observation)
        assert "hidden_rng" not in visible
        assert "demand_phase" not in visible["stations"][0]
        return json.dumps([{"structural_valid": candidate != original,
                            "estimated_tunnels": 0, "exact": False}
                           for candidate in json.loads(proposals)])
    monkeypatch.setattr("minimetro_agent.engine.native.native_module", lambda: SimpleNamespace(public_plan_costs=costs))
    decision = FeasibleHeuristicPolicy().act(observation)
    assert decision.plan not in (original, plan())


def test_terminal_and_upgrade_do_not_request_geometry(observation, monkeypatch):
    def unavailable():
        raise AssertionError("terminal and modal states need no geometry")
    monkeypatch.setattr("minimetro_agent.engine.native.native_module", unavailable)
    policy = make_policy("feasible_heuristic", seed=42)
    observation["upgrade_offers"] = ["Carriage", "Line"]
    assert policy.act(observation).plan == plan([{"type": "choose_upgrade", "index": 1}])
    observation["terminal"] = True
    assert policy.act(observation).plan == plan()


@pytest.mark.parametrize("policy_type", [HeuristicPolicy, FeasibleHeuristicPolicy])
def test_heuristic_extends_visible_end_without_losing_offscreen_stops(observation, geometry, policy_type):
    observation["lines"][0]["stops"] = [1, 99]
    observation["stock"]["locomotives"] = 0
    policy = policy_type()
    assert policy.act(observation).plan == plan([
        {"type": "set_line", "line": 0, "stops": [2, 1, 99], "closed": False},
    ])
    observation["lines"][0]["stops"] = [98, 99]
    assert policy.act(observation).plan == plan()
