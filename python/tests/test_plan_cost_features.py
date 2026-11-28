"""Public geometry costs must use the same units as the visible free stock."""
import json
from types import SimpleNamespace

from minimetro_agent.contracts import RULES_VERSION
from minimetro_agent.features.plans import plan_catalog
from reference_catalog import reference_plan_catalog


def test_plan_cost_reports_additional_demand_without_masking_uncertain_geometry(monkeypatch):
    observation = {
        "schema_version": 2, "rules_version": RULES_VERSION, "map": "London", "tick": 0,
        "stations": [{"id": i} for i in (1, 2, 3)],
        "lines": [{"index": 0, "stops": [1, 2], "closed": False}],
        "stock": {"unlocked_lines": 1, "locomotives": 0, "tunnels": 0},
        "trains": [],
    }

    def public_plan_costs(_observation, plans):
        return json.dumps([
            {"structural_valid": True,
             "estimated_tunnels": 3 + int(any(action.get("stops") == [1, 2, 3]
                                                for action in plan["actions"])),
             "tunnel_budget": 0, "complete_geometry": True, "exact": False}
            for plan in json.loads(plans)
        ])

    monkeypatch.setattr("minimetro_agent.engine.native.native_module", lambda: SimpleNamespace(
        public_plan_costs=public_plan_costs))
    candidates = reference_plan_catalog(observation)
    waits = [item for item in candidates if item["family"] == "wait"]
    assert len(waits) == 3
    assert all(item["public_cost"]["estimated_additional_tunnels"] == 0 for item in waits)
    extending = next(item for item in candidates
                     if item["actions"][0].get("stops") == [1, 2, 3])
    assert extending["public_cost"]["estimated_additional_tunnels"] == 1
    assert extending["public_cost"]["estimated_tunnels"] == 4
    assert extending["public_cost"]["tunnel_budget"] == 0
    # An uncertain estimate must not erase an action that could be legal.
    assert extending["public_cost"]["exact"] is False


def test_tiny_native_catalog_preserves_a_playable_wait_with_its_baseline_cost():
    from minimetro_agent.engine.native import NativeBatch
    with NativeBatch([42]) as engine:
        visible = engine.observe()[0]
        visible["lines"][0]["stops"] = [station["id"] for station in visible["stations"]]
        candidates = plan_catalog(visible, limit=3)
    assert candidates
    assert len(candidates) <= 3
    wait = next(item for item in candidates if item["family"] == "wait")
    assert wait["duration"] == 1 and wait["public_cost"]["estimated_additional_tunnels"] == 0
    assert all('estimated_additional_tunnels' in item['public_cost'] for item in candidates)
