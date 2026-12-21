import copy

import numpy as np
import torch
from minimetro_agent.engine.native import native_module
from minimetro_agent.policy.london_attention import (
    History,
    LondonAttention,
    frame,
    frozen_decisions,
    to_plan,
)
from minimetro_agent.policy.london_fleet_pointer import LondonFleetPointer, fleet_commands
from minimetro_agent.policy.london_route_edits import STOCK_ON_ROUTE


def test_single_fleet_order_preserves_three_natural_stops_and_rescores():
    torch.manual_seed(77271)
    baseline = LondonAttention(16, 4, 1)
    policy = LondonFleetPointer(16, 4, 1)
    policy.transfer_parent(baseline.state_dict())
    env = native_module().SimBatch([6501241], 1, "London")
    try:
        start = env.observe_objects()[0]
        empty = frame(start, History())
        uniforms = np.random.default_rng(1998).random((1, 6))
        a = frozen_decisions(baseline, [empty], uniforms, 0.3, actions_only=True)[0]
        b = frozen_decisions(policy, [empty], uniforms, 0.3, actions_only=True)[0]
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        stops = [s["id"] for s in start["stations"]]
        result = env.step_active(
            [0], [{"actions": [dict(type="set_line", line=0, stops=stops, closed=False)]}], [100]
        )
        assert result["outcomes"][0]["accepted"]
        public = result["observations"][0]
        route = public["lines"][0]
        f = frame(public, History())
        catalog = fleet_commands(f)
        assert len(catalog) == 8  # Two directions per segment, with stock and one train.
        fixed = torch.tensor(catalog)
        _, lp, _, _ = policy.decide([f] * len(fixed), fixed)
        expected = torch.sigmoid(policy.fleet_gate(policy.encode([f])[0][:, 0])).squeeze()
        torch.testing.assert_close(lp.exp().sum(), expected)
        (-lp[0]).backward()
        assert policy.fleet_inputs.weight.grad.norm() > 0
        assert policy.fleet_gate.weight.grad.norm() > 0
        assert policy.blocks[0].attention.in_proj_weight.grad.norm() > 0
        order = [STOCK_ON_ROUTE, 0, 1, 2, 0, 0]
        assert any(np.array_equal(order, r) for r in catalog)
        proposal = to_plan(public, order)
        assert proposal["actions"] == [
            {
                "type": "deploy_train_at",
                "line": 0,
                "from": stops[2],
                "to": stops[1],
                "fraction": 1.0,
            }
        ]
        actual = env.step_active([0], [proposal], [100])
        assert actual["outcomes"][0]["accepted"]
        assert actual["observations"][0]["lines"][0] == route

        partial = copy.deepcopy(f)
        partial.legal.clear()
        partial.public["lines"][0]["stops"] = [stops[0], 1000000, stops[2]]
        assert len(fleet_commands(partial)) == 0
    finally:
        env.close()
