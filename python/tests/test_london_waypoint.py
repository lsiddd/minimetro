import copy

import numpy as np
import pytest
import torch
from minimetro_agent.engine.native import native_module
from minimetro_agent.policy.london_attention import (
    MOVE,
    STOCK,
    WAIT,
    History,
    LondonAttention,
    frame,
    frozen_decisions,
    to_plan,
)
from minimetro_agent.policy.london_session import LondonAttentionConfig


def observation():
    b = native_module().SimBatch([6501241], 1, "London")
    try:
        return b.observe_objects()[0]
    finally:
        b.close()


def test_waypoint_places_a_train_on_one_continuous_three_stop_line():
    b = native_module().SimBatch([6501241], 1, "London")
    try:
        o = b.observe_objects()[0]
        ids = [s["id"] for s in o["stations"]]
        order = [STOCK, 0, 0, 1, 0, 0]
        two = to_plan(o, order)
        assert two == to_plan(o, order + [0])
        three = to_plan(o, order + [3])
        assert [c["type"] for c in three["actions"]] == ["set_line", "deploy_train_at"]
        assert three["actions"][0]["stops"] == ids and two["actions"][-1] == three["actions"][-1]
        r = b.step_active([0], [three], [100])
        n = r["observations"][0]
        assert r["outcomes"][0]["accepted"] and n["lines"][0]["stops"] == ids and n["trains"]
        move = to_plan(n, [MOVE, 0, 0, 1, 0, 0, 3])
        assert [c["type"] for c in move["actions"]] == ["move_train_to"]
        assert move["actions"][0]["train"] == n["trains"][0]["id"]
        rev = copy.deepcopy(n)
        rev["lines"][0]["stops"].reverse()
        assert to_plan(rev, [MOVE, 0, 0, 1, 0, 0, 3]) == move
        for invalid in [order + [1], order + [4], [WAIT, 0, 0, 1, 0, 0, 3]]:
            with pytest.raises(ValueError):
                to_plan(n, invalid)
    finally:
        b.close()


def test_pointer_can_select_each_station_or_stop_and_receives_policy_gradients():
    o = observation()
    for i in range(2):
        o["stations"].append(dict(o["stations"][i], id=80 + i, x=350 + i * 64, y=-238))
    f = frame(o, History())
    torch.manual_seed(105)
    base = LondonAttention(32, 4, 1).eval()
    net = LondonAttentionConfig(width=32, heads=4, depth=1, waypoint=True).model().eval()
    net.transfer_spatial_weights(base.state_dict())
    assert torch.equal(net.encode([f])[0], base.encode([f])[0])
    cmd = [STOCK, 0, 0, 1, 0, 0]
    _, base_lp, value, _ = base.decide([f], [cmd])
    rows = [cmd + [i] for i in (0, 3, 4, 5)]
    _, lp, v, _ = net.decide([f] * 4, rows)
    torch.testing.assert_close(
        (lp - base_lp).exp().sum(), torch.tensor(1.0), atol=1.0e-5, rtol=1.0e-5
    )
    torch.testing.assert_close(v, value.expand_as(v))
    (-lp[2]).backward()
    for par in (
        net.waypoint_continue.weight,
        net.waypoint_query[0].weight,
        net.waypoint_keys.weight,
        net.blocks[0].attention.in_proj_weight,
    ):
        assert par.grad.norm() > 0
    with pytest.raises(ValueError):
        net.decide([f], [cmd + [2]])
    with pytest.raises(ValueError):
        net.decide([f], [[WAIT, 0, 0, 0, 0, 0, 4]])
    with torch.no_grad():
        net.family.bias.fill_(-100)
        net.family.bias[STOCK] = 100
        base.family.bias.copy_(net.family.bias)
    for seed in range(15):
        u = np.random.default_rng(seed).random((1, 6))
        a = frozen_decisions(net, [f], u, 0.8)[0]
        fast = frozen_decisions(net, [f], u, 0.8, actions_only=True)[0]
        assert torch.equal(a, fast) and torch.equal(
            a[:, :6], frozen_decisions(base, [f], u, 0.8, actions_only=True)[0]
        )
    got, lp, _, _ = net.decide([f] * 6, behavior_temperature=0.8)
    replay = net.decide([f] * 6, got, behavior_temperature=0.8)
    torch.testing.assert_close(lp, replay[1])
