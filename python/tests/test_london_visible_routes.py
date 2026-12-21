import numpy as np
import pytest
import torch
from minimetro_agent.engine.native import native_module
from minimetro_agent.policy.london_attention import (
    EXTEND,
    PIVOT,
    STOCK,
    History,
    LondonAttention,
    frame,
    legal_destinations,
    potential,
    to_plan,
)


def viewport(stops):
    env = native_module().SimBatch([840001], 1, "London")
    try:
        obs = env.observe_objects()[0]
    finally:
        env.close()
    ids = [s["id"] for s in obs["stations"]]
    obs["lines"][0]["stops"] = [ids[k] if k is not None else 987654321 for k in stops]
    return obs


def test_hidden_stop_keeps_route_length_endpoints_and_visible_features():
    obs = viewport([None, 1, 0])
    f = frame(obs, History())
    route = f.routes[0]
    assert route.positions == [None, 1, 0] and route.visible == [1, 0]
    assert route.ends == [0] and list(route.segments(False)) == [(1, 1, 0)]
    assert not route.complete
    assert f.x[1 + f.ns, 26] == 3 / 12
    assert f.x[1 + f.ns, 30] == 0
    assert f.x[1 + f.ns, 24:26].tolist() == f.x[[1, 2], 24:26].mean(0).tolist()
    assert f.x[1 : 1 + f.ns, 42].tolist() == [1, 0, 0]
    assert f.x[1 : 1 + f.ns, 34].tolist() == [1, 1, 0]
    assert np.isfinite(potential(f))


def test_extension_preserves_offscreen_station_and_original_order():
    obs = viewport([0, None, 1])
    f = frame(obs, History())
    a = [EXTEND, 0, 1, 2, 0, 0]
    assert f.routes[0].ends == [0, 1] and not list(f.routes[0].segments(False))
    assert legal_destinations(f, *a[:3])[0].tolist() == [False, False, True]
    m = LondonAttention(16, 2, 1, True)
    chosen = m.decide([f], [a])[0][0]
    assert to_plan(obs, chosen)["actions"][0]["stops"] == [
        *obs["lines"][0]["stops"],
        obs["stations"][2]["id"],
    ]
    for kind in (STOCK, PIVOT):
        with pytest.raises(ValueError, match="unsupported stored choice"):
            m.decide([f], [[kind, 0, 1, 2, 0, 0]])


def test_no_visible_station_still_allows_a_weekly_choice():
    obs = viewport([0, 1])
    obs["stations"] = []
    f = frame(obs, History())
    assert not f.routes[0].visible and not f.routes[0].ends
    assert f.x[1, 26] == pytest.approx(2 / 12) and f.x[1, 30] == 0
    obs["upgrade_offers"] = ["Tunnels", "Carriage"]
    f = frame(obs, History())
    chosen, _, value, _ = LondonAttention(16, 2, 1).decide([f], greedy=True)
    assert torch.isfinite(value).all()
    assert to_plan(obs, chosen[0])["actions"][0]["type"] == "choose_upgrade"
