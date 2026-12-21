import copy
from contextlib import closing

import numpy as np
import torch
from minimetro_agent.engine.native import native_module
from minimetro_agent.policy.london_attention import STOCK, History, LondonAttention, frame
from minimetro_agent.policy.london_links import LondonLinkAttention
from minimetro_agent.policy.london_session import LondonAttentionConfig


def test_frozen_zero_gate_skips_only_the_inactive_residual(monkeypatch):
    from minimetro_agent.policy.london_controls import LondonControlAttention

    actor = LondonControlAttention(16, 4, 1, True).eval()
    with closing(native_module().SimBatch([6_415_521], 1, "London")) as batch:
        frames = [frame(batch.observe_objects(controls=True)[0], actor.new_history())]
    with torch.no_grad():
        expected, _ = actor.encode(frames)
    calls = []
    original = actor.edge_attention.forward

    def track(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(actor.edge_attention, "forward", track)
    with torch.inference_mode():
        assert torch.equal(actor.encode(frames)[0], expected)
        assert not calls
        actor.edge_gate[0] = 0.1
        actor.encode(frames)
        assert calls == [True]


def test_edge_attention_distinguishes_routes_with_identical_stations_and_endpoints():
    """Changing two internal stops changes platform neighbors but not simple membership."""
    b = native_module().SimBatch([6511913], 1, "London")
    try:
        o = b.observe_objects()[0]
    finally:
        b.close()
    for j in (20, 21):
        st = dict(o["stations"][0], id=j)
        o["stations"].append(st)
    for i, s in enumerate(o["stations"]):
        s["x"], s["y"] = 68.75 * i, 68.75 * (i % 3)
    ids = [s["id"] for s in o["stations"]]
    o["lines"][0]["stops"] = ids
    other = copy.deepcopy(o)
    other["lines"][0]["stops"] = [ids[0], ids[2], ids[1], ids[3], ids[4]]
    f, g = [frame(obs, History()) for obs in (o, other)]
    np.testing.assert_array_equal(f.x, g.x)
    torch.manual_seed(228)
    base = LondonAttention(32, 4, 1).eval()
    net = LondonAttentionConfig(width=32, heads=4, depth=1, links=True).model().eval()
    assert isinstance(net, LondonLinkAttention)
    net.transfer_spatial_weights(base.state_dict())
    z = base.encode([f, g])[0]
    assert torch.equal(z[0], z[1]) and torch.equal(z, net.encode([f, g])[0])
    action = [STOCK, 0, 0, 3, 0, 0]
    lp = net.decide([f], [action])[1]
    (-lp.sum()).backward()
    assert net.edge_gate.grad.norm() > 0
    with torch.no_grad():
        net.edge_gate.fill_(0.3)
    net.zero_grad(set_to_none=True)
    p = net.decide([f, g], [action, action])[1]
    assert not torch.allclose(p[0], p[1], atol=1.0e-7, rtol=1.0e-7)
    (-p.sum()).backward()
    assert all(g.norm() > 0 for g in net.edge_attention.in_proj_weight.grad.chunk(3))
    reverse = copy.deepcopy(o)
    reverse["lines"][0]["stops"].reverse()
    zr = net.encode([frame(reverse, History())])[0]
    torch.testing.assert_close(net.encode([f])[0], zr)
