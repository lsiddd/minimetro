import copy

import numpy as np
import pytest
import torch
from minimetro_agent.engine.native import native_module
from minimetro_agent.policy.london_attention import STOCK, History, LondonAttention, frame
from minimetro_agent.policy.london_relations import public_relations
from minimetro_agent.policy.london_session import LondonAttentionConfig


def maps():
    batch = native_module().SimBatch([6_415_521], 1, "London")
    try:
        o = batch.observe_objects()[0]
    finally:
        batch.close()
    for i in range(2):
        o["stations"].append(dict(o["stations"][0], id=71 + i))
    for i, s in enumerate(o["stations"]):
        s["x"], s["y"] = i * 65.5, (i % 2) * 68.75
    a, b, c, d, e = [s["id"] for s in o["stations"]]
    o["stations"][0]["queue"] = [o["stations"][2]["shape"]] * 3
    o["lines"][0]["stops"] = [a, b, c, d, e]
    alt = copy.deepcopy(o)
    alt["lines"][0]["stops"] = [a, c, b, d, e]
    return o, alt


def test_relations_derive_directional_demand_and_exact_visible_rails():
    base, alt = maps()
    f, g = (frame(o, History()) for o in (base, alt))
    raw = torch.from_numpy(np.stack((f.x, g.x)))
    r = public_relations([f, g], raw)
    assert r.shape == (2, len(f.x), len(f.x), 8)
    assert r[0, 1, 3, 3] == r[0, 3, 1, 4] == 0.5
    assert r[0, 1, 2, 6] == 1 and r[1, 1, 2, 6] == 0
    line = f.ns + 1
    assert r[0, line, 1, 7] == 1 and r[0, line, 2, 7] == 0
    base["lines"][0]["closed"] = True
    loop = frame(base, History())
    rr = public_relations([loop], torch.from_numpy(loop.x)[None])[0]
    assert rr[1, 5, 6] == 1 and rr[:, :, 7].sum() == 0


def test_relation_attention_learns_from_actions_and_preserves_parent_at_transfer():
    original, changed = maps()
    f, g = (frame(o, History()) for o in (original, changed))
    assert np.array_equal(f.x, g.x)
    torch.manual_seed(887)
    base = LondonAttention(32, 4, 1).eval()
    net = LondonAttentionConfig(width=32, heads=4, depth=1, relations=True).model().eval()
    net.transfer_spatial_weights(base.state_dict())
    z, _ = base.encode([f, g])
    assert torch.equal(z, net.encode([f, g])[0])
    actions = [[STOCK, 0, 0, 2, 0, 0]] * 2
    loss = -net.decide([f, g], actions)[1].sum()
    loss.backward()
    assert net.relation_gate.grad.norm() > 0
    with torch.no_grad():
        net.relation_gate.fill_(0.5)
    net.zero_grad(set_to_none=True)
    zz, _ = net.encode([f, g])
    assert (zz[0, 0] - zz[1, 0]).abs().max() > 1e-7
    _, lp, *_ = net.decide([f, g], actions)
    (-lp.sum()).backward()
    assert all(g.norm() > 0 for g in net.relation_attention.in_proj_weight.grad.chunk(3))
    assert net.relation_bias[0].weight.grad.norm() > 0
    assert net.relation_readout.weight.grad.norm() > 0
    reversed_order = copy.deepcopy(original)
    reversed_order["lines"][0]["stops"].reverse()
    torch.testing.assert_close(zz[:1], net.encode([frame(reversed_order, History())])[0])
    with pytest.raises(ValueError):
        LondonAttentionConfig(relations=True, links=True)


def test_padding_and_station_order_do_not_leak_into_relation_attention():
    orig, other = maps()
    other["stations"] = other["stations"][:3]
    other["lines"][0]["stops"] = []
    f, small = (frame(o, History()) for o in (orig, other))
    reordered = copy.deepcopy(orig)
    reordered["stations"].reverse()
    reordered = frame(reordered, History())
    net = LondonAttentionConfig(width=32, heads=4, depth=1, relations=True).model().eval()
    with torch.no_grad():
        net.relation_gate.fill_(0.7)
        z = net.encode([f, small])[0]
        torch.testing.assert_close(z[1, : len(small.x)], net.encode([small])[0][0])
        p = net.encode([reordered])[0][0]
        torch.testing.assert_close(z[0, 0], p[0])
        torch.testing.assert_close(z[0, 1 : 1 + f.ns], p[1 : 1 + f.ns].flip(0))


def test_public_kinematics_transfers_route_order_and_gaps():
    from minimetro_agent.policy.london_relations import _rail_features

    points = ((0, 0), (30, 0), (180, 0), (260, 0))
    shapes = (0, 1, 0, 2)
    routes = (((0, 1, 2), False, True), ((2, 3), False, True))
    x, durations = _rail_features(points, shapes, routes)
    assert durations[0, 0, 1][0] > 30 / 65
    assert x[0, 3, 4] == 1
    assert x[0, 3, 2] * 60 == pytest.approx(
        sum(durations[key][0] for key in [(0, 0, 1), (0, 1, 2), (1, 2, 3)])
    )
    assert x[4, 0, 14] < x[4, 1, 14] < x[4, 2, 14]
    assert x[4, 0, 16] == pytest.approx(1 / 12)
    assert x[4, 0, 17] == -1
    gaps, _ = _rail_features(points, shapes, (((0, None, 2), False, True), routes[1]))
    assert gaps[0, 3, 6] == 1 and gaps[0, 2, 7] == 0
    empty, _ = _rail_features(points, shapes, ((routes[0][0], False, False), routes[1]))
    assert empty[0, 2, 6] and empty[0, 1, 7]


def test_line_distances_distinguish_loops_and_gaps_while_reusing_station_shapes():
    from minimetro_agent.policy.london_relations import _stop_features

    glyphs = (2, 4, 4, 7)
    line = _stop_features(glyphs, False)
    loop = _stop_features(glyphs, True)
    gap = _stop_features((2, None, 4, 7), False)
    assert line[0, 8] == pytest.approx(3 / 12) and loop[0, 8] == pytest.approx(1 / 12)
    assert gap[0, 8] == -1 and gap[2, 8] == pytest.approx(1 / 12)
    assert _stop_features(glyphs, False) is line and not line.flags.writeable


def test_packed_track_batches_match_single_city_buffers_and_legs_in_order():
    native = native_module()
    points = [(100, 0), (40, 0), (75, 60), (300, 10)]
    requests = [
        (points, [([0, 1, 2], True, True), ([3, None, 2], False, True)]),
        ([], []),
        (points[:2], [([0, 1], False, False)]),
    ]
    results = native.public_london_tracks_batch(requests)
    for request, (packed, legs) in zip(requests, results, strict=True):
        matrix, expected = native.public_london_tracks(*request)
        assert packed == np.asarray(matrix, np.float32).tobytes()
        assert legs == expected
    with pytest.raises(ValueError, match="station index"):
        native.public_london_tracks_batch([*requests, (points, [([0, 4], False, True)])])


def test_rail_prewarm_batches_distinct_layouts_and_reuses_them_in_any_order(monkeypatch):
    from minimetro_agent.policy import london_relations
    from minimetro_agent.policy.london_graph import graph_batch

    native = native_module()
    batch = native.public_london_tracks_batch
    calls = []

    def tracked(requests):
        calls.append(len(requests))
        return batch(requests)

    monkeypatch.setattr(native, "public_london_tracks_batch", tracked)
    monkeypatch.setattr(london_relations, "_topologies", london_relations.OrderedDict())
    base, alt = maps()
    f, g, duplicate = (frame(o, History()) for o in (base, alt, base))
    london_relations.prepare_rail_features([g, f, duplicate])
    fg = graph_batch([f, g])[2]
    assert torch.equal(fg[0], graph_batch([duplicate])[2][0])
    assert torch.equal(fg[1], graph_batch([g])[2][0])
    assert calls == [2]
    assert f.link_features is duplicate.link_features and f.link_features is not g.link_features
    assert f.link_features is not None and not f.link_features[2].flags.writeable
    alt["stations"][0]["x"] += 0.01
    moved = frame(alt, History())
    graph_batch([moved])
    assert calls == [2, 1]
    assert moved.link_features is not g.link_features
    assert not np.array_equal(moved.link_features[2], g.link_features[2])


def test_every_control_block_uses_edge_keys_values_and_bias_and_ignores_padding():
    from minimetro_agent.policy.london_graph import RailBlock
    from minimetro_agent.policy.london_relations import RELATION_DIM

    torch.manual_seed(44)
    blocks = [RailBlock(16, 4) for _ in range(4)]
    x = torch.randn(1, 4, 16)
    relations = torch.randn(1, 4, 4, RELATION_DIM, requires_grad=True)
    mask = torch.tensor([[0.0, 0.0, 0.0, -torch.inf]])
    for block in blocks:
        x = block(x, mask, relations)
    x[0, 0, 0].backward()
    assert relations.grad[0, :3, :3].abs().sum() > 0
    assert relations.grad[0, :, 3].count_nonzero() == 0
    for block in blocks:
        key, value, bias = block.attention.edges.weight.grad.chunk(3)
        assert all(part.norm() > 0 for part in (key, value, bias))


def test_training_reuses_rail_geometry_after_shuffle_and_padding_changes(monkeypatch):
    from minimetro_agent.policy import london_relations
    from minimetro_agent.policy.london_graph import graph_batch

    base, alt = maps()
    alt["stations"].append(dict(alt["stations"][0], id=444))
    f, g = (frame(o, History()) for o in (base, alt))
    expected = graph_batch([g, f])[2]
    assert f.rail_features is None and g.rail_features is None
    graph_batch([f], retain=True)
    graph_batch([g], retain=True)

    def unexpected(*args):
        pytest.fail("recomputed a retained railway")

    monkeypatch.setattr(london_relations, "_rail_features", unexpected)
    assert torch.equal(expected, graph_batch([g, f])[2])


def test_replay_shares_topology_without_sharing_train_arrivals():
    from minimetro_agent.policy.london_graph import graph_batch

    base, _ = maps()
    a, b = base["lines"][0]["stops"][:2]
    base["trains"] = [
        dict(
            id=501,
            line=0,
            x=0,
            y=0,
            angle=0,
            carriages=0,
            passengers=[[]],
            service={"active": True, "retired_track": False, "from": a, "to": b, "eta": 12.0},
        )
    ]
    later = copy.deepcopy(base)
    later["trains"][0]["service"]["eta"] = 3.0
    f, g = (frame(o, History()) for o in (base, later))
    expected = graph_batch([f, g], retain=True)[2]
    arrivals = expected[:, -1, 1 : f.ns + 1, 35:37]
    assert torch.equal(arrivals, expected[:, 1 : f.ns + 1, -1, 35:37])
    torch.testing.assert_close(arrivals[:, 1, 0], torch.tensor([12.0 / 60, 3.0 / 60]))
    assert arrivals[..., 1].all()
    assert f.rail_features[0] is g.rail_features[0]
    assert f.rail_features[1] != g.rail_features[1]
    assert torch.equal(expected.flip(0), graph_batch([g, f])[2])
    express, reverse = copy.deepcopy(base), copy.deepcopy(base)
    express["trains"][0]["shinkansen"] = True
    reverse["trains"][0]["service"].update({"from": b, "to": a})
    other = graph_batch([frame(o, History()) for o in (express, reverse)])[2]
    fast, opposite = other[:, -1, 1 : f.ns + 1, 35]
    regular = arrivals[0, :, 0]
    assert opposite[0] == fast[1] == regular[1]
    assert fast[2] < regular[2] < regular[-1] < regular[0]
