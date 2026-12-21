import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from minimetro_agent.engine.native import native_module
from minimetro_agent.policy.london_attention import (
    History,
    LondonAttention,
    frame,
    frozen_decisions,
)
from minimetro_agent.policy.london_session import LondonAttentionConfig


def frames():
    b = native_module().SimBatch([5928711], 1, "London")
    try:
        o = b.observe_objects()[0]
    finally:
        b.close()
    return [frame(dict(copy.deepcopy(o), score=k), History()) for k in (699, 700, 901)]


def test_opening_identical_and_late_gradient_does_not_update_it():
    torch.manual_seed(924)
    f = frames()
    base = LondonAttention(32, 4, 1).eval()
    net = LondonAttentionConfig(width=32, heads=4, depth=1, endgame_score=700).model().eval()
    net.transfer_spatial_weights(base.state_dict())
    u = np.random.default_rng(129).random((3, 6))
    assert net.phases(f) == [[0], [1, 2]]
    expected = frozen_decisions(base, f, u, 0.3, actions_only=True)[0]
    assert torch.equal(frozen_decisions(net, f, u, 0.3, actions_only=True)[0], expected)
    a, p, v = net.training_decisions(f, u, 0.3, 0.8)
    assert torch.equal(a[0], expected[0]) and p[0] == v[0] == 0
    _, lp, _, _ = net.decide(f[1:], a[1:], behavior_temperature=0.8)
    torch.testing.assert_close(lp, p[1:])
    W = net.blocks[0].attention.in_proj_weight
    old = W.detach().clone()
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    opt.zero_grad()
    (-lp.mean()).backward()
    opt.step()
    assert not torch.equal(W, old)
    assert all(torch.equal(t, net.opening.state_dict()[k]) for k, t in base.state_dict().items())
    assert torch.equal(frozen_decisions(net, f[:1], u[:1], 0.3, actions_only=True)[0], expected[:1])
    # Stored PPO decisions preserve ordering for a mixed batch as well.
    mixed = net.decide(f, a, behavior_temperature=0.8)
    for i in range(len(f)):
        row = net.decide([f[i]], a[i : i + 1], behavior_temperature=0.8)
        for x, y in zip(row, mixed):
            torch.testing.assert_close(x, y[i : i + 1], atol=1e-5, rtol=1e-5)


def test_positional_decision_options_follow_each_city_across_the_score_threshold():
    torch.manual_seed(128)
    early, late, later = frames()
    cities = [late, early, later]
    net = LondonAttentionConfig(width=16, heads=2, depth=1, endgame_score=700).model().eval()
    uniforms = np.random.default_rng(52).random((len(cities), 6))
    batch = net.decide(cities, None, False, uniforms, 0.3, 0.8, False, False)
    for i, city in enumerate(cities):
        actor = net.opening if city is early else net
        single = actor.decide(
            [city], uniforms=uniforms[i : i + 1], temperature=0.3, behavior_temperature=0.8
        )
        for actual, expected in zip(batch, single, strict=True):
            torch.testing.assert_close(actual[i : i + 1], expected)


def test_real_collector_only_backpropagates_after_public_score_threshold():
    import importlib.util

    path = Path(__file__).resolve().parents[2] / "scripts/train_london_attention.py"
    spec = importlib.util.spec_from_file_location("endgame_ppo_test", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    parent = LondonAttention(16, 2, 1)
    cfg = LondonAttentionConfig(width=16, heads=2, depth=1, endgame_score=1)
    net = cfg.model()
    net.transfer_spatial_weights(parent.state_dict())
    c = SimpleNamespace(
        workers=1,
        branches=0,
        eval_temperature=0.3,
        policy_rng=45,
        interval=250,
        train_temperature=0.9,
        gamma=0.99,
        shaping=0.7,
        scale=5,
        endgame_score=1,
    )
    eps, rows = m.play(net, [6984521, 6984521], c, True)
    assert rows[0]["endgame_entry_tick_score"] == rows[1]["endgame_entry_tick_score"]
    for ep, r in zip(eps, rows):
        assert r["terminal"] and r["endgame_gradient_steps"] == len(ep)
        assert all(f.public["score"] >= 1 for f, *_ in ep)
        assert r["decisions"] > len(ep)
