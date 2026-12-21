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
from minimetro_agent.policy.london_endgame import LondonEndgameAttention
from train_london_opening import (
    OpeningCollector,
    frozen_suffix_digest,
    opening_returns,
    play,
    update,
)


def test_discounted_tail_and_early_terminal_loss_both_reach_ppo():
    def step(score, reward, discount):
        return (
            SimpleNamespace(public={"score": score, "tick": 100 * score}),
            [0] * 6,
            0.0,
            0.0,
            reward,
            discount,
        )

    eps = [[step(0, 1, 0.5), step(2, 2, 0.5), step(3, 4, 0)], [step(0, 1, 0)]]
    rows = [dict(start_tick=0, terminal=True, score=k) for k in (4, 1)]
    trimmed = opening_returns(eps, rows, 2, 10, 5)
    assert len(trimmed[0]) == len(trimmed[1]) == 1
    assert trimmed[0][0][-2:] == (3.0, 0.0)
    assert trimmed[1][0][-2:] == (-1.0, 0.0)
    assert rows[0]["handoff_tick_score"] == [200, 2]
    assert rows[1]["handoff_tick_score"] is None and rows[1]["early_loss_penalty_raw"] == 10


def test_real_early_gradient_and_saved_frozen_continuation():
    torch.manual_seed(274083)
    torch.set_num_threads(1)
    parent = LondonAttention(16, 2, 1)
    net = LondonEndgameAttention(16, 2, 1, endgame_score=2)
    net.transfer_spatial_weights(parent.state_dict())
    net.requires_grad_(False)
    net.opening.requires_grad_(True)
    before = frozen_suffix_digest(net)
    c = SimpleNamespace(
        workers=1,
        interval=250,
        eval_temperature=0.3,
        policy_rng=362983,
        train_temperature=0.8,
        gamma=0.99,
        lam=0.95,
        scale=5.0,
        shaping=1.0,
        epochs=2,
        mini=64,
        clip=0.14,
        entropy=0.01,
        branches=0,
        endgame_score=0,
    )
    episodes, records = play(OpeningCollector(net, 0.3), [9471898, 9471899], c, True)
    assert all(row["terminal"] and row["start_tick"] == 0 for row in records)
    early = opening_returns(episodes, records, 2, 80, 5)
    assert any(row["handoff_tick_score"] is not None for row in records)
    assert all(step[0].public["score"] < 2 for ep in early for step in ep)
    result = update(
        net.opening,
        torch.optim.AdamW(net.opening.parameters(), lr=0.0005),
        early,
        c,
        np.random.default_rng(523285),
    )
    assert all(x > 0 for x in result["policy_gradient_qkv"])
    assert result["attention_weight_change"] > 0 and frozen_suffix_digest(net) == before
    e = native_module().SimBatch([9471898], 1, "London")
    try:
        o = e.observe_objects()[0]
    finally:
        e.close()
    mature = frame(dict(o, score=2), History())
    u = np.random.default_rng(17253).random((1, 6))
    a, b = [frozen_decisions(model, [mature], u, 0.3) for model in (parent, net)]
    for left, right in zip(a, b):
        assert torch.equal(left, right)
