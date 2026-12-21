import numpy as np
import torch
from minimetro_agent.engine.native import native_module
from minimetro_agent.policy.london_attention import (
    STOCK,
    History,
    LondonAttention,
    frame,
    frozen_decisions,
    to_plan,
)
from minimetro_agent.policy.london_session import LondonAttentionConfig
from minimetro_agent.policy.london_train_drop import DROP_STOCK, FRACTIONS


def test_all_drop_positions_move_the_same_train_to_different_places():
    batch = native_module().SimBatch([6501241] * 5, 1, "London")
    try:
        obs = batch.observe_objects()
        acts = [[STOCK if i == 0 else DROP_STOCK, 0, 0, 1, 0, i] for i in range(5)]
        plans = [to_plan(o, a) for o, a in zip(obs, acts)]
        assert [p["actions"][-1]["fraction"] for p in plans] == list(FRACTIONS)
        out = batch.step_active(list(range(5)), plans, [1] * 5)
        assert all(row["accepted"] for row in out["outcomes"])
        assert len({(s["trains"][0]["x"], s["trains"][0]["y"]) for s in out["observations"]}) == 5
        assert len({tuple(s["lines"][0]["stops"]) for s in out["observations"]}) == 1
    finally:
        batch.close()


def test_position_likelihood_sums_to_parent_and_matches_frozen_and_training_samples():
    b = native_module().SimBatch([6501241], 1, "London")
    try:
        f = frame(b.observe_objects()[0], History())
    finally:
        b.close()
    torch.manual_seed(8523)
    parent = LondonAttention(width=16, heads=2, depth=1)
    with torch.no_grad():
        parent.family.bias.fill_(-100)
        parent.family.bias[STOCK] = 100
    model = LondonAttentionConfig(width=16, heads=2, depth=1, train_drop=True).model()
    model.transfer_parent(parent.state_dict())
    x = parent.decide([f], greedy=True)[0][0].tolist()
    assert x[0] == STOCK
    choices = [x] + [[DROP_STOCK, *x[1:5], i] for i in range(1, 5)]
    _, lp, v, _ = model.decide([f] * 5, choices, behavior_temperature=0.8)
    _, old, ov, _ = parent.decide([f], [x], behavior_temperature=0.8)
    torch.testing.assert_close((lp - old).exp().sum(), torch.tensor(1.0))
    torch.testing.assert_close(v, ov.expand_as(v))
    (-lp[3]).backward()
    assert model.drop_position[-1].weight.grad.norm() > 0
    for i in range(12):
        u = np.random.default_rng(i).random((1, 6))
        full = frozen_decisions(model, [f], u, 0.8)[0]
        fast = frozen_decisions(model, [f], u, 0.8, actions_only=True)[0]
        assert torch.equal(full, fast)
    with torch.no_grad():
        acts, p, _, _ = model.decide([f] * 16, behavior_temperature=0.8)
        replay = model.decide([f] * 16, acts, behavior_temperature=0.8)
    torch.testing.assert_close(p, replay[1])
