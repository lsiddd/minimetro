import numpy as np
import torch
from minimetro_agent.engine.native import native_module
from minimetro_agent.policy.loading import load_policy
from minimetro_agent.policy.london_attention import (
    STOCK,
    WAIT,
    History,
    LondonAttention,
    frame,
    frozen_decisions,
    to_plan,
)
from minimetro_agent.policy.london_temporal import LondonTemporalAttention


def test_memory_starts_as_the_parent_and_learns_from_order_history(tmp_path):
    torch.manual_seed(3)
    spatial = LondonAttention(32, 4, 2).eval()
    temporal = LondonTemporalAttention(32, 4, 2).eval()
    temporal.transfer_spatial_weights(spatial.state_dict())
    batch = native_module().SimBatch([6501281], 1, "London")
    try:
        h = History()
        initial = batch.observe_objects()[0]
        a = [STOCK, 0, 0, 1, 0, 0]
        p = to_plan(initial, a)
        res = batch.step_active([0], [p], [100])
        h.observe(initial["tick"], p, res["outcomes"][0]["accepted"])
        assert len(h.orders) == 1 and h.orders[0][2]
        next_obs = res["observations"][0]
        frames = [frame(initial, History()), frame(next_obs, h)]
        stream = np.random.default_rng(8).random((2, 6))
        for x, y in zip(
            frozen_decisions(spatial, frames, stream, 0.3),
            frozen_decisions(temporal, frames, stream, 0.3),
        ):
            assert torch.equal(x, y)

        logp = temporal.decide([frames[1]], [a])[1]
        (-logp.sum()).backward()
        assert temporal.order_gate.grad.norm() > 0
        torch.manual_seed(5)
        with torch.no_grad():
            temporal.order_gate.uniform_(0.10, 0.24)
        temporal.zero_grad(set_to_none=True)
        logp = temporal.decide([frames[1]], [a])[1]
        (-logp.sum()).backward()
        assert all(g.norm() > 0 for g in temporal.order_attention.in_proj_weight.grad.chunk(3))
        without = frame(next_obs, h)
        without.orders = ()
        assert not torch.equal(logp, temporal.decide([without], [a])[1])

        path = tmp_path / "temporal.pt"
        torch.save(
            dict(
                architecture="london_attention_v1",
                iteration=0,
                rules=6,
                interval=100,
                model=temporal.state_dict(),
                config=temporal.config,
                evaluation_temperature=0.3,
                evaluation_rng=362983,
            ),
            path,
        )
        live, _ = load_policy(path)
        assert isinstance(live.model, LondonTemporalAttention) and live.temperature == 0.3
        assert torch.equal(live.model.order_gate, temporal.order_gate)

        for t in range(14):
            h.observe(101 + t, p, False)
        h.observe(120, to_plan(initial, [WAIT, 0, 0, 0, 0, 0]), True)
        assert len(h.orders) == 12 and h.orders[-1][:3] == (114, 0, False)
        assert len(frames[1].orders) == 1
    finally:
        batch.close()
