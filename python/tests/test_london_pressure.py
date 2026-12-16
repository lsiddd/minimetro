import copy
from types import SimpleNamespace

import numpy as np
import torch
from minimetro_agent.engine.native import native_module
from minimetro_agent.learning.london_pressure import forecast_loss, future_peak_pressures
from minimetro_agent.policy.london_attention import STOCK, History, LondonAttention, frame
from minimetro_agent.policy.london_session import LondonAttentionConfig


def test_forecast_labels_join_public_stations_across_time_and_respect_window():
    def snap(t, ids, values):
        return SimpleNamespace(
            public={"tick": t, "stations": [dict(id=i, pressure=v) for i, v in zip(ids, values)]},
            ns=len(ids),
        )

    a = snap(0, [8, 4], [0.0, 0.0])
    b = snap(100, [4, 8], [0.12, 0.25])
    c = snap(200, [4, 20, 8], [0.5, 1, 0.75])
    end = snap(300, [8, 4, 20], [0.25, 1, 0.75])
    labels = future_peak_pressures([a, b, c], end, 200, 100)
    np.testing.assert_array_equal(labels[id(a)], [0.75, 0.5])
    np.testing.assert_array_equal(labels[id(b)], [1, 0.75])
    np.testing.assert_array_equal(labels[id(c)], [1, 0.75, 0.25])


def test_forecast_starts_as_the_spatial_policy_and_uses_no_future_at_inference():
    torch.manual_seed(614)
    p = LondonAttention(32, 4, 2).eval()
    q = LondonAttentionConfig(width=32, heads=4, depth=2, forecast=True).model().eval()
    q.transfer_spatial_weights(p.state_dict())
    env = native_module().SimBatch([6507190], 1, "London")
    try:
        o = env.observe_objects()[0]
        f = frame(o, History())
        act = [[STOCK, 0, 0, 1, 0, 0]]
        base = p.decide([f], act)
        with_prediction = q.decide([f], act, return_forecast=True)
        assert all(torch.equal(a, b) for a, b in zip(base, with_prediction[:4]))
        assert with_prediction[4].shape == (1, f.ns)
        next_o = copy.deepcopy(o)
        next_o["tick"] += 300
        next_o["stations"][0]["pressure"] = 1.0
        target = future_peak_pressures([f], frame(next_o, History()))
        loss = forecast_loss(with_prediction[4], [f], target)
        loss.backward()
        assert q.pressure_head[0].weight.grad.norm() > 0
        assert all(t.norm() > 0 for t in q.blocks[0].attention.in_proj_weight.grad.chunk(3))
        target[id(f)][:] = 0
        assert torch.equal(with_prediction[1], q.decide([f], act)[1])
    finally:
        env.close()


def test_whole_ppo_minibatch_records_weight_change_and_forecast_error():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "scripts" / "train_london_attention.py"
    spec = importlib.util.spec_from_file_location("london_ppo_forecast_test", path)
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    env = native_module().SimBatch([6507167], 1, "London")
    try:
        o = env.observe_objects()[0]
    finally:
        env.close()
    n = LondonAttentionConfig(width=32, heads=4, depth=1, forecast=True).model()
    f = frame(o, History())
    action = [STOCK, 0, 0, 1, 0, 0]
    _, lp, v, _ = n.decide([f], [action])
    ep = [(f, action, lp.item(), v.item(), 1.0, 0.99), (f, action, lp.item(), v.item(), 0.25, 0.0)]
    opt = torch.optim.AdamW(n.parameters(), lr=0.0003)
    c = SimpleNamespace(
        train_temperature=1.0,
        lam=0.95,
        epochs=1,
        mini=2,
        clip=0.2,
        entropy=0.01,
        forecast_weight=0.5,
    )
    result = trainer.update(
        n,
        opt,
        [ep],
        c,
        np.random.default_rng(705),
        forecast_targets={id(f): np.zeros(f.ns, np.float32)},
    )
    assert (
        result["samples"] == 2
        and result["attention_weight_change"] > 0
        and result["pressure_forecast_loss"] > 0
    )
    assert "current_pressure_mae" in result["forecast_probe"]
