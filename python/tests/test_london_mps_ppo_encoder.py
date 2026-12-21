import copy

import numpy as np
import pytest
import torch
from minimetro_agent.engine.native import native_module
from minimetro_agent.learning.london_mps_encoder import MpsPpoEncoder
from minimetro_agent.policy.london_attention import (
    History,
    LondonAttention,
    frame,
    frozen_decisions,
)
from minimetro_agent.policy.london_controls import LondonControlAttention

pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="requires Apple Metal"
)


def cities():
    env = native_module().SimBatch([6501241], 1, "London")
    try:
        original = env.observe_objects()[0]
    finally:
        env.close()
    large = copy.deepcopy(original)
    for i in range(13):
        station = dict(large["stations"][i % 3], id=20 + i, x=45 * i, y=8 * i, queue=["Circle"])
        large["stations"].append(station)
    large["lines"][0].update(stops=[1, 2, 3], closed=False)
    return [frame(original, History()), frame(large, History())]


def test_cpu_master_keeps_its_adam_state_and_ppo_gradient_matches_after_offload():
    torch.manual_seed(8171)
    f = cities()
    fs = [f[i % 2] for i in range(128)]
    actor = LondonAttention(16, 4, 1)
    with torch.no_grad():
        chosen, old, val, _ = actor.decide(fs)
    advantage = torch.linspace(-1.3, 1.3, len(fs))
    target = val + advantage

    def step(n, optimizer):
        _, lp, value, entropy = n.decide(fs, chosen)
        ratio = (lp - old).exp()
        objective = -torch.minimum(advantage * ratio, advantage * ratio.clamp(0.82, 1.18)).mean()
        qkv = torch.autograd.grad(
            objective, n.blocks[0].attention.in_proj_weight, retain_graph=True
        )[0]
        loss = (
            objective
            + 0.45 * torch.nn.functional.smooth_l1_loss(value, target)
            - 0.012 * entropy.mean()
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(n.parameters(), 0.65, error_if_nonfinite=True)
        optimizer.step()
        return [lp, value, entropy, qkv, loss]

    opt = torch.optim.AdamW(actor.parameters(), lr=0.00035, weight_decay=1e-4)
    step(actor, opt)
    metal = copy.deepcopy(actor)
    mo = torch.optim.AdamW(metal.parameters(), lr=0.00035, weight_decay=1e-4)
    mo.load_state_dict(copy.deepcopy(opt.state_dict()))
    ids = {
        k: (id(p), tuple(id(x) for x in mo.state[p].values())) for k, p in metal.named_parameters()
    }
    accelerator = MpsPpoEncoder(metal)
    expected = step(actor, opt)
    with accelerator.updates():
        observed = step(metal, mo)
    for a, b in zip(expected, observed):
        torch.testing.assert_close(a, b, rtol=3e-5, atol=2e-5)
    for (name, p), (k, q) in zip(actor.named_parameters(), metal.named_parameters()):
        assert name == k and q.device.type == q.grad.device.type == "cpu"
        assert ids[k] == (id(q), tuple(id(x) for x in mo.state[q].values()))
        torch.testing.assert_close(p.grad, q.grad, rtol=2e-4, atol=1e-5)
        torch.testing.assert_close(p, q, rtol=2e-4, atol=2e-4)
        for slot, value in opt.state[p].items():
            assert mo.state[q][slot].device.type == "cpu"
            torch.testing.assert_close(value, mo.state[q][slot], rtol=2e-4, atol=1e-6)


def test_partial_updates_and_frozen_or_stochastic_rollouts_always_use_the_cpu(monkeypatch):
    torch.manual_seed(46)
    n = LondonAttention(16, 4, 1)
    f = cities()
    wrapper = MpsPpoEncoder(n, batch_size=2)
    u = np.random.default_rng(52).random((2, 6))
    reference = frozen_decisions(n, f, u, 0.3)
    with torch.no_grad():
        rng = torch.random.get_rng_state()
        online = n.decide(f)
        after = torch.random.get_rng_state()

    def unexpected(*args):
        raise AssertionError("inference or partial minibatch reached Metal")

    monkeypatch.setattr(wrapper.prototype, "forward", unexpected)
    with pytest.raises(RuntimeError, match="cleanup"), wrapper.updates():
        with wrapper.updates():
            assert n.update_encoder == wrapper.encode
        assert n.update_encoder == wrapper.encode
        n.decide(f[:1], [[0, 0, 0, 0, 0, 0]])  # grad enabled but below the batch size
        with torch.no_grad():
            torch.random.set_rng_state(rng)
            sampled = n.decide(f)
            assert all(torch.equal(a, b) for a, b in zip(online, sampled))
            assert torch.equal(torch.random.get_rng_state(), after)
            got = frozen_decisions(n, f, u, 0.3)
            assert all(torch.equal(a, b) for a, b in zip(reference, got))
        raise RuntimeError("cleanup")
    assert "encode" not in vars(n)
    assert n.update_encoder is None


def test_control_actor_combines_metal_tokens_with_cpu_rail_features_and_gradients():
    torch.manual_seed(726)
    cpu = LondonControlAttention(16, 4, 1)
    with torch.no_grad():
        cpu.edge_gate.fill_(0.2)
    metal = copy.deepcopy(cpu)
    fs = cities()

    def step(actor):
        z, raw = actor.encode(fs)
        assert z.device.type == raw.device.type == "cpu"
        loss = (z[:, 0] * torch.arange(z.size(2))).mean()
        return z, *torch.autograd.grad(
            loss, (actor.input.encoders[1][0].weight, actor.edge_ends.weight)
        )

    expected = step(cpu)
    with MpsPpoEncoder(metal, batch_size=2).updates():
        actual = step(metal)
    for left, right in zip(expected, actual):
        torch.testing.assert_close(left, right, rtol=2e-4, atol=2e-5)


def test_metal_replays_feedback_and_truncated_history_from_the_cpu_rollout():
    torch.manual_seed(881)
    actor = LondonControlAttention(16, 4, 1)
    history = actor.new_history()
    city = cities()[0].public
    fs = []
    for k in range(10):
        f = frame(dict(city, tick=k * 25), history)
        actor.remember_prefix(f)
        history.observe(25 * k, {"actions": [{"type": "wait"}]}, True)
        fs.append(f)
    batch = [fs[2], fs[9]]
    previous = fs[1].memory[-1].hidden.copy()

    def run():
        z, _ = actor.encode(batch)
        loss = (z * torch.arange(z.size(-1))).mean()
        return z, *torch.autograd.grad(
            loss, (actor.memory.cell.weight_hh, actor.input.encoders[1][0].weight)
        )

    reference = run()
    with MpsPpoEncoder(actor, batch_size=len(batch)).updates():
        got = run()
    for cpu, gpu in zip(reference, got, strict=True):
        torch.testing.assert_close(cpu, gpu, rtol=2e-4, atol=2e-5)
    np.testing.assert_array_equal(previous, fs[1].memory[-1].hidden)
