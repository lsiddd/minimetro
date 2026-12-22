import copy
from functools import partial

import numpy as np
import pytest
import torch
from minimetro_agent.engine.native import native_module
from minimetro_agent.learning.london_mps_encoder import MpsPpoEncoder, PpoEncoder
from minimetro_agent.policy.london_attention import (
    History,
    LondonAttention,
    frame,
    frozen_decisions,
)
from minimetro_agent.policy.london_controls import LondonControlAttention

requires_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires Metal")
devices = ["cpu"]
if torch.backends.mps.is_available():
    devices.append("mps")
if torch.cuda.is_available():
    devices.append("cuda")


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


@requires_mps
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


@requires_mps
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


@requires_mps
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


@pytest.mark.parametrize("device", devices)
def test_encoder_replays_feedback_and_truncated_history_from_the_cpu_rollout(device):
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
    with PpoEncoder(actor, device=device, batch_size=len(batch)).updates():
        got = run()
    for cpu, gpu in zip(reference, got, strict=True):
        torch.testing.assert_close(cpu, gpu, rtol=2e-4, atol=2e-5)
    np.testing.assert_array_equal(previous, fs[1].memory[-1].hidden)


def test_encoder_rejects_unsupported_or_missing_devices():
    actor = LondonControlAttention(16, 4, 1)
    with pytest.raises(ValueError, match="device"):
        PpoEncoder(actor, device="invalid")
    for device in {"mps", "cuda"} - set(devices):
        with pytest.raises(ValueError, match="unavailable"):
            PpoEncoder(actor, device=device)


@pytest.mark.parametrize("device", devices)
def test_mixed_precision_is_limited_to_the_transformer(device):
    torch.manual_seed(28)
    actor = LondonControlAttention(16, 4, 1)
    fs = cities()
    if (device == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False)) or (
        device == "mps" and not torch.backends.mps.is_macos_or_newer(14, 0)
    ):
        with pytest.raises(ValueError, match="bfloat16"):
            PpoEncoder(actor, device=device, bf16=True)
        return
    expected = actor.encode(fs)[0]
    encoder = PpoEncoder(actor, device=device, bf16=True, batch_size=len(fs))
    precision = []
    for layer in (encoder.prototype.memory.cell, encoder.prototype.blocks[0].expand):
        layer.register_forward_hook(lambda module, args, output: precision.append(output.dtype))
    with encoder.updates():
        actual, raw = actor.encode(fs)
        actual[:, 0, 0].sum().backward()
    assert precision == [torch.float32, torch.bfloat16]
    assert actual.dtype == raw.dtype == torch.float32
    torch.testing.assert_close(actual, expected, atol=0.025, rtol=0.025)
    grad = actor.blocks[0].attention.in_proj_weight.grad
    assert grad.dtype == torch.float32 and grad.device.type == "cpu"
    assert torch.isfinite(grad).all() and grad.norm() > 0


def test_compiled_encoder_refreshes_parameters_and_supports_two_backward_passes(monkeypatch):
    from torch._functorch import config

    # Exercise AOT autograd on CI hosts without requiring a system C++ compiler.
    monkeypatch.setattr(torch, "compile", partial(torch.compile, backend="aot_eager"))
    original = getattr(config, "donated_buffer", None)
    torch.manual_seed(9)
    actor = LondonControlAttention(16, 4, 1)
    fs = cities()
    encoder = PpoEncoder(actor, device="cpu", batch_size=len(fs), compile=True)
    opt = torch.optim.AdamW(actor.parameters(), lr=0.01)
    for _ in range(2):
        expected = actor.encode(fs)[0].detach()
        with encoder.updates():
            opt.zero_grad(set_to_none=True)
            z, _ = actor.encode(fs)
            torch.testing.assert_close(z, expected)
            objective = z[:, 0, 0].sum()
            qkv = actor.blocks[0].attention.in_proj_weight
            probe = torch.autograd.grad(objective, qkv, retain_graph=True)[0]
            objective.backward()
            torch.testing.assert_close(qkv.grad, probe)
            opt.step()
        assert getattr(config, "donated_buffer", None) == original
        assert actor.update_encoder is None


@pytest.mark.parametrize("device", devices)
def test_rollout_reuses_attention_weights_and_preserves_exact_cpu_memory(device):
    torch.manual_seed(134)
    actor = LondonControlAttention(16, 4, 1)
    cpu = copy.deepcopy(actor)
    encoder = PpoEncoder(actor, device=device)
    layouts = [f.public for f in cities()]
    histories = [actor.new_history() for _ in layouts]
    expected_histories = [cpu.new_history() for _ in layouts]
    copies = []
    encoder.prototype.blocks[0].register_forward_hook(
        lambda module, args, output: copies.append(module.expand.weight)
    )

    for episode in range(2):
        with encoder.rollout(), torch.inference_mode():
            for step in range(2):
                tick = (episode * 2 + step) * 25
                fs = [frame(dict(o, tick=tick), h) for o, h in zip(layouts, histories)]
                refs = [frame(dict(o, tick=tick), h) for o, h in zip(layouts, expected_histories)]
                actual = actor.encode(fs)[0]
                torch.testing.assert_close(actual, cpu.encode(refs)[0], rtol=2e-4, atol=2e-5)
                for f, expected in zip(fs, refs):
                    np.testing.assert_array_equal(f.memory[-1].hidden, expected.memory[-1].hidden)
                    assert f.rail_features is not None
                for history in histories + expected_histories:
                    history.observe(tick, {"actions": [{"type": "wait"}]}, True)
            actor.eval()
            actor.encode(fs)
            actor.train()
        assert actor.update_encoder is None
        assert len(copies) == 2 * (episode + 1)
        assert copies[-1] is copies[-2] and copies[-1].device.type == device
        with torch.no_grad():
            actor.blocks[0].expand.weight.add_(0.1)
            cpu.load_state_dict(actor.state_dict())


@pytest.mark.parametrize("device", devices)
@torch.inference_mode()
def test_device_search_shares_weights_and_preserves_each_city_stream(device):
    from contextlib import closing

    from minimetro_agent.learning.london_search_pool import search_batch, search_workers
    from minimetro_agent.policy.london_search import SearchConfig, public_search_rng

    torch.manual_seed(96)
    actor = LondonControlAttention(16, 4, 1, True)
    with closing(native_module().SimBatch([2, 5, 7, 11])) as batch:
        layouts = batch.observe_objects(controls=True)
    config = SearchConfig(simulations=16, workers=4)

    def collect(pool):
        requests = []
        for i, city in enumerate(layouts):
            history = actor.new_history()
            requests.append((frame(city, history), history, public_search_rng(522, i)))
        return list(search_batch(actor, requests, config, pool, temperature=1, compact=True))

    with PpoEncoder(actor, device=device).rollout():
        serial = collect(None)
        with search_workers(actor, config, len(layouts), streaming=True) as pool:
            assert pool is not None
            concurrent = collect(pool)
    assert actor.update_encoder is None
    for first, second in zip(serial, concurrent, strict=True):
        np.testing.assert_array_equal(first.actions, second.actions)
        np.testing.assert_array_equal(first.tree.q, second.tree.q)
        np.testing.assert_array_equal(first.tree.visits, second.tree.visits)
        np.testing.assert_array_equal(first.tree.policy, second.tree.policy)
        assert first.simulated_ticks == second.simulated_ticks


def test_interrupted_rollout_restores_encoder_and_preserves_master_parameters():
    actor = LondonControlAttention(16, 4, 1, True)
    encoder = PpoEncoder(actor, device="cpu", batch_size=2)
    previous = tuple(encoder.prototype.parameters())
    master = tuple(actor.parameters())
    with pytest.raises(RuntimeError, match="cancel"):
        with encoder.rollout():
            assert all(p.device.type == "cpu" for p in encoder.prototype.parameters())
            raise RuntimeError("cancel")
    assert actor.update_encoder is None
    assert all(a is b for a, b in zip(master, actor.parameters(), strict=True))
    assert all(a is b for a, b in zip(previous, encoder.prototype.parameters(), strict=True))


@torch.inference_mode()
def test_batched_rollout_pads_different_city_sizes_and_returns_unpadded_tokens():
    from concurrent.futures import Future

    from minimetro_agent.learning.london_mps_encoder import RolloutEncoder

    actor = LondonControlAttention(16, 4, 1, True, self_play=True)
    encoder = PpoEncoder(actor, device="cpu")
    with encoder.rollout():
        service = RolloutEncoder(encoder)
        pending = []
        expected = []
        for n in (5, 7):
            x = torch.randn(1, n, 16)
            mask = torch.zeros(1, n)
            edges = torch.randn(1, n, n, actor.blocks[0].attention.edges.in_features)
            pending.append((Future(), x, mask, edges))
            expected.append(encoder._encode(None, x, mask, edges))
        service._pending[1] = pending
        service._run(1)
        assert service.stats["batches"] == 1 and service.stats["requests"] == 2
        for req, reference in zip(pending, expected, strict=True):
            torch.testing.assert_close(req[0].result(), reference)
