"""Compare training on CPU with a dense encoder and the categorical reference."""

import torch
from minimetro_agent.policy.london_attention import History, LondonAttention, frame
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence


class DenseAttention(LondonAttention):
    def encode(self, frames):
        values = [torch.from_numpy(f.x) for f in frames]
        raw = pad_sequence(values, batch_first=True)
        sizes = torch.tensor([len(x) for x in values])
        padding = torch.arange(raw.shape[1])[None, :] >= sizes[:, None]
        z = self.input(raw)
        for block in self.blocks:
            z = block(z, padding)
        return self.norm(z), raw


def public_frame(i):
    n = (3, 12, 24, 6)[i % 4]
    shapes = ("Circle", "Triangle", "Square")
    stations = [
        dict(
            id=k + 1,
            shape=shapes[k % 3],
            x=19.0 * k,
            y=13.0 * (k % 5),
            queue=[shapes[(k + 1) % 3]] * ((k + i) % 5),
            pressure=(k % 5) * 0.15,
            interchange=k == 1,
        )
        for k in range(n)
    ]
    trains = (
        [dict(line=0, id=101, x=10.0, y=15.0, angle=1.0, passengers=[["Square"]], carriages=0)]
        if i % 3
        else []
    )
    if trains and i % 2:
        trains.append({**trains[0], "id": 102, "line": 2, "x": 35.0})
    observation = dict(
        rules_version=6,
        map="London",
        mode="Normal",
        tick=65 * i,
        stations=stations,
        lines=[dict(stops=stops, closed=False) for stops in ([1, 2], [], [2, 3])],
        trains=trains,
        stock=dict(locomotives=2, carriages=1, tunnels=3, interchanges=1),
        upgrade_offers=["Line", "Tunnels"] if i % 9 == 0 else [],
    )
    return frame(observation, History())


def test_spatial_training_matches_dense_categorical_outputs_rng_and_gradients():
    frames = [public_frame(i) for i in range(68)]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(354)
        dense = DenseAttention(16, 4, 2).train()
        # Make train moves frequent enough to exercise the vehicle pointer.
        with torch.no_grad():
            dense.family.bias[2] += 2.0
        fast = LondonAttention(16, 4, 2).train()
        fast.load_state_dict(dense.state_dict())

        # Enabled gradients select the ordinary Categorical path. Both encoders
        # have training-mode MultiheadAttention and zero dropout.
        torch.manual_seed(71)
        with torch.enable_grad():
            expected = dense.decide(frames)
        expected_rng = torch.get_rng_state()
        torch.manual_seed(71)
        with torch.no_grad():
            actual = fast.decide(frames)
        assert torch.equal(torch.get_rng_state(), expected_rng)
        for x, y in zip(expected, actual, strict=True):
            assert torch.equal(x, y)
        actions, ref_logp, ref_value, _ = expected
        assert 7 in actions[:, 0]  # Weekly offers take a different operand path.
        assert (actions[:, 0] == 2).any()  # At least one sampled train move.

        advantage = torch.linspace(-1.0, 1.0, len(frames))
        old_logp = ref_logp.detach() + advantage * 0.37
        target = ref_value.detach() - advantage
        dense_prediction = None
        seen = []
        hook = fast.input.register_forward_pre_hook(
            lambda _module, args: seen.append(tuple(args[0].shape[:2]))
        )
        try:
            for model in (dense, fast):
                fixed, lp, value, entropy = model.decide(frames, actions)
                ratio = (lp - old_logp).exp()
                objective = -torch.minimum(advantage * ratio, advantage * ratio.clamp(0.82, 1.18))
                loss = objective.mean() + 0.45 * F.smooth_l1_loss(value, target)
                loss = loss - 0.012 * entropy.mean()
                assert torch.equal(fixed, actions)
                prediction = (lp.detach(), value.detach(), entropy.detach(), loss.detach())
                if dense_prediction is None:
                    dense_prediction = prediction
                else:
                    for x, y in zip(dense_prediction, prediction, strict=True):
                        torch.testing.assert_close(x, y, atol=1e-5, rtol=3e-5)
                loss.backward()
        finally:
            hook.remove()
        assert len(seen) > 1
        assert sum(batch * tokens for batch, tokens in seen) < len(frames) * max(
            len(f.x) for f in frames
        )
        for (key, p), (other, q) in zip(
            dense.named_parameters(), fast.named_parameters(), strict=True
        ):
            assert key == other
            assert p.grad is not None and q.grad is not None, key
            torch.testing.assert_close(p.grad, q.grad, atol=4e-6, rtol=5e-5)
        for block in fast.blocks:
            assert all(g.norm() > 0 for g in block.attention.in_proj_weight.grad.chunk(3))


def test_control_buckets_keep_entity_memory_outputs_and_gradients():
    import copy

    from minimetro_agent.policy.london_controls import LondonControlAttention

    torch.manual_seed(23)
    net = LondonControlAttention(16, 4, 1)
    frames = []
    for i in range(4):
        history = net.new_history()
        obs = public_frame(i).public
        for index, line in enumerate(obs["lines"]):
            line["index"] = index
        frame(obs, history)
        history.observe(obs["tick"], {"actions": [{"type": "wait"}]}, True)
        frames.append(frame(dict(obs, tick=obs["tick"] + 25), history))
    frames *= 16
    dense = copy.deepcopy(net)
    dense.encode_cpu = dense._encode_dense
    sizes = []
    net.blocks[0].register_forward_pre_hook(lambda _, args: sizes.append(args[0].shape[:2]))
    for model in (dense, net):
        z, raw = model.encode(frames)
        valid = raw[..., :4].sum(-1).bool()
        outputs = z[valid]
        (outputs * torch.arange(16)).mean().backward()
        if model is dense:
            expected = outputs.detach()
        else:
            torch.testing.assert_close(outputs, expected, rtol=2e-5, atol=5e-6)
    assert sum(b * n * n for b, n in sizes) < len(frames) * raw.shape[1] ** 2
    for (name, p), q in zip(net.named_parameters(), dense.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad, rtol=2e-4, atol=2e-6, msg=name)


def test_minibatch_rail_projection_preserves_per_head_outputs_and_gradients():
    from minimetro_agent.policy.london_graph import RailAttention

    torch.manual_seed(559)
    for src, dst in ((48, 8), (8, 48)):
        x = torch.randn(64, 12, 4, src, requires_grad=True).transpose(1, 2)
        basis = torch.randn(4, src, dst, requires_grad=True)
        expected = x @ basis
        actual = RailAttention._project_heads(x, basis)
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-5)
        grad = torch.randn_like(actual)
        torch.testing.assert_close(
            torch.autograd.grad(actual, (x, basis), grad),
            torch.autograd.grad(expected, (x, basis), grad),
            rtol=1e-4,
            atol=1e-4,
        )


def test_rail_head_products_match_torch_for_padded_edges_and_backward(monkeypatch):
    from minimetro_agent.policy import london_graph as graph

    torch.manual_seed(826)
    layer = graph.RailAttention(32, 4)
    x = torch.randn(5, 19, 32, requires_grad=True)
    padding = torch.zeros(5, 19)
    padding[2:, -3:] = -torch.inf
    links = torch.randn(5, 19, 19, graph.RELATION_DIM, requires_grad=True)
    monkeypatch.setattr(graph, "_APPLE_SILICON", False)
    expected = layer(x, padding, links)
    monkeypatch.setattr(graph, "_APPLE_SILICON", True)
    actual = layer(x, padding, links)
    torch.testing.assert_close(actual, expected)
    inputs = (x, links, *layer.parameters())
    grad = torch.randn_like(actual)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, grad),
        torch.autograd.grad(expected, inputs, grad),
        rtol=1e-4,
        atol=1e-5,
    )


@torch.inference_mode()
def test_rollout_head_projection_preserves_broadcast_rounding_across_city_sizes():
    from minimetro_agent.policy.london_graph import RailAttention

    torch.manual_seed(203)
    for batch in (4, 8, 16):
        for n in (7, 8, 9, 10, 11, 16, 32, 33, 42):
            query = torch.randn(batch, n, 3, 4, 48)[:, :, 0].transpose(1, 2)
            values = torch.randn(batch, n, 4, 8).transpose(1, 2)
            for source, output in ((query, 8), (values, 48), (values, 13)):
                basis = torch.randn(4, source.size(-1), output)
                actual = RailAttention._project_heads(source, basis)
                assert torch.equal(actual, source @ basis)


@torch.inference_mode()
def test_small_city_head_products_preserve_masked_attention_exactly(monkeypatch):
    from minimetro_agent.policy import london_graph as graph

    torch.manual_seed(291)
    layer = graph.RailAttention(192, 4)
    for b, n in ((4, 3), (16, 7), (8, 9), (8, 10), (8, 12), (1, 13), (16, 13), (4, 15)):
        x = torch.randn(b, n, 192)
        links = torch.randn(b, n, n, graph.RELATION_DIM)
        padding = torch.zeros(b, n)
        padding[1::2, -2:] = -torch.inf
        with monkeypatch.context() as patch:
            patch.setattr(graph, "_APPLE_SILICON", False)
            reference = layer(x, padding, links)
        assert torch.equal(reference, layer(x, padding, links))
