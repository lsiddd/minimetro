from contextlib import closing

import pytest
import torch
from minimetro_agent.engine.native import native_module
from minimetro_agent.policy.london_attention import frame
from minimetro_agent.policy.london_control_actions import control_catalog
from minimetro_agent.policy.london_controls import LondonControlAttention


def initial():
    with closing(native_module().SimBatch([6_501_241], 1)) as batch:
        return batch.observe_objects(controls=True)[0]


def test_shared_encoding_preserves_distillation_probabilities_and_gradients(monkeypatch):
    torch.manual_seed(178)
    model = LondonControlAttention(16, 4, 1, legality=True)
    f = frame(initial(), model.new_history())
    actions = control_catalog(f, True).copy()
    frames = [f] * len(actions)
    expected = model.decide(frames, actions)[1]
    probe = model.blocks[0].attention.in_proj_weight
    target = torch.softmax(torch.arange(len(actions), dtype=torch.float), 0)
    grad = torch.autograd.grad(expected @ target, probe)[0]

    encoded = tuple(x.expand(len(actions), -1, -1) for x in model.encode([f]))
    monkeypatch.setattr(model, "encode", lambda *_: pytest.fail("repeated the root encoder"))
    actual = model.decide(frames, actions, encoded=encoded)[1]
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual @ target, probe)[0], grad)
    assert grad.norm().item() > 0
    with pytest.raises(ValueError, match="replayed control"):
        model.decide([f], encoded=encoded)
    with pytest.raises(ValueError, match="replayed control"):
        model.decide([f], actions[:1], encoded=encoded)
