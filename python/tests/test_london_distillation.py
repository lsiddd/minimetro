from contextlib import closing

import numpy as np
import torch
from minimetro_agent.engine.native import native_module
from minimetro_agent.learning.london_distillation import search_losses
from minimetro_agent.learning.london_returns import hl_gauss_loss
from minimetro_agent.policy.london_attention import frame
from minimetro_agent.policy.london_controls import LondonControlAttention
from minimetro_agent.policy.london_search import SearchConfig, search_control


def test_public_distillation_reuses_one_encoding_and_supervises_both_heads():
    torch.manual_seed(61)
    model = LondonControlAttention(16, 4, 1, True)
    samples = []
    expected = []
    with closing(native_module().SimBatch([71, 73])) as batch:
        for i, city in enumerate(batch.observe_objects(controls=True)):
            history = model.new_history()
            f = frame(city, history)
            if i:
                f.edits_left = 0
            result = search_control(
                model,
                f,
                history,
                np.random.default_rng(61),
                SearchConfig(simulations=16),
                temperature=0.8,
            )
            samples.append((f, result.action, result))
            with torch.no_grad():
                _, lp, logits, _ = model.decide(
                    [f] * len(result.actions), result.actions, behavior_temperature=0.8
                )
                expected.append(
                    (
                        -(torch.tensor(result.tree.policy) * lp).sum(),
                        hl_gauss_loss(logits[0], torch.tensor(result.tree.value)),
                    )
                )
    assert [len(s.actions) for _, _, s in samples] == [16, 3]
    calls = []
    hook = model.blocks[0].register_forward_hook(lambda m, x, y: calls.append(len(y)))
    policy, value = search_losses(model, samples, 0.8)
    hook.remove()
    assert calls == [2]
    for result, target in zip((policy, value), zip(*expected), strict=True):
        torch.testing.assert_close(result, torch.stack(target).mean().float(), rtol=1e-5, atol=1e-5)
    (policy + value).backward()
    for tensor in (
        model.blocks[0].attention.in_proj_weight,
        model.family.weight,
        model.critic.public[0].weight,
    ):
        assert tensor.grad is not None and tensor.grad.norm() > 0
    assert model.critic.physical[0].weight.grad is None
    assert (model.value[2].weight.grad.view(2, -1).norm(dim=1) > 0).all()
