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
            result.value_target = np.array([1.2, 3.7])
            samples.append((f, result.action, result))
            with torch.no_grad():
                _, lp, logits, _ = model.decide(
                    [f] * len(result.actions), result.actions, behavior_temperature=0.8
                )
                expected.append(
                    (
                        -(torch.tensor(result.tree.policy) * lp).sum(),
                        hl_gauss_loss(logits[0], torch.tensor(result.value_target)),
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


def test_real_returns_use_next_root_only_after_monte_carlo_warmup():
    from types import SimpleNamespace

    from minimetro_agent.learning.london_distillation import assign_returns, return_lambda
    from minimetro_agent.policy.london_search import Transition
    from minimetro_agent.policy.london_values import discounts

    def record(v, t):
        return (None, None, SimpleNamespace(tree=SimpleNamespace(value=np.array(v)), transition=t))

    episode = [
        record([99, 99], Transition(1, 75, 0.4, 0.7, False, True)),
        record([3, 7], Transition(5, 25, 0.7, 0, True, True)),
    ]
    d = discounts(75, False)
    assign_returns(episode, return_lambda(20), 1, 5)
    np.testing.assert_allclose(episode[0][2].value_target, (0.6 + 5 * d) / 5)
    assign_returns(episode, return_lambda(40), 1, 5)
    np.testing.assert_allclose(
        episode[0][2].value_target,
        (0.6 + 0.7 * d) / 5 + d * (0.05 * np.array([3, 7]) + 0.95 * 4.3 / 5),
    )
    np.testing.assert_allclose(
        [s.survival_target for _, _, s in episode], np.log1p(np.array([100, 25]) / 60)
    )
    assert return_lambda(200) == 0.95
