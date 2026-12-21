import numpy as np
import pytest
import torch
from minimetro_agent.learning.london_returns import (
    ControlSample,
    active_mean,
    control_gae,
    discounts,
    episode_gae,
    mix_advantages,
    mix_control_advantages,
    short_weight,
)


def test_two_physical_half_lives_and_no_discount_during_pause():
    np.testing.assert_equal(discounts(0, False), [1, 1])
    assert discounts(90 * 60, False)[0] == pytest.approx(0.5)
    assert discounts(600 * 60, False)[1] == pytest.approx(0.5)
    np.testing.assert_allclose(discounts(25, False) * discounts(75, False), discounts(100, False))
    np.testing.assert_equal(discounts(0, True), [0, 0])


def test_potential_cancels_at_both_horizons_and_pauses_preserve_credit():
    episode = []
    for k, (ticks, before, after) in enumerate([(0, 2, 5), (0, 5, 4), (5400, 4, 8), (25, 8, 0)]):
        d = discounts(ticks, k == 3)
        reward = float(k == 3) * 10 + d * after - before
        episode.append((k, None, 0, np.zeros(2), reward, d, ticks))
    returns = list(episode_gae(episode, 1.0))
    for row, phi in zip(returns, (2, 5, 4, 8)):
        expected = discounts(5400, False) * 10 if row[0] < 3 else 10
        np.testing.assert_allclose(row[-1] + phi, expected)
    paused = list(episode_gae(episode, 0.9))
    np.testing.assert_allclose(paused[0][-1] + 2, paused[2][-1] + 4)


def test_ppo_normalizes_each_horizon_before_mixing():
    assert short_weight(1, 20) == 0.7
    assert short_weight(20, 20) == pytest.approx(0.15)
    a = mix_advantages([[1, 500], [2, 100]], 0.7)
    torch.testing.assert_close(a, torch.tensor([-0.4, 0.4]))


def test_hl_gauss_smooths_signed_returns_and_trains_both_heads():
    from minimetro_agent.learning.london_returns import (
        hl_gauss_loss,
        hl_gauss_targets,
        value_estimates,
    )
    from minimetro_agent.policy.london_controls import LondonControlAttention

    y = torch.tensor([[-1e8, 1e8], [0.0, 1.0], [-5.0, 50.0]])
    dist = hl_gauss_targets(y)
    assert dist.shape == (3, 2, 101) and (dist >= 0).all()
    torch.testing.assert_close(dist.sum(-1), torch.ones_like(y))
    assert dist[0].argmax(-1).tolist() == [0, 100]
    assert dist[1, 0, 49:52].min() > 0
    torch.testing.assert_close(value_estimates(dist[1:].log()), y[1:], atol=1e-4, rtol=1e-5)
    model = LondonControlAttention(16, 4, 1)
    logits = model.value(torch.randn(3, 16))
    assert logits.shape == dist.shape
    hl_gauss_loss(logits, y).backward()
    grad = model.value[2].weight.grad.reshape(2, -1)
    assert grad.isfinite().all() and (grad.norm(dim=1) > 0).all()


def test_conditional_gae_uses_physical_discount_once_and_skips_forced_choices():
    sample = ControlSample(
        np.zeros(6), np.zeros((1, 48)), np.array([True, False, True, False, False, False])
    )
    v = np.full((6, 2), 50.0)
    v[0] = 1
    v[2] = 4
    steps = [
        (None, None, sample, v, 2.0, discounts(5400, False), 5400),
        (None, None, sample, v, 10.0, discounts(0, True), 0),
    ]
    first, last = control_gae(steps, 1.0)
    np.testing.assert_allclose(last[-1], 10.0)
    np.testing.assert_allclose(first[-1][:, 0], 7.0)
    np.testing.assert_allclose(first[-1][:, 1], 2.0 + 10.0 * discounts(5400, False)[1])
    _, last = control_gae(steps, 0.0)
    np.testing.assert_allclose(last[-2][0], 3.0)
    np.testing.assert_allclose(last[-2][2], 6.0)


def test_token_normalization_masks_forced_operands_and_weights_each_decision_equally():
    mask = torch.tensor([[True, False, True], [True, False, False], [False, False, False]])
    advantages = np.array(
        [[[1, 1], [12, 12], [3, 3]], [[3, 3], [4, 4], [99, 99]], [[1, 1], [1, 1], [1, 1]]]
    )
    aa = mix_control_advantages(advantages, mask, 0.7)
    torch.testing.assert_close(
        aa, torch.tensor([[-1.0, 0.0, 3.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    )
    weights = torch.tensor(
        [[1.0, 200.0, 3.0], [6.0, 0.0, 0.0], [0.0, 0.0, 0.0]], requires_grad=True
    )
    mean = active_mean(weights, mask)
    assert float(mean.detach()) == 4.0
    mean.backward()
    assert not weights.grad[~mask].count_nonzero()
