import numpy as np
import pytest
import torch

from minimetro_agent.learning.london_returns import (
    discounts,
    episode_gae,
    mix_advantages,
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
