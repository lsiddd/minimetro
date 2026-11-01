"""Budget invariants independent of policy, action duration and game survival."""
import random

import pytest

from minimetro_agent.runtime.budget import collection_limits


def test_nominal_collection_and_episode_limit_are_preserved():
    assert collection_limits(workers=16, episode_horizon=36000) == (16, 36000)
    assert collection_limits(workers=16, episode_horizon=36000, remaining_episodes=3) == (3, 36000)
    for keyword in ("remaining_ticks", "remaining_episodes"):
        assert collection_limits(workers=16, episode_horizon=36000, **{keyword: 0}) == (0, 0)


def test_partial_budget_keeps_long_episodes_and_one_final_prefix():
    assert collection_limits(workers=16, episode_horizon=36000, remaining_ticks=90000) == (2, 36000)
    assert collection_limits(workers=16, episode_horizon=36000, remaining_ticks=1000) == (1, 1000)
    assert collection_limits(workers=16, episode_horizon=36000, remaining_ticks=1) == (1, 1)


def test_random_natural_terminations_reconcile_to_an_exact_tick_budget():
    rng = random.Random(72319)
    for budget in (1, 59, 239, 240, 1000, 72001, 115200):
        consumed = 0
        while consumed < budget:
            remaining = budget - consumed
            size, cap = collection_limits(workers=16, episode_horizon=36000, remaining_ticks=remaining)
            assert 1 <= size <= 16 and 1 <= cap <= 36000
            assert size * cap <= remaining
            assert cap == 36000 or size == 1
            # The simulator may terminate each slot before its requested cap.
            consumed += sum(rng.randint(1, cap) for _ in range(size))
        assert consumed == budget


@pytest.mark.parametrize("name,value", [("workers", 0), ("episode_horizon", -1),
                                       ("remaining_ticks", -1), ("remaining_ticks", True),
                                       ("remaining_episodes", 1.5)])
def test_invalid_budgets_fail_before_collection(name, value):
    args = {"workers": 16, "episode_horizon": 36000, name: value}
    with pytest.raises(ValueError, match=name):
        collection_limits(**args)
