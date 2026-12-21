from types import SimpleNamespace

import numpy as np
import pytest
from minimetro_agent.learning.london_crises import WEEK_TICKS, crisis_seeds, crisis_week


def city(week=6, pressure=0.75, slope=0.0):
    x = np.zeros((4, 52), np.float32)
    x[2, 27], x[2, 31] = pressure, slope
    return SimpleNamespace(
        public={"tick": (week - 1) * WEEK_TICKS, "terminal": False, "score": 800},
        x=x,
        ns=2,
        edits_left=4,
        offers=[],
    )


@pytest.mark.parametrize("week", [5, 6, 10, 11])
def test_crisis_weeks_and_paused_edits(week):
    f = city(week)
    assert crisis_week(f, None) == (week if 6 <= week <= 10 else None)
    assert crisis_week(f, week) is None
    assert crisis_week(f, None, 801) is None
    f.offers = [0, 1]
    assert crisis_week(f, None) is None
    f.offers = []
    f.edits_left = 0
    assert crisis_week(f, None) is None


def test_only_visible_station_pressure_can_trigger_a_crisis():
    f = city(pressure=0.625, slope=-0.01)
    f.x[0, 27] = f.x[3, 27] = 1
    assert crisis_week(f, None) is None
    f.x[2, 31] = 0.01
    assert crisis_week(f, None) == 6
    f.public["terminal"] = True
    assert crisis_week(f, None) is None


def test_crisis_randomness_is_reproducible_and_independent_of_slot_and_update():
    def seeds(slot=2, update=51):
        return crisis_seeds(8_731_638, update, slot, WEEK_TICKS * 6, 8)

    future, policy = seeds()
    assert len(set(future)) == 8 and min(future) >= 4_000_000
    assert (future, policy) == seeds()
    for other, stream in (seeds(slot=1), seeds(update=52)):
        assert set(future).isdisjoint(other)
        assert policy != stream


def test_leave_one_out_compares_futures_before_conditioning_each_operand():
    from minimetro_agent.learning.london_crises import CrisisGroup

    values = np.zeros((3, 6, 2))
    values[:, 0] = [1, 2]
    values[:, 1] = [3, 1]
    returns = np.array([[4, 6], [2, 4], [0, 20]])
    group = CrisisGroup(6, 800, 72, [None] * 3, values, returns)
    advantages, targets = group.targets()
    np.testing.assert_allclose(advantages[:, 0], [[3, -6], [0, -9], [-3, 15]])
    np.testing.assert_allclose(advantages[0, 1], [1, -5])
    np.testing.assert_array_equal(targets, returns[:, None].repeat(6, axis=1))
    group.returns[0] += 6
    shifted, _ = group.targets()
    np.testing.assert_array_equal(shifted[0] - advantages[0], np.full((6, 2), 6))
