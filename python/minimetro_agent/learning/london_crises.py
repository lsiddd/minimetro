"""Counterfactual training at public London pressure peaks."""

from dataclasses import dataclass

import numpy as np

WEEK_TICKS = 7 * 20 * 60
CRISIS_WEEKS = (6, 10)
CRITICAL_PRESSURE = 0.75
RISING_PRESSURE = 0.625


def crisis_week(f, previous_week, minimum_score=0):
    """At most one comparison per city-week, before a structural choice."""
    o = f.public
    week = 1 + o["tick"] // WEEK_TICKS
    if (
        not CRISIS_WEEKS[0] <= week <= CRISIS_WEEKS[1]
        or week == previous_week
        or o["terminal"]
        or o["score"] < minimum_score
        or f.offers
        or not f.edits_left
    ):
        return None
    for pressure, slope in zip(f.x[1 : 1 + f.ns, 27], f.x[1 : 1 + f.ns, 31]):
        if pressure >= CRITICAL_PRESSURE or (pressure >= RISING_PRESSURE and slope > 0):
            return week
    return None


def crisis_seeds(city, iteration, slot, tick, count):
    """Isolate the comparison from the episode, PPO shuffle and evaluation streams."""
    rng = np.random.default_rng([int(city), iteration, slot, tick])
    future = rng.choice(2**62, size=count, replace=False) + 4_000_000
    return future.tolist(), int(rng.integers(2**62))


@dataclass
class CrisisGroup:
    week: int
    score: int
    decisions: int
    roots: list
    values: np.ndarray
    returns: np.ndarray

    def targets(self):
        """Compare independent continuations and adjust each prefix by its critic value."""
        count = len(self.roots)
        if count < 2 or self.returns.shape != (count, 2) or self.values.shape != (count, 6, 2):
            raise ValueError("expected grouped London controls with two return horizons")
        others = (self.returns.sum(0) - self.returns) / (count - 1)
        relative = (self.returns - others)[:, None, :]
        advantage = relative - (self.values - self.values[:, :1])
        return advantage, np.broadcast_to(self.returns[:, None, :], self.values.shape)
