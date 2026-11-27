"""Allocate real environment ticks without shortening most training episodes."""

from __future__ import annotations


def validate_episode_horizon(decision_ticks: int, max_ticks: int) -> None:
    for name, value in (("decision_ticks", decision_ticks), ("max_ticks", max_ticks)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")


def collection_limits(*, workers, episode_horizon, remaining_ticks=None, remaining_episodes=None):
    """Return (environment slots, per-slot cap), within a pre-action budget.

    Prefer complete nominal horizons and reduce the batch width as the budget
    shrinks. Only the final single-slot collection may need a shorter horizon.
    This avoids turning a small remainder into many censored micro-episodes.
    Actual consumption can be smaller when an episode terminates naturally;
    callers must subtract observed ticks and request another allocation.

    These caps bound collection only. Planning simulations and validation need
    their own ledgers. Option-safe learning cutoffs must use the returned cap.
    """
    for name, value in (("workers", workers), ("episode_horizon", episode_horizon)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    for name, value in (
        ("remaining_ticks", remaining_ticks),
        ("remaining_episodes", remaining_episodes),
    ):
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError(f"{name} must be a nonnegative integer or None")
    if remaining_ticks == 0 or remaining_episodes == 0:
        return 0, 0
    slots = workers
    if remaining_episodes is not None:
        slots = min(slots, remaining_episodes)
    if remaining_ticks is None:
        return slots, episode_horizon
    slots = min(slots, max(1, remaining_ticks // episode_horizon))
    return slots, min(episode_horizon, remaining_ticks // slots)
