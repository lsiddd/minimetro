"""Allocate London planning simulations across sampled compound controls."""

from dataclasses import dataclass

import numpy as np

# Quadrature in log time for an exponential clock of rate one.
_TIMES = np.exp(np.arange(-24, 5, 0.25))
_DENSITY = _TIMES * np.exp(-_TIMES)


@dataclass(frozen=True)
class HalvingResult:
    selected: int
    policy: np.ndarray
    value: np.ndarray
    visits: np.ndarray
    q: np.ndarray
    baseline: np.ndarray
    improvement: np.ndarray
    prior: np.ndarray


def q_improvement(q, visits, short_weight=0.5, *, baseline=None, q_std=1.0):
    mixed = short_weight * q[:, 0] + (1 - short_weight) * q[:, 1]
    if np.ptp(mixed) == 0:
        return np.zeros_like(mixed)
    total = mixed @ visits
    n = visits.sum()
    if baseline is not None:
        total += short_weight * baseline[0] + (1 - short_weight) * baseline[1]
        n += 1
    center = total / max(1, n)
    return 1.25 * (visits / (visits + 3.0)) * (mixed - center) / max(0.1, q_std)


def advantage_std(moments):
    mean, second = moments
    return max(0.1, max(0.0, second - mean * mean) ** 0.5)


def update_moments(moments, trees):
    # Fold a whole generation at once, independent of actor completion order.
    deviations = []
    for tree in trees:
        q = tree.q.mean(axis=1)
        center = (q @ tree.visits + tree.baseline.mean()) / (1 + tree.visits.sum())
        deviations.append(q - center)
    samples = np.concatenate(deviations)
    mean, second = moments
    return (
        float(0.9 * mean + 0.1 * samples.mean()),
        float(0.9 * second + 0.1 * np.square(samples).mean()),
    )


def sample_log_prior(logp):
    """Log weights for being drawn first, conditional on the unordered Gumbel top-k."""
    p = np.exp(logp)
    outside = 1 - p.sum()
    if outside <= 1e-7 or len(p) == 1:
        return logp
    # Given first draw i, every other sampled clock must beat the first outside
    # clock T. Integrate p_i * product_{j != i}(1 - exp(-p_j T)) over T.
    # Divide by product(p) to keep extremely rare samples representable.
    t = _TIMES[:, None] / outside
    factors = np.broadcast_to(t, (len(t), len(p))).copy()
    np.divide(-np.expm1(-t * p), p, out=factors, where=p > 0)
    weights = (_DENSITY * factors.prod(axis=1)) @ (1 / factors)
    return np.log(weights)


def stratified_log_prior(logp, advance):
    if advance is None or not np.any(advance) or np.all(advance):
        return sample_log_prior(logp)
    prior = logp.copy()
    wait_mass = np.logaddexp.reduce(logp[advance])
    # log(1 - exp(x)) stays accurate even with a dominant advance family.
    other_mass = np.log(max(-np.expm1(wait_mass), np.finfo(float).tiny))
    conditional = sample_log_prior(np.minimum(0.0, logp[~advance] - other_mass))
    prior[~advance] = other_mass + conditional - np.logaddexp.reduce(conditional)
    return prior


def sequential_halving(
    logp,
    gumbel_scores,
    budget,
    evaluate,
    *,
    short_weight=0.5,
    advance=None,
    baseline=None,
    q_std=1.0,
):
    """Rank by the original perturbed log probabilities plus two-horizon rollout values."""
    logp = np.asarray(logp, dtype=np.float64)
    scores = np.asarray(gumbel_scores, dtype=np.float64)
    n = logp.size
    if (
        logp.ndim != 1
        or not 1 <= n <= 16
        or scores.shape != logp.shape
        or not np.isfinite(logp).all()
        or (logp > 1e-6).any()
        or not np.isfinite(scores).all()
    ):
        raise ValueError("expected scores for 1..16 sampled London controls")
    if type(budget) is not int or not n <= budget <= 32:
        raise ValueError("expected at least one simulation per candidate and at most 32")
    if not 0 <= short_weight <= 1:
        raise ValueError("expected a short-horizon weight in [0, 1]")

    active = np.arange(n)
    visits = np.zeros(n, dtype=np.int64)
    totals = np.zeros((n, 2))
    remaining = budget
    while True:
        size = len(active)
        rounds = max(1, (size - 1).bit_length())
        per_action = max(1, remaining // (rounds * size))
        # Cycle over the survivors. The last two share all remaining simulations.
        count = remaining if size <= 2 else min(remaining, size * per_action)
        indices = np.resize(active, count)
        returns = np.asarray(evaluate(indices), dtype=np.float64)
        if returns.shape != (count, 2) or not np.isfinite(returns).all():
            raise ValueError("expected two finite returns per simulation")
        np.add.at(totals, indices, returns)
        np.add.at(visits, indices, 1)
        remaining -= count

        q = totals / visits[:, None]
        improvement = q_improvement(q, visits, short_weight, baseline=baseline, q_std=q_std)
        ranking = np.argsort(-(scores + improvement)[active], kind="stable")
        active = active[ranking[: (size + 1) // 2]]
        if remaining == 0:
            break

    prior = stratified_log_prior(logp, advance)
    target = prior + improvement
    policy = np.exp(target - target.max())
    policy /= policy.sum()
    return HalvingResult(
        int(active[0]),
        policy,
        policy @ q,
        visits,
        q,
        baseline if baseline is not None else np.zeros(2),
        improvement,
        np.exp(prior - np.logaddexp.reduce(prior)),
    )
