"""Discount and trace decay in simulated time, shared by both service horizons."""

from dataclasses import dataclass

import numpy as np
import torch

from minimetro_agent.policy.london_controls import VALUE_BINS

HALF_LIVES = (90, 600)
HALF_LIFE_TICKS = 60 * np.asarray(HALF_LIVES)
# Preserve the trace decay of the original policy per 65 simulated ticks.
TRACE_TICKS = 65


@dataclass
class ControlSample:
    logp: float
    physics: np.ndarray


def discounts(ticks, terminal):
    return np.zeros(2) if terminal else np.exp2(-ticks / HALF_LIFE_TICKS)


def episode_gae(episode, lam):
    next_value = advantage = 0.0
    reverse = []
    for f, action, logp, value, reward, discount, *elapsed in reversed(episode):
        # The old fixed-interval archive has no elapsed field.
        decay = lam ** (elapsed[0] / TRACE_TICKS) if elapsed else lam
        delta = reward + discount * next_value - value
        advantage = delta + discount * decay * advantage
        reverse.append((f, action, logp, advantage, advantage + value))
        next_value = value
    return reversed(reverse)


def short_weight(iteration, iterations):
    progress = (iteration - 1) / max(1, iterations - 1)
    return 0.7 + (0.15 - 0.7) * min(1.0, max(0.0, progress))


def mix_advantages(advantages, alpha):
    a = torch.as_tensor(np.asarray(advantages), dtype=torch.float32)
    normalized = (a - a.mean(0)) / a.std(0, unbiased=False).clamp_min(1e-5)
    if alpha is None:
        return normalized
    return alpha * normalized[:, 0] + (1 - alpha) * normalized[:, 1]


# Symlog centers span roughly +/- 2,980 units of scaled reward.
LIMIT = 8.0
BIN_WIDTH = 2 * LIMIT / (VALUE_BINS - 1)
CENTERS = torch.linspace(-LIMIT, LIMIT, VALUE_BINS)
EDGES = torch.linspace(-LIMIT - BIN_WIDTH / 2, LIMIT + BIN_WIDTH / 2, VALUE_BINS + 1)


def value_estimates(logits):
    """Return both baselines in reward units before computing GAE."""
    mean = (logits.softmax(-1) * CENTERS.to(logits)).sum(-1)
    return mean.sign() * mean.abs().expm1()


def hl_gauss_targets(target):
    y = (target.sign() * target.abs().log1p()).clamp(-LIMIT, LIMIT)
    sigma = 0.75 * BIN_WIDTH
    cdf = torch.special.ndtr((EDGES.to(y) - y.unsqueeze(-1)) / sigma)
    mass = cdf.diff(dim=-1)
    return mass / mass.sum(-1, keepdim=True)


def hl_gauss_loss(logits, target):
    """Gaussian mass integrated over each bin, normalized on the finite support."""
    return -(hl_gauss_targets(target) * logits.log_softmax(-1)).sum(-1).mean()
