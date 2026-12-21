"""Discount and trace decay in simulated time, shared by both service horizons."""

import numpy as np
import torch

HALF_LIVES = (90, 600)
HALF_LIFE_TICKS = 60 * np.asarray(HALF_LIVES)
# Preserve the trace decay of the original policy per 65 simulated ticks.
TRACE_TICKS = 65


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
