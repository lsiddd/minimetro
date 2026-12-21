"""Simulated time and critic support shared by London self-play and public planning."""

import numpy as np
import torch

VALUE_BINS = 101
HALF_LIVES = (90, 600)
HALF_LIFE_TICKS = 60 * np.asarray(HALF_LIVES)
# Symlog centers span roughly +/- 2,980 units of scaled reward.
LIMIT = 8.0
BIN_WIDTH = 2 * LIMIT / (VALUE_BINS - 1)
CENTERS = torch.linspace(-LIMIT, LIMIT, VALUE_BINS)
EDGES = torch.linspace(-LIMIT - BIN_WIDTH / 2, LIMIT + BIN_WIDTH / 2, VALUE_BINS + 1)


def value_estimates(logits):
    """Return both baselines in reward units before computing GAE."""
    mean = (logits.softmax(-1) * CENTERS.to(logits)).sum(-1)
    return mean.sign() * mean.abs().expm1()


def discounts(ticks, terminal):
    return np.zeros(2) if terminal else np.exp2(-ticks / HALF_LIFE_TICKS)
