"""Distill the searched policy and learn both values from completed self-play."""

import numpy as np
import torch

from .london_returns import discounts, hl_gauss_loss


def return_lambda(iteration):
    return 1.0 - 0.05 * min(1.0, max(0.0, (iteration - 20) / 20))


def assign_returns(episode, lam, shaping, scale):
    """The next root bootstraps only the part of the return outside the trace."""
    if not episode or not 0 <= lam <= 1 or scale <= 0:
        raise ValueError("invalid self-play episode or return parameters")
    future = np.zeros(2)
    bootstrap = np.zeros(2)
    for offset, (_, _, result) in enumerate(reversed(episode)):
        t = result.transition
        if t is None or t.terminal != (offset == 0):
            raise ValueError("expected a single complete self-play trajectory")
        discount = discounts(t.elapsed, t.terminal)
        reward = (t.delivered + shaping * (discount * t.after - t.before)) / scale
        future = reward + discount * ((1 - lam) * bootstrap + lam * future)
        result.value_target = future
        bootstrap = result.tree.value


def search_losses(model, samples, temperature):
    frames, _, searches = zip(*samples, strict=True)
    z, raw = model.encode(frames)
    lengths = [len(result.actions) for result in searches]
    owner = torch.from_numpy(np.repeat(np.arange(len(frames)), lengths))
    actions = np.concatenate([result.actions for result in searches])
    policy = torch.as_tensor(np.concatenate([s.tree.policy for s in searches]), dtype=z.dtype)
    values = torch.as_tensor(np.stack([s.value_target for s in searches]), dtype=z.dtype)
    (logp,) = model.decide(
        [frames[i] for i in owner.tolist()],
        actions,
        behavior_temperature=temperature,
        encoded=(z, raw),
        encoded_rows=owner,
        logp_only=True,
    )
    # The root critic must also work from a public observation at planning time.
    logits = model.value(model.critic(raw, None, frames))
    return -(policy * logp).sum() / len(frames), hl_gauss_loss(logits, values)
