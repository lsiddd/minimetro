"""Distill search probabilities and both backed-up returns into the existing control model."""

import numpy as np
import torch

from .london_returns import hl_gauss_loss


def search_losses(model, samples, temperature):
    frames, _, searches = zip(*samples, strict=True)
    z, raw = model.encode(frames)
    lengths = [len(result.actions) for result in searches]
    owner = torch.from_numpy(np.repeat(np.arange(len(frames)), lengths))
    actions = np.concatenate([result.actions for result in searches])
    policy = torch.as_tensor(np.concatenate([s.tree.policy for s in searches]), dtype=z.dtype)
    values = torch.as_tensor(np.stack([s.tree.value for s in searches]), dtype=z.dtype)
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
