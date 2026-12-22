"""Self-play learning rate and frozen collection weights."""

import math
from contextlib import contextmanager

import torch


def learning_rate_factor(iteration, completed, target, *, decisions=False):
    if decisions:
        fraction = completed / target
        if fraction < 0.05:
            return min(1, 0.2 + 16 * fraction)
        return 0.1 + 0.45 * (1 + math.cos(math.pi * (fraction - 0.05) / 0.95))
    warmup = min(5, max(1, target // 10))
    if iteration <= warmup:
        return iteration / warmup
    progress = min(1, (completed + 1 - warmup) / max(1, target - warmup))
    return 0.1 + 0.45 * (1 + math.cos(math.pi * max(0, progress)))


class Average:
    def __init__(self, model, state=None):
        self.steps = state["steps"] if state else 0
        self.weights = state["weights"] if state else self._copy(model)

    @staticmethod
    def _copy(model):
        return {name: p.detach().clone() for name, p in model.named_parameters()}

    def state_dict(self):
        return dict(steps=self.steps, weights=self.weights)

    @torch.no_grad()
    def update(self, model):
        self.steps += 1
        torch._foreach_lerp_(
            [self.weights[k] for k, _ in model.named_parameters()],
            list(model.parameters()),
            max(1 / self.steps, 0.005),
        )

    @contextmanager
    def apply(self, model):
        online = self._copy(model)
        try:
            model.load_state_dict(self.weights, strict=False)
            yield
        finally:
            model.load_state_dict(online, strict=False)
