"""Observational learner diagnostics; no sampling or parameter mutation."""

from __future__ import annotations

import math
import statistics
from collections import defaultdict

import torch


def explained_variance(predictions, targets):
    if len(predictions) != len(targets):
        raise ValueError("predictions and targets must have equal length")
    if not targets:
        return None
    variance = statistics.pvariance(targets)
    return (
        1.0 - statistics.pvariance([y - x for x, y in zip(predictions, targets)]) / variance
        if variance > 1e-12
        else None
    )


def hierarchical_entropy(probabilities, actions):
    """Chain-rule entropies in nats for a supplied joint distribution."""
    from minimetro_agent.features.plans import family, object_key

    families: defaultdict[str, float] = defaultdict(float)
    objects: defaultdict[tuple[str, tuple[str, int]], float] = defaultdict(float)
    joint = 0.0
    for probability, action in zip(probabilities.detach().cpu().tolist(), actions):
        if probability > 0:
            joint -= probability * math.log(probability)
            kind = family(action)
            families[kind] += probability
            objects[(kind, object_key(action))] += probability
    family_entropy = -sum(p * math.log(p) for p in families.values() if p > 0)
    grouped = -sum(p * math.log(p) for p in objects.values() if p > 0)
    return {
        "family_entropy": family_entropy,
        "object_conditional_entropy": grouped - family_entropy,
        "plan_conditional_entropy": joint - grouped,
    }


def representation_health(features):
    """Measure activity and effective rank of pooled encoder features."""
    with torch.no_grad():
        values = features.detach().float()
        activity = values.abs().mean(0)
        threshold = activity.mean() * 0.01
        dormant = (activity <= threshold).float().mean()
        centered = values - values.mean(0, keepdim=True)
        singular = torch.linalg.svdvals(centered)
        total = singular.sum()
        if float(total) > 1e-12:
            mass = singular / total
            rank = float((-(mass * mass.clamp_min(1e-12).log()).sum()).exp())
        else:
            rank = 0.0
        return {
            "pooled_dormant_fraction": float(dormant),
            "representation_effective_rank": rank,
            "representation_samples": values.shape[0],
            "representation_width": values.shape[1],
        }


def parameter_norm(model):
    with torch.no_grad():
        return float(
            torch.stack([p.detach().square().sum() for p in model.parameters()]).sum().sqrt()
        )
