"""Training targets derived from the public future of the actor's own trajectory."""

import numpy as np
import torch
from torch.nn import functional as F


def future_peak_pressures(frames, terminal, horizon=2400, lead=300):
    if not 0 < lead <= horizon or not frames:
        raise ValueError("the forecast requires a nonempty episode and a positive lead and horizon")
    states = [*frames, terminal]
    times = np.asarray([f.public["tick"] for f in states])
    if (np.diff(times) < 0).any():
        raise ValueError("forecast needs chronological states")
    ids = sorted({s["id"] for f in states for s in f.public["stations"]})
    index = {v: k for k, v in enumerate(ids)}
    pressure = np.zeros((len(states), len(ids)), np.float32)
    local = []
    for i, f in enumerate(states):
        ix = [index[s["id"]] for s in f.public["stations"]]
        local.append(ix)
        pressure[i, ix] = [s["pressure"] for s in f.public["stations"]]
    targets = {}
    for i, f in enumerate(frames):
        lo = min(int(np.searchsorted(times, times[i] + lead)), len(states) - 1)
        hi = min(
            len(states), max(lo + 1, int(np.searchsorted(times, times[i] + horizon, side="right")))
        )
        targets[id(f)] = pressure[lo:hi].max(0)[local[i]]
    return targets


def forecast_loss(logits, frames, targets):
    # We give all cities equal weight even though later cities have more stations.
    # The actor never receives targets. IDs in the label builder only join the
    # same publicly visible station across observations.
    widths = [f.ns for f in frames]
    y = torch.zeros_like(logits)
    for i, f in enumerate(frames):
        y[i, : f.ns] = torch.from_numpy(targets[id(f)])
    mask = torch.arange(logits.shape[1])[None] < torch.tensor(widths)[:, None]
    weight = (1 + 3 * y) * mask
    losses = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    return ((losses * weight).sum(1) / weight.sum(1).clamp_min(1)).mean()
