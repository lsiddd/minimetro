"""Multi-sample, on-policy advantages from exact training-state checkpoints."""

import copy

import numpy as np
import torch

from minimetro_agent.policy.london_attention import frame, potential, to_plan


@torch.no_grad()
def branch_advantages(net, batch, indices, obs, histories, root_frames, c, rng_seed):
    """Compare independently sampled first actions with common continuation randomness."""
    token = batch.checkpoint()
    outcomes = []
    actions = []
    logs = []
    try:
        with torch.random.fork_rng(devices=[]):
            for branch in range(c.branches):
                if branch:
                    batch.restore_objects(token)
                H = {i: copy.deepcopy(histories[i]) for i in indices}
                state = {i: obs[i] for i in indices}
                fs = {i: f for i, f in zip(indices, root_frames)}
                live = list(indices)
                discount = dict.fromkeys(indices, 1.0)
                total = dict.fromkeys(indices, 0.0)
                for step in range(c.branch_depth):
                    if not live:
                        break
                    torch.manual_seed(
                        (rng_seed + (branch + 1 if step == 0 else step * 65537)) % (2**63)
                    )
                    a, lp, _, _ = net.decide([fs[i] for i in live])
                    a = a.tolist()
                    if step == 0:
                        actions.append(a)
                        logs.append(lp.tolist())
                    plans = [to_plan(state[i], act) for i, act in zip(live, a)]
                    rows = batch.step_active(live, plans, [c.interval] * len(live))
                    assert rows["indices"] == live
                    keep = []
                    for j, i in enumerate(live):
                        s = state[i]
                        n = rows["observations"][j]
                        ok = rows["outcomes"][j]["accepted"]
                        assert (
                            n["score"] - s["score"] == rows["rewards"][j]
                            and not rows["truncated"][j]
                        )
                        H[i].observe(s["tick"], plans[j], ok)
                        nf = frame(n, H[i])
                        end = n["terminal"]
                        gamma = 0.0 if end else c.gamma ** (rows["executed_ticks"][j] / c.interval)
                        r = (
                            rows["rewards"][j]
                            + c.shaping * (gamma * potential(nf) - potential(fs[i]))
                        ) / c.scale
                        total[i] += discount[i] * r
                        discount[i] *= gamma
                        if not end:
                            keep.append(i)
                        fs[i] = nf
                        state[i] = n
                    live = keep
                if live:
                    z, _ = net.encode([fs[i] for i in live])
                    v = net.value(z[:, 0]).squeeze(-1).tolist()
                    for i, vi in zip(live, v):
                        total[i] += discount[i] * vi
                outcomes.append([total[i] for i in indices])
    finally:
        restored = batch.restore_objects(token)
        batch.release(token)
        if any(restored[i] != obs[i] for i in indices):
            raise RuntimeError("training restore changed a public root")
    y = np.asarray(outcomes)
    mean = y.mean(axis=0)
    adv = (y - mean) * c.branches / (c.branches - 1)
    return [
        (f, actions[b][j], logs[b][j], float(adv[b, j]), float(mean[j]))
        for b in range(c.branches)
        for j, f in enumerate(root_frames)
    ]
