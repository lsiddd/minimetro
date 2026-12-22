"""Distill the searched policy and learn both values from completed self-play."""

import math

import numpy as np
import torch

from minimetro_agent.policy.london_halving import advantage_std, update_moments

from .london_metrics import search_summary
from .london_pressure import forecast_loss
from .london_returns import discounts, hl_gauss_loss


def return_lambda(iteration):
    return 1.0 - 0.05 * min(1.0, max(0.0, (iteration - 20) / 20))


def assign_returns(episode, lam, shaping, scale):
    """The next root bootstraps only the part of the return outside the trace."""
    if not episode or not 0 <= lam <= 1 or scale <= 0:
        raise ValueError("invalid self-play episode or return parameters")
    remaining = 0
    future = np.zeros(2)
    bootstrap = np.zeros(2)
    for offset, (_, _, result) in enumerate(reversed(episode)):
        t = result.transition
        if t is None or t.terminal != (offset == 0):
            raise ValueError("expected a single complete self-play trajectory")
        remaining += t.elapsed
        result.survival_target = math.log1p(remaining / 60)
        discount = discounts(t.elapsed, t.terminal)
        reward = (t.delivered + shaping * (discount * t.after - t.before)) / scale
        future = reward + discount * ((1 - lam) * bootstrap + lam * future)
        result.value_target = future
        bootstrap = result.tree.value


def search_losses(model, samples, temperature, auxiliary=None):
    frames, _, searches = zip(*samples, strict=True)
    z, raw = model.encode(frames)
    if auxiliary is not None and model.config.get("self_play"):
        peaks = {id(f): r.pressure_target for f, r in zip(frames, searches, strict=True)}
        predictions = model.pressure_head(z[:, 1 : 1 + max(f.ns for f in frames)]).squeeze(-1)
        auxiliary["pressure"] = forecast_loss(predictions, frames, peaks)
        duration = z.new_tensor([r.survival_target for r in searches])
        auxiliary["survival"] = torch.nn.functional.smooth_l1_loss(
            model.survival_head(z[:, 0]).squeeze(-1), duration
        )
    values = torch.as_tensor(np.stack([s.value_target for s in searches]), dtype=z.dtype)
    active = [i for i, s in enumerate(searches) if s.full]
    policy_loss = z.new_zeros(())
    if active:
        full = [searches[i] for i in active]
        owner = torch.from_numpy(np.repeat(active, [len(s.actions) for s in full]))
        actions = np.concatenate([s.actions for s in full])
        target = torch.as_tensor(np.concatenate([s.policy for s in full]), dtype=z.dtype)
        (logp,) = model.decide(
            [frames[i] for i in owner.tolist()],
            actions,
            behavior_temperature=temperature,
            encoded=(z, raw),
            encoded_rows=owner,
            logp_only=True,
        )
        policy_loss = -(target * logp).sum() / len(full)
    # The root critic must also work from a public observation at planning time.
    logits = model.value(model.critic(raw, None, frames))
    return policy_loss, hl_gauss_loss(logits, values)


def train_search(model, opt, episodes, config, rng, iteration, live, replay=None, average=None):
    lam = return_lambda(iteration)
    for ep in episodes:
        assign_returns(ep, lam, config.shaping, config.scale)
    fresh = [row for ep in episodes for row in ep]
    previous_std = advantage_std(getattr(model, "q_moments", (0.0, 1.0)))
    model.q_moments = update_moments(
        getattr(model, "q_moments", (0.0, 1.0)), (r.tree for _, _, r in fresh)
    )
    count = len(fresh)
    if replay is not None:
        replay.extend(iteration, episodes)
    # No old rows to mix on generation one or if this collection alone
    # exceeds the replay budget. Keep the full fresh gradient budget in either case.
    size = replay.size if replay is not None else count
    pool = replay if size > count else fresh
    available = max(count, size)
    attention = model.blocks[0].attention.in_proj_weight
    start_weight = attention.detach().clone()
    critic = list(model.critic.parameters()) + list(model.value.parameters())
    ids = {id(p) for p in critic}
    actor = [p for p in model.parameters() if id(p) not in ids]
    batches = (count + config.mini - 1) // config.mini
    gradients = None
    policy_count = 0
    totals = np.zeros(4)
    policy_total = 0.0
    for epoch in range(config.epochs):
        order = rng.choice(available, count, replace=False)
        for i, start in enumerate(range(0, count, config.mini)):
            samples = [pool[j] for j in order[start : start + config.mini]]
            full = sum(s.full for _, _, s in samples)
            policy_count += full
            aux: dict[str, torch.Tensor] = {}
            policy, value = search_losses(model, samples, config.train_temperature, aux)
            pressure = aux.get("pressure", policy.new_zeros(()))
            survival = aux.get("survival", policy.new_zeros(()))
            loss = policy + 0.45 * value + 0.15 * pressure + 0.05 * survival
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite self-play loss")
            opt.zero_grad(set_to_none=True)
            if gradients is None and policy.requires_grad:
                (policy_grad,) = torch.autograd.grad(policy, attention, retain_graph=True)
                gradients = [float(part.norm()) for part in policy_grad.chunk(3)]
            loss.backward()
            for group in (actor, critic):
                torch.nn.utils.clip_grad_norm_(group, 0.65, error_if_nonfinite=True)
            opt.step()
            if average is not None:
                average.update(model)
            policy_total += full * policy.item()
            totals += len(samples) * np.array(
                [loss.item(), value.item(), pressure.item(), survival.item()]
            )
            if live:
                live.optimizing(epoch + 1, i + 1, batches, loss.item())
    mean, vl, pl, sl = totals / (count * config.epochs)
    return dict(
        samples=count,
        replay_size=size,
        replay_bytes=replay.nbytes if replay is not None else 0,
        replay_mean_age=(
            sum((iteration - k) * len(ep) for k, ep in replay.episodes) / size
            if replay is not None and size
            else 0
        ),
        main_samples=count,
        branch_samples=0,
        epochs=config.epochs,
        loss=mean,
        search_roots=count,
        q_std=previous_std,
        **search_summary(fresh),
        full_roots=sum(s.full for _, _, s in fresh),
        policy_samples=policy_count,
        value_lambda=lam,
        next_q_std=advantage_std(model.q_moments),
        approx_kl=[],
        search_policy_loss=policy_total / max(1, policy_count),
        search_value_loss=vl,
        pressure_loss=pl,
        survival_loss=sl,
        policy_gradient_qkv=gradients or [],
        attention_weight_change=float((attention.detach() - start_weight).norm()),
        search_simulations=sum(int(r.tree.visits.sum()) for _, _, r in fresh),
        search_decisions=sum(r.decisions for _, _, r in fresh),
        search_simulated_ticks=sum(r.simulated_ticks for _, _, r in fresh),
    )
