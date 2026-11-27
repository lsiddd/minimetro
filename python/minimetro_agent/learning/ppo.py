"""Recurrent PPO on a frozen collection batch, with score-unit value targets.

References: https://arxiv.org/abs/1707.06347 (PPO),
https://arxiv.org/abs/1506.02438 (generalized advantage estimation).
"""

from __future__ import annotations

import math
import statistics

import torch
from torch.nn import functional as F

from .recurrent import recurrent_workspace, selected_sequence_scores, sequence_scores


def transition_reward(item, config):
    segments = item.get("reward_segments")
    if not segments:
        return item["reward"]
    return sum(
        config.gamma ** (part["offset_ticks"] / config.decision_ticks) * part["reward"]
        for part in segments
    )


def advantage_targets(
    rewards, values, *, terminal, bootstrap_value, gamma=1.0, gae_lambda=0.97, durations=None
):
    """Compute frozen GAE advantages and MC critic targets, never across games."""
    if len(rewards) != len(values):
        raise ValueError("provide one frozen value per reward")
    if not terminal and bootstrap_value is None:
        return None
    tail = 0.0 if terminal else float(bootstrap_value)
    if not all(math.isfinite(float(value)) for value in [*rewards, *values, tail]):
        raise ValueError("rewards, values and bootstrap_value must be finite")
    durations = [1.0] * len(rewards) if durations is None else durations
    if len(durations) != len(rewards) or any(not math.isfinite(x) or x < 0 for x in durations):
        raise ValueError("durations must be nonnegative finite values, one per transition")
    advantages, returns = [], []
    advantage, running, following = 0.0, tail, tail
    for reward, value, duration in reversed(list(zip(rewards, values, durations))):
        discount = gamma**duration
        delta = reward + discount * following - value
        advantage = delta + discount * gae_lambda**duration * advantage
        running = reward + discount * running
        advantages.append(advantage)
        returns.append(running)
        following = value
    return list(reversed(advantages)), list(reversed(returns))


def clipped_policy_loss(log_probability, old_log_probability, advantages, clip_ratio):
    log_ratio = log_probability - old_log_probability
    ratio = log_ratio.exp()
    loss = -torch.minimum(
        ratio * advantages, ratio.clamp(1 - clip_ratio, 1 + clip_ratio) * advantages
    ).mean()
    with torch.no_grad():
        kl = ((ratio - 1) - log_ratio).mean()
        clipped = ((ratio - 1).abs() > clip_ratio).float().mean()
    return loss, kl, clipped


def exploration_entropy(probabilities, prior):
    """Explore relative to the grammar prior without rewarding catalog size.

    Joint Shannon entropy favors operation families with more concrete plans,
    even when the hierarchical policy gives families equal initial probability.
    Relative entropy has its maximum at that balanced proposal distribution.
    """
    log_probabilities = probabilities.clamp_min(1e-12).log()
    entropy = -(probabilities * log_probabilities).sum()
    bonus = -(probabilities * (log_probabilities - prior.clamp_min(1e-12).log())).sum()
    return entropy, bonus


def update_return_scale(model, optimizer, targets):
    """Normalize critic losses without changing any predicted score-unit value."""
    old = float(model.return_scale)
    rms = max(10.0, statistics.fmean(value * value for value in targets) ** 0.5)
    new = 0.95 * old + 0.05 * rms
    factor = old / new
    with torch.no_grad():
        for parameter in model.value_head[-1].parameters():
            parameter.mul_(factor)
            state = optimizer.state.get(parameter, {})
            for key in ("exp_avg", "momentum_buffer"):
                if key in state:
                    state[key].mul_(factor)
            for key in ("exp_avg_sq", "max_exp_avg_sq"):
                if key in state:
                    state[key].mul_(factor * factor)
        model.return_scale.fill_(new)
    model.parameter_version += 1


def _fit_batch(model, optimizer, traces, metrics, config, *, diagnostics=True):
    """Optimize all games against their recorded behavior probabilities and values."""
    if len(traces) != len(metrics):
        raise ValueError("provide one result per trajectory")
    chunks, all_advantages, all_targets = [], [], []
    value_samples = 0
    frozen_values = []
    raw_reward_abs = 0.0
    for trace, metric in zip(traces, metrics):
        if not trace:
            continue
        values = [item["decision"].training["value"] for item in trace]
        if not all(
            math.isfinite(float(item["decision"].training["log_probability"])) for item in trace
        ):
            raise ValueError("frozen behavior log probabilities must be finite")
        durations = [
            item.get("executed_ticks", config.decision_ticks) / config.decision_ticks
            for item in trace
        ]
        rewards = [transition_reward(item, config) for item in trace]
        tail = metric.get("bootstrap_value")
        targets = advantage_targets(
            rewards,
            values,
            terminal=metric["terminal"],
            bootstrap_value=tail,
            gamma=config.gamma,
            gae_lambda=config.gae_lambda,
            durations=durations,
        )
        if targets is None:
            # A partial game without a frozen tail cannot supply PPO targets.
            continue
        advantages, returns = targets
        if diagnostics:
            frozen_values.extend(values)
            raw_reward_abs += sum(map(abs, rewards))
        all_advantages.extend(advantages)
        all_targets.extend(returns)
        value_samples += len(trace)
        for start in range(0, len(trace), config.sequence_length):
            stop = start + config.sequence_length
            chunks.append(
                {
                    "trace": trace,
                    "start": start,
                    "items": trace[start:stop],
                    "advantages": advantages[start:stop],
                    "returns": returns[start:stop],
                }
            )
    if not chunks:
        return {
            "optimizer_steps": 0,
            "value_samples": 0,
            "update_skipped": "no_complete_or_bootstrapped_trajectories",
        }
    # One normalization over the collection batch preserves between-game signal.
    mean = statistics.fmean(all_advantages)
    std = statistics.pstdev(all_advantages)
    # A singleton or constant batch still supplies a signed advantage against
    # the frozen critic. Centering would erase its entire actor gradient.
    center, advantage_scale = (mean, std) if std > 1e-8 else (0.0, max(1.0, abs(mean)))
    for chunk in chunks:
        chunk["advantages"] = [
            (value - center) / advantage_scale for value in chunk["advantages"]
        ]
    update_return_scale(model, optimizer, all_targets)
    losses, kls, clips, entropies, exploration_bonuses, steps = [], [], [], [], [], 0
    health: dict[str, float | str | None] = {}
    gradient_norms, policy_losses, value_losses = [], [], []
    entropy_levels = {
        name: 0.0
        for name in ("family_entropy", "object_conditional_entropy", "plan_conditional_entropy")
    }
    entropy_count = 0
    early_stop_kl = None
    model.train()
    for epoch in range(config.ppo_epochs):
        order = torch.randperm(len(chunks)).tolist()
        per_minibatch = max(1, config.minibatch_size // config.sequence_length)
        for offset in range(0, len(order), per_minibatch):
            selected = [chunks[index] for index in order[offset : offset + per_minibatch]]
            items = [item for chunk in selected for item in chunk["items"]]
            record_health = diagnostics and not health
            selected_only = config.entropy_coefficient == 0 and config.selected_group_likelihood
            full_routes = False
            if selected_only:
                logp, values, full_routes = selected_sequence_scores(
                    model, selected, diagnostics=health if record_health else None
                )
                entropy = exploration_bonus = None
            else:
                logits, values = sequence_scores(
                    model, selected, diagnostics=health if record_health else None
                )
                log_probabilities, entropy_terms, bonus_terms = [], [], []
                for scores, item in zip(logits, items):
                    training = item["decision"].training
                    probabilities = scores.softmax(dim=0)
                    epsilon = training["exploration"]
                    prior = model.exploration_prior(training["catalog"])
                    mixture = (1 - epsilon) * probabilities + epsilon * prior
                    log_probabilities.append(
                        mixture[training["action_index"]].clamp_min(1e-12).log()
                    )
                    entropy, bonus = exploration_entropy(mixture, prior)
                    entropy_terms.append(entropy)
                    bonus_terms.append(bonus)
                    if record_health:
                        from minimetro_agent.learning.diagnostics import hierarchical_entropy

                        for name, value in hierarchical_entropy(
                            mixture, training["catalog"]
                        ).items():
                            entropy_levels[name] += value
                        entropy_count += 1
                logp = torch.stack(log_probabilities)
                entropy = torch.stack(entropy_terms).mean()
                exploration_bonus = torch.stack(bonus_terms).mean()
            old_log = values.new_tensor(
                [item["decision"].training["log_probability"] for item in items]
            )
            advantages = values.new_tensor(
                [value for chunk in selected for value in chunk["advantages"]]
            )
            targets = values.new_tensor([value for chunk in selected for value in chunk["returns"]])
            policy_loss, kl, clipped = clipped_policy_loss(
                logp, old_log, advantages, config.clip_ratio
            )
            # Stop before applying another update once the frozen policy is too far away.
            if float(kl) > config.target_kl:
                early_stop_kl = float(kl)
                break
            scale = model.return_scale.detach()
            value_loss = F.smooth_l1_loss(values / scale, targets / scale)
            loss = policy_loss + config.value_coefficient * value_loss
            if exploration_bonus is not None:
                loss = loss - config.entropy_coefficient * exploration_bonus
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite PPO loss; refusing to update the model")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            # Adam momentum must see a present zero when the full support used
            # route parameters but the selected group did not.
            if full_routes:
                for parameter in model.route_segments.parameters():
                    if parameter.requires_grad and parameter.grad is None:
                        parameter.grad = torch.zeros_like(parameter)

            gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            if not torch.isfinite(gradient):
                raise RuntimeError("non-finite PPO gradient; refusing to update the model")
            optimizer.step()
            model.parameter_version += 1
            if diagnostics:
                gradient_norms.append(float(gradient))
                policy_losses.append(float(policy_loss.detach()))
                value_losses.append(float(value_loss.detach()))
            losses.append(float(loss.detach()))
            kls.append(float(kl))
            clips.append(float(clipped))
            if entropy is not None and exploration_bonus is not None:
                entropies.append(float(entropy.detach()))
                exploration_bonuses.append(float(exploration_bonus.detach()))
            steps += 1
        if early_stop_kl is not None:
            break
    model.eval()
    if diagnostics:
        from minimetro_agent.learning.diagnostics import explained_variance, parameter_norm

        health.update(
            value_explained_variance=explained_variance(frozen_values, all_targets),
            frozen_value_bias=statistics.fmean(p - y for p, y in zip(frozen_values, all_targets)),
            gradient_norm_mean=statistics.fmean(gradient_norms) if gradient_norms else None,
            gradient_norm_max=max(gradient_norms, default=None),
            parameter_norm=parameter_norm(model),
            policy_loss=statistics.fmean(policy_losses) if policy_losses else None,
            value_loss=statistics.fmean(value_losses) if value_losses else None,
            raw_reward_absolute_sum=raw_reward_abs,
            diagnostics_stage="after_ppo_update",
            health_scope="frozen_values_and_first_evaluated_minibatch_policy_and_features",
        )
        health.update(
            {
                name: value / entropy_count if entropy_count else None
                for name, value in entropy_levels.items()
            }
        )
    return {
        "algorithm": "recurrent_ppo",
        "optimizer_steps": steps,
        "value_samples": value_samples,
        "loss": statistics.fmean(losses) if losses else None,
        "approx_kl": statistics.fmean(kls) if kls else None,
        "clip_fraction": statistics.fmean(clips) if clips else None,
        "entropy": statistics.fmean(entropies) if entropies else None,
        "exploration_bonus": statistics.fmean(exploration_bonuses) if exploration_bonuses else None,
        "epochs_completed": epoch if early_stop_kl is not None else config.ppo_epochs,
        "kl_early_stop": early_stop_kl is not None,
        "early_stop_kl": early_stop_kl,
        "advantage_std": std,
        "return_target_mean": statistics.fmean(all_targets),
        "return_scale": float(model.return_scale),
        **health,
    }


def fit_batch(model, optimizer, traces, metrics, config, *, diagnostics=True):
    with model.cached_features(), recurrent_workspace(model):
        model.reuse_collected_inputs()
        try:
            return _fit_batch(model, optimizer, traces, metrics, config, diagnostics=diagnostics)
        finally:
            model.eval()


class PPOLearner:
    def __init__(self, model, config):
        self.model, self.config = model, config
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=config.learning_rate, weight_decay=0.0
        )

    def fit(self, traces, metrics):
        return fit_batch(self.model, self.optimizer, traces, metrics, self.config)
