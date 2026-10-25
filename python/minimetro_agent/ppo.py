"""Recurrent PPO on a frozen collection batch, with score-unit value targets.

References: https://arxiv.org/abs/1707.06347 (PPO),
https://arxiv.org/abs/1506.02438 (generalized advantage estimation).
"""
from __future__ import annotations

import math
import statistics

import torch
from torch.nn import functional as F

from .actions import action_key, catalog, preview


def transition_reward(item, config):
    segments = item.get("reward_segments")
    if not segments:
        return item["reward"]
    return sum(config.gamma ** (part["offset_ticks"] / config.decision_ticks) * part["reward"]
               for part in segments)


def advantage_targets(rewards, values, *, terminal, bootstrap_value, gamma=1.0, gae_lambda=0.97,
                      durations=None):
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
        discount = gamma ** duration
        delta = reward + discount * following - value
        advantage = delta + discount * gae_lambda ** duration * advantage
        running = reward + discount * running
        advantages.append(advantage)
        returns.append(running)
        following = value
    return list(reversed(advantages)), list(reversed(returns))


def clipped_policy_loss(log_probability, old_log_probability, advantages, clip_ratio):
    log_ratio = log_probability - old_log_probability
    ratio = log_ratio.exp()
    loss = -torch.minimum(ratio * advantages,
                          ratio.clamp(1 - clip_ratio, 1 + clip_ratio) * advantages).mean()
    with torch.no_grad():
        kl = ((ratio - 1) - log_ratio).mean()
        clipped = ((ratio - 1).abs() > clip_ratio).float().mean()
    return loss, kl, clipped


def update_return_scale(model, optimizer, targets):
    """Normalize critic losses without changing any predicted score-unit value."""
    old = float(model.return_scale)
    rms = max(10.0, statistics.fmean(value * value for value in targets) ** 0.5)
    new = 0.95 * old + 0.05 * rms
    factor = old / new
    with torch.no_grad():
        heads = [model.value_head]
        if hasattr(model, "value_quantiles"):
            heads += [model.value_quantiles, *model.q_heads]
        for parameter in (parameter for head in heads for parameter in head[-1].parameters()):
            parameter.mul_(factor)
            state = optimizer.state.get(parameter, {})
            for key in ("exp_avg", "momentum_buffer"):
                if key in state:
                    state[key].mul_(factor)
            for key in ("exp_avg_sq", "max_exp_avg_sq"):
                if key in state:
                    state[key].mul_(factor * factor)
        model.return_scale.fill_(new)


def current_prefix_memory(model, trace, end):
    """Current recurrent state from a true episode boundary, without gradients."""
    hidden = model.initial_state()
    with torch.no_grad():
        for start in range(0, end, 64):
            rows = trace[start:min(end, start + 64)]
            encoded = model.encode_batch([row["observation"] for row in rows],
                                         contexts=[row["decision"].training.get("context", [0.0] * 32) for row in rows])
            for pooled in encoded[2].split(1):
                hidden = model.memory(pooled, hidden)
    return hidden.detach()


def sequence_scores(model, chunks, burn_in):
    """Batch graphs, unroll each game independently, and refresh prefix memory."""
    observations = [item["observation"] for chunk in chunks for item in chunk["items"]]
    actions = [item["decision"].training["catalog"] for chunk in chunks for item in chunk["items"]]
    encoded = model.encode_batch(observations, contexts=[item["decision"].training.get("context", [0.0] * 32)
                                                         for chunk in chunks for item in chunk["items"]])
    memories, offset = [], 0
    for chunk in chunks:
        trace, start = chunk["trace"], chunk["start"]
        if model.config.architecture_version == 4:
            hidden = current_prefix_memory(model, trace, start)
            prefix = start
        else:
            prefix = max(0, start - burn_in)
            hidden = trace[prefix]["decision"].training["hidden"].detach()
        if prefix < start:
            with torch.no_grad():
                for item in trace[prefix:start]:
                    _, _, hidden = model(item["observation"], [{"type": "wait"}], hidden,
                                          contexts=[item["decision"].training.get("context", [0.0] * 32)])
        for index in range(len(chunk["items"])):
            hidden = model.memory(encoded[2][offset + index:offset + index + 1], hidden)
            memories.append(hidden)
        offset += len(chunk["items"])
    return model.score_batch(observations, actions, encoded, torch.cat(memories))


def teacher_loss(model, items):
    terms = []
    for item in items:
        teacher = item.get("teacher")
        if not teacher:
            continue
        if teacher.get("kind") == "comparison":
            if teacher.get("weight", 0) <= 0:
                continue
            training = item["decision"].training
            logits, _, _ = model(item["observation"], teacher["catalog"], training["hidden"].detach(),
                                  contexts=[training.get("context", [0.0] * 32)])
            probabilities = logits.new_tensor(teacher["probabilities"])
            terms.append(float(teacher.get("weight", 1)) * -(probabilities * logits.log_softmax(0)).sum())
            continue
        current = item["observation"]
        hidden = item["decision"].training["hidden"].detach()
        for action in teacher["actions"]:
            choices = catalog(current)
            match = next((index for index, candidate in enumerate(choices)
                          if action_key(candidate) == action_key(action)), None)
            if match is None:
                choices.append(action)
                match = len(choices) - 1
            logits, _, hidden = model(current, choices, hidden)
            terms.append(F.cross_entropy(logits.unsqueeze(0), logits.new_tensor([match], dtype=torch.long)))
            current = preview(current, action)
    return (torch.stack(terms).mean() if terms else None), len(terms)


def teacher_sample_count(item):
    teacher = item.get("teacher")
    if not teacher:
        return 0
    return 1 if teacher.get("kind") == "comparison" else len(teacher["actions"])


def fit_teacher_only(model, optimizer, items, coefficient):
    if not items or coefficient == 0:
        return 0, 0
    distillation, teachers = teacher_loss(model, items)
    if distillation is None:
        return 0, 0
    if not torch.isfinite(distillation):
        raise RuntimeError("non-finite distillation loss; refusing to update the model")
    optimizer.zero_grad(set_to_none=True)
    (coefficient * distillation).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
    optimizer.step()
    return 1, teachers


def fit_batch(model, optimizer, traces, metrics, config):
    """Optimize all games against their recorded behavior probabilities and values."""
    if len(traces) != len(metrics):
        raise ValueError("provide one result per trajectory")
    chunks, all_advantages, all_targets = [], [], []
    value_samples = teacher_samples = 0
    raw_targets, teacher_only = [], []
    for trace, metric in zip(traces, metrics):
        if not trace:
            continue
        values = [item["decision"].training["value"] for item in trace]
        if not all(math.isfinite(float(item["decision"].training["log_probability"])) for item in trace):
            raise ValueError("frozen behavior log probabilities must be finite")
        durations = [item.get("executed_ticks", config.decision_ticks) / config.decision_ticks for item in trace]
        rewards = [transition_reward(item, config) + config.gamma ** duration * model.potential(item["next_observation"])
                   - model.potential(item["observation"]) if "next_observation" in item else item["reward"]
                   for item, duration in zip(trace, durations)]
        tail = metric.get("bootstrap_value")
        if tail is not None and not metric["terminal"] and "next_observation" in trace[-1]:
            tail -= model.potential(trace[-1]["next_observation"])
        targets = advantage_targets(rewards, values,
                                    terminal=metric["terminal"], bootstrap_value=tail,
                                    gamma=config.gamma, gae_lambda=config.gae_lambda, durations=durations)
        if targets is None:
            # A partial game without a frozen tail cannot supply PPO targets.
            teacher_only.extend(item for item in trace if item.get("teacher"))
            continue
        raw = advantage_targets([transition_reward(item, config) for item in trace], [0.0] * len(trace),
                                terminal=metric["terminal"], bootstrap_value=metric.get("bootstrap_value"),
                                gamma=config.gamma, gae_lambda=config.gae_lambda, durations=durations)
        raw_targets.extend(raw[1])
        advantages, returns = targets
        all_advantages.extend(advantages)
        all_targets.extend(returns)
        value_samples += len(trace)
        teacher_samples += sum(teacher_sample_count(item) for item in trace)
        for start in range(0, len(trace), config.sequence_length):
            stop = start + config.sequence_length
            chunks.append({"trace": trace, "start": start, "items": trace[start:stop],
                           "advantages": advantages[start:stop], "returns": returns[start:stop]})
    if not chunks and not teacher_only:
        return {"optimizer_steps": 0, "value_samples": 0, "teacher_samples": 0,
                "update_skipped": "no_complete_or_bootstrapped_trajectories"}
    if not chunks:
        steps, teachers = fit_teacher_only(model, optimizer, teacher_only, config.teacher_coefficient)
        return {"algorithm": "recurrent_ppo", "optimizer_steps": steps, "value_samples": 0,
                "teacher_samples": teachers, "return_estimator": "teacher_only"}
    # One normalization over the collection batch preserves between-game signal.
    mean = statistics.fmean(all_advantages)
    std = max(statistics.pstdev(all_advantages), 1e-8)
    for chunk in chunks:
        chunk["advantages"] = [(value - mean) / std for value in chunk["advantages"]]
    update_return_scale(model, optimizer, all_targets)
    losses, kls, clips, entropies, steps = [], [], [], [], 0
    stopped = False
    model.train()
    for epoch in range(config.ppo_epochs):
        order = torch.randperm(len(chunks)).tolist()
        per_minibatch = max(1, config.minibatch_size // config.sequence_length)
        for offset in range(0, len(order), per_minibatch):
            selected = [chunks[index] for index in order[offset:offset + per_minibatch]]
            items = [item for chunk in selected for item in chunk["items"]]
            logits, values = sequence_scores(model, selected, config.burn_in)
            log_probabilities, entropy_terms = [], []
            for scores, item in zip(logits, items):
                training = item["decision"].training
                probabilities = scores.softmax(dim=0)
                epsilon = training["exploration"]
                mixture = (1 - epsilon) * probabilities + epsilon * model.exploration_prior(training["catalog"])
                log_probabilities.append(mixture[training["action_index"]].clamp_min(1e-12).log())
                entropy_terms.append(-(mixture * mixture.clamp_min(1e-12).log()).sum())
            old_log = values.new_tensor([item["decision"].training["log_probability"] for item in items])
            advantages = values.new_tensor([value for chunk in selected for value in chunk["advantages"]])
            targets = values.new_tensor([value for chunk in selected for value in chunk["returns"]])
            policy_loss, kl, clipped = clipped_policy_loss(torch.stack(log_probabilities), old_log,
                                                          advantages, config.clip_ratio)
            # Stop before applying another update once the frozen policy is too far away.
            if float(kl) > config.target_kl:
                stopped = True
                break
            scale = model.return_scale.detach()
            value_loss = F.smooth_l1_loss(values / scale, targets / scale)
            entropy = torch.stack(entropy_terms).mean()
            loss = policy_loss + config.value_coefficient * value_loss - config.entropy_coefficient * entropy
            distillation, _ = teacher_loss(model, items) if config.teacher_coefficient else (None, 0)
            if distillation is not None:
                loss = loss + config.teacher_coefficient * distillation
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite PPO loss; refusing to update the model")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            if not torch.isfinite(gradient):
                raise RuntimeError("non-finite PPO gradient; refusing to update the model")
            optimizer.step()
            losses.append(float(loss.detach()))
            kls.append(float(kl))
            clips.append(float(clipped))
            entropies.append(float(entropy.detach()))
            steps += 1
        if stopped:
            break
    model.eval()
    teacher_steps, partial_teachers = fit_teacher_only(model, optimizer, teacher_only, config.teacher_coefficient)
    steps += teacher_steps
    teacher_samples += partial_teachers
    return {"algorithm": "recurrent_ppo", "optimizer_steps": steps,
            "value_samples": value_samples, "teacher_samples": teacher_samples,
            "loss": statistics.fmean(losses) if losses else None,
            "approx_kl": statistics.fmean(kls) if kls else None,
            "clip_fraction": statistics.fmean(clips) if clips else None,
            "entropy": statistics.fmean(entropies) if entropies else None,
            "epochs_completed": epoch if stopped else config.ppo_epochs,
            "kl_early_stop": stopped, "advantage_std": std,
            "return_target_mean": statistics.fmean(raw_targets),
            "shaped_value_target_mean": statistics.fmean(all_targets),
            "return_scale": float(model.return_scale)}
