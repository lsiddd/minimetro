"""Recurrent PPO on a frozen collection batch, with score-unit value targets.

References: https://arxiv.org/abs/1707.06347 (PPO),
https://arxiv.org/abs/1506.02438 (generalized advantage estimation).
"""
from __future__ import annotations

import math
import statistics
from contextlib import contextmanager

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


def exploration_entropy(probabilities, prior, *, balanced):
    """Explore relative to the grammar prior without rewarding catalog size.

    Joint Shannon entropy favors operation families with more concrete plans,
    even when the hierarchical policy gives families equal initial probability.
    Relative entropy has its maximum at that balanced proposal distribution.
    """
    log_probabilities = probabilities.clamp_min(1e-12).log()
    entropy = -(probabilities * log_probabilities).sum()
    if not balanced:
        return entropy, entropy
    bonus = -(probabilities * (log_probabilities - prior.clamp_min(1e-12).log())).sum()
    return entropy, bonus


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
    return current_prefix_memories(model, [(trace, end)])[0]


def recurrent_sequences(cell, sequences, hidden):
    """Run a GRUCell's existing parameters as whole independent sequences.

    The temporary meta module allocates no random weights and registers no new
    model parameters. Checkpoint names and optimizer ownership remain unchanged.
    Padding is discarded before returning, so it contributes no gradient.
    """
    if not sequences:
        return []
    recurrent = torch.nn.GRU(cell.input_size, cell.hidden_size, batch_first=True, device="meta")
    recurrent.weight_ih_l0 = cell.weight_ih
    recurrent.weight_hh_l0 = cell.weight_hh
    recurrent.bias_ih_l0 = cell.bias_ih
    recurrent.bias_hh_l0 = cell.bias_hh
    recurrent.train(cell.training)
    padded = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True)
    output, _ = recurrent(padded, hidden.unsqueeze(0))
    return [output[index, :len(sequence)] for index, sequence in enumerate(sequences)]


@contextmanager
def recurrent_workspace(model):
    """Bounded, update-local states, invalidated by any parameter mutation."""
    previous = getattr(model, "_prefix_workspace", None)
    model._prefix_workspace = {"version": None, "states": {}, "traces": {}}
    try:
        yield
    finally:
        model._prefix_workspace = previous


def current_prefix_memories(model, requests):
    """Rebuild overlapping prefixes once per episode, under the current weights.

    Requests can use fresh collector rows or archived public replay rows.
    An optional workspace shares prefixes across objectives, but never across
    parameter mutations. Episode rows remain immutable throughout an update.
    """
    groups = {}
    for trace, end in requests:
        if not 0 <= end <= len(trace):
            raise ValueError("prefix boundary is outside the episode")
        groups.setdefault(id(trace), (trace, set()))[1].add(end)
    cache = getattr(model, "_prefix_workspace", None)
    if cache is not None:
        version = tuple(parameter._version for parameter in model.parameters())
        if cache["version"] != version:
            cache.update(version=version, states={}, traces={})
        result = cache["states"]
        groups = {identity: (trace, ends) for identity, (trace, ends) in groups.items()
                  if any((identity, end) not in result for end in ends)}
        cache["traces"].update({identity: trace for identity, (trace, _) in groups.items()})
    else:
        result = {}
    with torch.no_grad():
        entries = [(identity, trace, boundaries) for identity, (trace, boundaries) in groups.items()]
        hidden = [model.initial_state() for _ in entries]
        ends = [max(boundaries) for _, _, boundaries in entries]
        for index, (identity, _, _) in enumerate(entries):
            result[(identity, 0)] = hidden[index]
        for start in range(0, max(ends, default=0), 64):
            rows, offsets, lengths = [], [], []
            for (_, trace, _), end in zip(entries, ends):
                offsets.append(len(rows))
                segment = trace[start:min(end, start + 64)]
                lengths.append(len(segment))
                rows.extend(segment)
            contexts = [(row["decision"].training if "decision" in row else row).get("context", [0.0] * 32)
                        for row in rows]
            encoded = model.encode_batch([row["observation"] for row in rows], contexts=contexts)
            active = [index for index, length in enumerate(lengths) if length]
            sequences = [encoded[2][offsets[index]:offsets[index] + lengths[index]] for index in active]
            outputs = recurrent_sequences(model.memory, sequences, torch.cat([hidden[index] for index in active]))
            for index, output in zip(active, outputs):
                hidden[index] = output[-1:]
                identity, _, boundaries = entries[index]
                for boundary in (range(start + 1, start + len(output) + 1) if cache is not None else boundaries):
                    if start < boundary <= start + len(output):
                        result[(identity, boundary)] = output[boundary - start - 1:boundary - start].detach()
    memories = [result[(id(trace), end)] for trace, end in requests]
    if cache is not None and len(result) > 4096:
        cache.update(states={}, traces={})
    return memories


def sequence_scores(model, chunks, burn_in, *, diagnostics=None, selected_only=False):
    """Batch graphs, unroll each game independently, and refresh prefix memory."""
    observations = [item["observation"] for chunk in chunks for item in chunk["items"]]
    actions = [([item["decision"].training["catalog"][item["decision"].training["action_index"]]]
                if selected_only else item["decision"].training["catalog"])
               for chunk in chunks for item in chunk["items"]]
    encoded = model.encode_batch(observations, contexts=[item["decision"].training.get("context", [0.0] * 32)
                                                         for chunk in chunks for item in chunk["items"]])
    if diagnostics is not None:
        from .diagnostics import representation_health
        diagnostics.update(representation_health(encoded[2]))
    hidden_states, offsets, offset = [], [], 0
    prefixes = (current_prefix_memories(model, [(chunk["trace"], chunk["start"]) for chunk in chunks])
                if model.config.architecture_version >= 4 else None)
    for chunk_index, chunk in enumerate(chunks):
        trace, start = chunk["trace"], chunk["start"]
        if model.config.architecture_version >= 4:
            hidden = prefixes[chunk_index]
            prefix = start
        else:
            prefix = max(0, start - burn_in)
            hidden = trace[prefix]["decision"].training["hidden"].detach()
        if prefix < start:
            with torch.no_grad():
                for item in trace[prefix:start]:
                    _, _, hidden = model(item["observation"], [{"type": "wait"}], hidden,
                                          contexts=[item["decision"].training.get("context", [0.0] * 32)])
        hidden_states.append(hidden)
        offsets.append(offset)
        offset += len(chunk["items"])
    # Each slot is one independent truncated-BPTT sequence. Batching the GRU
    # across slots preserves the detach boundary and never crosses episodes.
    sequences = [encoded[2][offset:offset + len(chunk["items"])] for offset, chunk in zip(offsets, chunks)]
    memories = recurrent_sequences(model.memory, sequences, torch.cat(hidden_states))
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


def fit_batch(model, optimizer, traces, metrics, config, *, diagnostics=True):
    """Optimize all games against their recorded behavior probabilities and values."""
    if len(traces) != len(metrics):
        raise ValueError("provide one result per trajectory")
    chunks, all_advantages, all_targets = [], [], []
    value_samples = teacher_samples = 0
    raw_targets, teacher_only, frozen_values = [], [], []
    raw_reward_abs = shaping_reward_abs = 0.0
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
        if diagnostics:
            frozen_values.extend(values)
            raw_reward_abs += sum(abs(transition_reward(item, config)) for item in trace)
            shaping_reward_abs += sum(abs(reward - transition_reward(item, config))
                                      for reward, item in zip(rewards, trace))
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
    losses, kls, clips, entropies, exploration_bonuses, steps = [], [], [], [], [], 0
    health, gradient_norms, policy_losses, value_losses, distillation_losses = {}, [], [], [], []
    entropy_levels = {name: 0.0 for name in ("family_entropy", "object_conditional_entropy", "plan_conditional_entropy")}
    entropy_count = 0
    stopped = False
    model.train()
    for epoch in range(config.ppo_epochs):
        order = torch.randperm(len(chunks)).tolist()
        per_minibatch = max(1, config.minibatch_size // config.sequence_length)
        for offset in range(0, len(order), per_minibatch):
            selected = [chunks[index] for index in order[offset:offset + per_minibatch]]
            items = [item for chunk in selected for item in chunk["items"]]
            record_health = diagnostics and not health
            logits, values = sequence_scores(model, selected, config.burn_in,
                                             diagnostics=health if record_health else None)
            log_probabilities, entropy_terms, bonus_terms = [], [], []
            for scores, item in zip(logits, items):
                training = item["decision"].training
                probabilities = scores.softmax(dim=0)
                epsilon = training["exploration"]
                prior = model.exploration_prior(training["catalog"])
                mixture = (1 - epsilon) * probabilities + epsilon * prior
                log_probabilities.append(mixture[training["action_index"]].clamp_min(1e-12).log())
                entropy, bonus = exploration_entropy(mixture, prior,
                                                     balanced=model.config.architecture_version >= 3)
                entropy_terms.append(entropy)
                bonus_terms.append(bonus)
                if record_health:
                    from .diagnostics import hierarchical_entropy
                    for name, value in hierarchical_entropy(mixture, training["catalog"]).items():
                        entropy_levels[name] += value
                    entropy_count += 1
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
            exploration_bonus = torch.stack(bonus_terms).mean()
            loss = policy_loss + config.value_coefficient * value_loss - config.entropy_coefficient * exploration_bonus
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
            if diagnostics:
                gradient_norms.append(float(gradient))
                policy_losses.append(float(policy_loss.detach()))
                value_losses.append(float(value_loss.detach()))
                distillation_losses.append(float(distillation.detach()) if distillation is not None else 0.0)
            losses.append(float(loss.detach()))
            kls.append(float(kl))
            clips.append(float(clipped))
            entropies.append(float(entropy.detach()))
            exploration_bonuses.append(float(exploration_bonus.detach()))
            steps += 1
        if stopped:
            break
    model.eval()
    teacher_steps, partial_teachers = fit_teacher_only(model, optimizer, teacher_only, config.teacher_coefficient)
    steps += teacher_steps
    teacher_samples += partial_teachers
    if diagnostics:
        from .diagnostics import explained_variance, parameter_norm
        health.update(value_explained_variance=explained_variance(frozen_values, all_targets),
                      frozen_value_bias=statistics.fmean(p - y for p, y in zip(frozen_values, all_targets)),
                      gradient_norm_mean=statistics.fmean(gradient_norms) if gradient_norms else None,
                      gradient_norm_max=max(gradient_norms, default=None),
                      parameter_norm=parameter_norm(model),
                      policy_loss=statistics.fmean(policy_losses) if policy_losses else None,
                      value_loss=statistics.fmean(value_losses) if value_losses else None,
                      distillation_loss=statistics.fmean(distillation_losses) if distillation_losses else None,
                      raw_reward_absolute_sum=raw_reward_abs, shaping_reward_absolute_sum=shaping_reward_abs,
                      diagnostics_stage="after_fit_batch_before_hybrid_auxiliary_updates",
                      health_scope="frozen_values_and_first_evaluated_minibatch_policy_and_features")
        health.update({name: value / entropy_count if entropy_count else None
                       for name, value in entropy_levels.items()})
    return {"algorithm": "recurrent_ppo", "optimizer_steps": steps,
            "value_samples": value_samples, "teacher_samples": teacher_samples,
            "loss": statistics.fmean(losses) if losses else None,
            "approx_kl": statistics.fmean(kls) if kls else None,
            "clip_fraction": statistics.fmean(clips) if clips else None,
            "entropy": statistics.fmean(entropies) if entropies else None,
            "exploration_bonus": statistics.fmean(exploration_bonuses) if exploration_bonuses else None,
            "epochs_completed": epoch if stopped else config.ppo_epochs,
            "kl_early_stop": stopped, "advantage_std": std,
            "return_target_mean": statistics.fmean(raw_targets),
            "shaped_value_target_mean": statistics.fmean(all_targets),
            "return_scale": float(model.return_scale), **health}
