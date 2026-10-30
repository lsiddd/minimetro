"""PPO grounded in fresh experience, plus guarded predictive/replay learning.

Historical transitions supervise dynamics and reachability only. Current values
use fresh returns; counterfactual values explicitly condition on horizon and
bootstrap semantics. A sampled full-distribution KL guard covers encoder drift
from every auxiliary update, not just the policy-gradient term.
"""
from __future__ import annotations

import copy
from dataclasses import replace
import statistics
import time

import torch
from torch.nn import functional as F

from .ppo import (advantage_targets, current_prefix_memory, current_prefix_memories,
                  fit_batch, recurrent_workspace, sequence_scores, teacher_loss, transition_reward)
from .replay import following_observation, future_observation
from .transport_features import state_summary


def quantile_loss(predictions, targets):
    """Quantile Huber regression against one or more return samples per row."""
    if targets.ndim == 1:
        targets = targets.unsqueeze(1)
    delta = targets.unsqueeze(1) - predictions.unsqueeze(2)
    huber = torch.where(delta.abs() <= 1, .5 * delta.square(), delta.abs() - .5)
    quantiles = (torch.arange(predictions.shape[1], device=predictions.device) + .5) / predictions.shape[1]
    return ((quantiles.view(1, -1, 1) - (delta.detach() < 0).float()).abs() * huber).mean()


def replay_memory(model, episode, index):
    """Recompute the complete public prefix under current weights, without BPTT."""
    return current_prefix_memory(model, episode["rows"], index)


def replay_prediction_loss(model, samples):
    if not samples:
        return None, {}
    rows = [episode["rows"][index] for episode, index in samples]
    observations = [row["observation"] for row in rows]
    following = [following_observation(episode, index) for episode, index in samples]
    # Actual future states are positive representation examples, not assumed
    # counterfactual successes or current-policy value targets.
    goals = [future_observation(episode, index, 900) for episode, index in samples]
    memories = torch.cat(current_prefix_memories(model, [(episode["rows"], index) for episode, index in samples]))
    prediction = model.auxiliary(observations, [row["candidate"] for row in rows], memories,
                                 contexts=[row["context"] for row in rows],
                                 durations=[row["executed_ticks"] / 240 for row in rows],
                                 future_durations=[max(0, goal.get("tick", 0) - obs.get("tick", 0)) / 240
                                                   for goal, obs in zip(goals, observations)])
    before = prediction["transition"].new_tensor([state_summary(obs) for obs in observations])
    after = before.new_tensor([state_summary(obs) for obs in following])
    dynamics = F.smooth_l1_loss(prediction["transition"], after - before)
    accepted = F.binary_cross_entropy_with_logits(prediction["accepted_logit"],
                                                   before.new_tensor([not row["rejected"] for row in rows]))
    goal_features = before.new_tensor([state_summary(goal) for goal in goals])
    goal_embedding = F.normalize(model.goal_project(goal_features), dim=1)
    similarities = prediction["future"] @ goal_embedding.T / .15
    # Identical public goal descriptions are positives, not false negatives.
    positive = torch.cdist(goal_features, goal_features) < 1e-6
    contrastive = (similarities.logsumexp(1) - similarities.masked_fill(~positive, -torch.inf).logsumexp(1)).mean()
    loss = dynamics + .1 * accepted + .05 * contrastive
    return loss, {"prediction_loss": float(dynamics.detach()), "acceptance_loss": float(accepted.detach()),
                  "contrastive_loss": float(contrastive.detach()), "replay_samples": len(samples)}


def fresh_auxiliary_loss(model, traces, metrics, config):
    selected, targets, horizon_targets, horizon_masks, prefixes = [], [], [], [], []
    eligible = []
    for trace, metric in zip(traces, metrics):
        if not trace:
            continue
        result = advantage_targets([transition_reward(item, config) for item in trace], [0.0] * len(trace),
                                   terminal=metric["terminal"], bootstrap_value=metric.get("bootstrap_value"),
                                   gamma=config.gamma,
                                   durations=[item.get("executed_ticks", config.decision_ticks) / config.decision_ticks
                                              for item in trace])
        if result is None:
            continue
        eligible.extend((trace, index, target) for index, target in enumerate(result[1]))
    # Sample the whole frozen collection, not the first few episodes that happen
    # to fill the budget. Torch RNG is already saved in trainer checkpoints.
    indices = torch.randperm(len(eligible))[:config.auxiliary_batch_size].tolist()
    for sample in indices:
        trace, index, target = eligible[sample]
        item = trace[index]
        selected.append(item)
        prefixes.append((trace, index))
        targets.append(target)
        root = item["observation"]
        expected, masks = [], []
        for seconds in (5, 15, 30):
            target_tick = root.get("tick", 0) + seconds * 60
            following = next((row["next_observation"] for row in trace[index:]
                              if row["next_observation"].get("tick", 0) >= target_tick), trace[-1]["next_observation"])
            exact = following.get("terminal") or abs(following.get("tick", 0) - target_tick) <= config.decision_ticks
            expected += [float(following.get("score", 0)) - float(root.get("score", 0)),
                         float(following.get("terminal", False))]
            masks += [float(exact), float(exact)]
        horizon_targets.append(expected)
        horizon_masks.append(masks)
    if not selected:
        return None
    training = [item["decision"].training for item in selected]
    prediction = model.auxiliary([item["observation"] for item in selected],
                                 [row["catalog"][row["action_index"]] for row in training],
                                 torch.cat(current_prefix_memories(model, prefixes)),
                                 contexts=[row["context"] for row in training])
    scale = model.return_scale.detach()
    values = prediction["value_quantiles"]
    loss = quantile_loss(values / scale, values.new_tensor(targets) / scale)
    future = prediction["horizons"]
    target = future.new_tensor(horizon_targets)
    mask = future.new_tensor(horizon_masks)
    losses = torch.zeros_like(future)
    losses[:, 0::2] = F.smooth_l1_loss(future[:, 0::2], target[:, 0::2] / scale, reduction="none")
    losses[:, 1::2] = F.binary_cross_entropy_with_logits(future[:, 1::2], target[:, 1::2], reduction="none")
    return loss + (losses * mask).sum() / mask.sum().clamp_min(1)


def comparison_value_loss(model, items):
    losses, count = [], 0
    for item in items:
        teacher = item.get("teacher")
        if not teacher or teacher.get("kind") != "comparison":
            continue
        training = item["decision"].training
        indices = [int(index) for index in teacher["returns"]]
        prediction = model.auxiliary([item["observation"]] * len(indices),
                                     [teacher["catalog"][index] for index in indices],
                                     training["hidden"].detach().expand(len(indices), -1),
                                     contexts=[training["context"]] * len(indices),
                                     q_horizons=[teacher["horizon_ticks"] / 60] * len(indices),
                                     q_bootstrap=[teacher["use_value"]] * len(indices))
        scale = model.return_scale.detach()
        targets = prediction["q_quantiles"].new_tensor([teacher["returns"][str(index)] for index in indices]) / scale
        for head in range(prediction["q_quantiles"].shape[1]):
            # Bootstrap heads see independent resamples, distinguishing model
            # disagreement from the return spread within a single head.
            samples = torch.randint(targets.shape[1], targets.shape, device=targets.device)
            losses.append(quantile_loss(prediction["q_quantiles"][:, head] / scale, targets.gather(1, samples)))
        count += 1
    return (torch.stack(losses).mean() if losses else None), count


def fit_hybrid(model, optimizer, traces, metrics, config, replay, *, extra_teachers=()):
    with model.cached_features(), recurrent_workspace(model):
        model.reuse_collected_inputs()
        return _fit_hybrid(model, optimizer, traces, metrics, config, replay, extra_teachers=extra_teachers)


def _fit_hybrid(model, optimizer, traces, metrics, config, replay, *, extra_teachers=()):
    started = time.perf_counter()
    update = fit_batch(model, optimizer, traces, metrics, replace(config, teacher_coefficient=0.0))
    update["ppo_seconds"] = time.perf_counter() - started
    started = time.perf_counter()
    if not config.auxiliary_updates:
        update.update(algorithm="hybrid", auxiliary_steps=0, auxiliary_rejected_updates=0,
                      replay_episodes=len(replay.entries), replay_seen=replay.seen, auxiliary_seconds=0.0)
        return update
    # Prefix anchors start at true episode boundaries. Their recurrent context
    # is rebuilt, rather than accepting stale hidden states from old policies.
    anchors = [{"trace": trace, "start": start, "items": trace[start:start + 4]}
               for trace in traces[:4] if trace
               for start in sorted({0, len(trace) // 3, 2 * len(trace) // 3, max(0, len(trace) - 4)})]
    model.eval()
    with torch.no_grad():
        before, _ = sequence_scores(model, anchors, 0)
        reference = [logits.log_softmax(0).detach() for logits in before]
    logs, steps, rejected_updates = [], 0, 0
    for _ in range(config.auxiliary_updates):
        # Restoring Adam's moments is essential when rejecting a shared-encoder update.
        previous_model = copy.deepcopy(model.state_dict())
        previous_optimizer = copy.deepcopy(optimizer.state_dict())
        model.train()
        teacher_items, teacher_prefixes = [], []
        for trace in traces:
            for index, item in enumerate(trace):
                if item.get("teacher"):
                    teacher_items.append(item)
                    teacher_prefixes.append((trace, index))
        for item in extra_teachers:
            teacher_items.append(item)
            teacher_prefixes.append((item["replay_episode"]["rows"], item["replay_index"]))
        # Reconstruct overlapping prefixes together under the current weights.
        # Computing one prefix per label repeats encoder and recurrent work.
        refreshed = []
        for item, hidden in zip(teacher_items, current_prefix_memories(model, teacher_prefixes)):
            decision = copy.copy(item["decision"])
            decision.training = {**decision.training, "hidden": hidden}
            refreshed.append({**item, "decision": decision})
        teacher_items = refreshed
        prediction, diagnostics = replay_prediction_loss(model, replay.sample(config.auxiliary_batch_size))
        fresh = fresh_auxiliary_loss(model, traces, metrics, config)
        critic, comparisons = comparison_value_loss(model, teacher_items)
        distillation, _ = teacher_loss(model, teacher_items)
        terms = []
        if prediction is not None:
            terms.append(config.prediction_coefficient * prediction)
        if fresh is not None:
            terms.append(config.prediction_coefficient * fresh)
        if critic is not None:
            terms.append(config.prediction_coefficient * critic)
        if distillation is not None:
            terms.append(config.teacher_coefficient * distillation)
        if not terms:
            break
        loss = torch.stack(terms).sum()
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite hybrid objective")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True)
        optimizer.step()
        model.eval()
        with torch.no_grad():
            after, _ = sequence_scores(model, anchors, 0)
            kl = torch.stack([(old.exp() * (old - new.log_softmax(0))).sum()
                              for old, new in zip(reference, after)]).mean()
        if not torch.isfinite(kl) or float(kl) > config.target_kl:
            model.load_state_dict(previous_model)
            optimizer.load_state_dict(previous_optimizer)
            rejected_updates += 1
            break
        steps += 1
        logs.append({**diagnostics, "auxiliary_kl": float(kl), "auxiliary_loss": float(loss.detach()),
                     "auxiliary_gradient_norm": float(gradient),
                     "distillation_roots_used": sum(item["teacher"].get("weight", 0) > 0
                                                    for item in teacher_items
                                                    if item["teacher"].get("kind") == "comparison")
                     if distillation is not None and config.teacher_coefficient > 0 else 0,
                     "comparison_roots": comparisons})
    update.update(algorithm="hybrid", auxiliary_steps=steps, auxiliary_rejected_updates=rejected_updates,
                  replay_episodes=len(replay.entries), replay_seen=replay.seen,
                  auxiliary_seconds=time.perf_counter() - started,
                  optimizer_steps=update["optimizer_steps"] + steps)
    for key in {key for row in logs for key in row}:
        update[key] = statistics.fmean(row[key] for row in logs if key in row)
    model.eval()
    return update
