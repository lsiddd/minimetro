"""Experimental KL estimators; unused by the trainer and without clipping.

Metadata comes from the hierarchical actor's selected_log_probabilities utility.
These are unbiased value/pre-clip gradient estimators at fixed parameters with
full behavior support, not identical finite-data updates or new algorithms.
"""

from __future__ import annotations

import torch


def _inputs(metadata, old_log_probabilities, explorations):
    policy_logp, logq = metadata["policy_log_probability"], metadata["log_prior"]
    old = torch.as_tensor(old_log_probabilities, dtype=policy_logp.dtype, device=policy_logp.device)
    epsilon = torch.as_tensor(explorations, dtype=policy_logp.dtype, device=policy_logp.device)
    if epsilon.ndim == 0:
        epsilon = epsilon.expand_as(policy_logp)
    if (
        policy_logp.ndim != 1
        or old.shape != policy_logp.shape
        or logq.shape != policy_logp.shape
        or epsilon.shape != policy_logp.shape
    ):
        raise ValueError("require one selected policy/prior/behavior logp and epsilon per graph")
    if old.requires_grad or logq.requires_grad or epsilon.requires_grad:
        raise ValueError("behavior probabilities, grammar prior and epsilon must be frozen")
    if not torch.isfinite(old).all() or not torch.isfinite(logq).all():
        raise ValueError("selected behavior and grammar prior require finite log probabilities")
    if not torch.isfinite(epsilon).all() or ((epsilon < 0) | (epsilon > 1)).any():
        raise ValueError("epsilon must be finite and in [0,1]")
    log_model, log_exploration = torch.log1p(-epsilon), epsilon.log()
    # The utility's PPO log_probability has a floor. KL needs the untruncated
    # normalized distribution; old logp must likewise represent real behavior.
    logmu = torch.logaddexp(log_model + policy_logp, log_exploration + logq)
    return logmu, logq, (logmu - old).exp(), log_model, log_exploration


def _result(estimate, weights, logmu):
    return {
        "estimate": estimate,
        "importance_weights": weights,
        "log_probability": logmu,
        "nonfinite": ~(torch.isfinite(estimate) & torch.isfinite(weights)),
        "large_weights": weights > 100.0,
        "large_weight_threshold": 100.0,
    }


def naive_importance_kl(metadata, old_log_probabilities, explorations):
    """Return w*log(mu/q) per graph; both current-policy factors retain grads."""
    logmu, logq, weights, _, _ = _inputs(metadata, old_log_probabilities, explorations)
    return _result(weights * (logmu - logq), weights, logmu)


def conditional_importance_kl(metadata, old_log_probabilities, explorations):
    """Exact parent KL + w*selected-group KL; variance need not decrease."""
    logmu, _, weights, log_model, log_exploration = _inputs(
        metadata, old_log_probabilities, explorations
    )
    parent_logp, parent_logq = (
        metadata["group_policy_log_probabilities"],
        metadata["group_log_priors"],
    )
    graph_ids, selected = metadata["group_graph_indices"], metadata["selected_group_indices"]
    sizes, locals_ = metadata["group_sizes"], metadata["conditional_log_probabilities"]
    batch = logmu.numel()
    if (
        parent_logp.ndim != 1
        or parent_logq.shape != parent_logp.shape
        or graph_ids.shape != parent_logp.shape
        or sizes.shape != parent_logp.shape
        or selected.shape != logmu.shape
        or len(locals_) != batch
    ):
        raise ValueError("inconsistent hierarchical group metadata")
    if parent_logq.requires_grad or not torch.isfinite(parent_logq).all():
        raise ValueError("group grammar prior requires frozen finite log probabilities")
    if (
        ((graph_ids < 0) | (graph_ids >= batch)).any()
        or (sizes < 1).any()
        or ((selected < 0) | (selected >= parent_logp.numel())).any()
        or not torch.equal(graph_ids[selected], torch.arange(batch, device=graph_ids.device))
    ):
        raise ValueError("selected groups must belong to their graphs and have positive sizes")
    parent_logmu = torch.logaddexp(
        log_model[graph_ids] + parent_logp, log_exploration[graph_ids] + parent_logq
    )
    parent = logmu.new_zeros(batch).index_add(
        0, graph_ids, parent_logmu.exp() * (parent_logmu - parent_logq)
    )
    conditional = []
    for index, local_logp in enumerate(locals_):
        group = selected[index]
        if local_logp.ndim != 1 or local_logp.numel() != int(sizes[group]):
            raise ValueError("selected group requires every local plan log probability")
        logn = sizes[group].to(logmu.dtype).log()
        joint = torch.logaddexp(
            log_model[index] + parent_logp[group] + local_logp,
            log_exploration[index] + parent_logq[group] - logn,
        )
        local = joint - parent_logmu[group]
        conditional.append((local.exp() * (local + logn)).sum())
    conditional = torch.stack(conditional)
    return {
        **_result(parent + weights * conditional, weights, logmu),
        "parent_kl": parent,
        "conditional_kl": conditional,
    }
