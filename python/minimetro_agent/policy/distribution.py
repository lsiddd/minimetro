"""Sample the existing joint policy before encoding its selected plan group."""

from __future__ import annotations

import math

import torch


def choose_interval(weights, uniform):
    """Use one uniform through nested CDFs, retaining its conditional remainder."""
    total = sum(weights)
    if not weights or not math.isfinite(total) or total <= 0:
        raise ValueError("a nonempty positive categorical distribution is required")
    threshold = min(uniform * total, math.nextafter(total, 0.0))
    previous = 0.0
    for index, weight in enumerate(weights):
        following = previous + weight
        if threshold < following or index == len(weights) - 1:
            remainder = (threshold - previous) / weight if weight > 0 else 0.0
            return index, min(math.nextafter(1.0, 0.0), max(0.0, remainder))
        previous = following
    raise ValueError("a nonempty positive categorical distribution is required")


def normalized(values):
    """Match the CDF's float64 normalization when recording the sampled logp."""
    total = sum(values)
    return [value / total for value in values]


def select_hierarchical(
    model, observations, action_lists, hidden, *, contexts, explorations, uniforms, deterministic
):
    """Compute exact mixture marginals, then encode only one object group.

    The grammar prior is uniform successively over families, objects and plans.
    Its mixture weight at a child depends on its parent's model probability;
    independently mixing epsilon into every conditional would change the policy.
    Grouping the same uniform by family/object changes its flat-catalog mapping,
    so stochastic trajectories differ despite the identical joint distribution.
    """
    if getattr(model.config, "actor_distribution", "hierarchical") != "hierarchical":
        raise ValueError(
            "joint actor_distribution requires full-catalog inference, not lazy hierarchical sampling"
        )
    encoded = model.encode_batch(observations, contexts=contexts)
    hidden = model.memory(encoded[2], hidden)
    hierarchy = model.hierarchy(action_lists)
    family_log, object_log = model.parent_log_probabilities(
        hierarchy, hidden, hierarchy.object_embeddings(encoded)
    )
    family_probabilities = family_log.exp().cpu().tolist()
    object_probabilities = object_log.exp().cpu().tolist()
    graph_rows = hierarchy.family_graphs.tolist()
    family_rows = hierarchy.object_families.tolist()
    families: list[list[int]] = [[] for _ in action_lists]
    # There is one object group per representative; several can share a node.
    objects: list[list[int]] = [[] for _ in graph_rows]
    for index, graph in enumerate(graph_rows):
        families[graph].append(index)
    for index, parent in enumerate(family_rows):
        objects[parent].append(index)
    selected, parent_masses, local_uniforms, local_actions = [], [], [], []
    for graph, (epsilon, uniform) in enumerate(zip(explorations, uniforms)):
        available_families = families[graph]
        family_values = normalized([family_probabilities[index] for index in available_families])
        family_mixture = [
            (1 - epsilon) * value + epsilon / len(available_families) for value in family_values
        ]
        if deterministic:
            family_index = max(range(len(family_mixture)), key=family_mixture.__getitem__)
        else:
            family_index, uniform = choose_interval(family_mixture, uniform)
        family = available_families[family_index]
        family_probability = family_values[family_index]
        available_objects = objects[family]
        object_values = normalized([object_probabilities[index] for index in available_objects])
        object_mixture = [
            (1 - epsilon) * family_probability * value
            + epsilon / (len(available_families) * len(available_objects))
            for value in object_values
        ]
        if deterministic:
            object_index = max(range(len(object_mixture)), key=object_mixture.__getitem__)
        else:
            object_index, uniform = choose_interval(object_mixture, uniform)
        selected_object = available_objects[object_index]
        indices = hierarchy.plan_indices[selected_object]
        local_actions.append(model.candidate_group(action_lists[graph], indices))
        selected.append(indices)
        # Multiplying normalized parent masses records the probability of the
        # actual nested sampler, including floating-point normalization.
        parent_masses.append(
            (
                family_probability * object_values[object_index],
                epsilon / (len(available_families) * len(available_objects) * len(indices)),
                family_mixture[family_index]
                / sum(family_mixture)
                * object_mixture[object_index]
                / sum(object_mixture),
            )
        )
        local_uniforms.append(uniform)
    embeddings, graph_ids, _ = model.plan_embeddings(observations, local_actions, encoded)
    local_scores = model.action_head(torch.cat((hidden[graph_ids], embeddings), 1)).squeeze(-1)
    selected_indices, selected_logs = [], []
    for graph, scores in enumerate(local_scores.split([len(actions) for actions in local_actions])):
        local_probabilities = normalized(scores.softmax(0).cpu().tolist())
        model_parent, prior, sampled_parent = parent_masses[graph]
        mixture = [
            (1 - explorations[graph]) * model_parent * value + prior
            for value in local_probabilities
        ]
        if deterministic:
            index = max(range(len(mixture)), key=mixture.__getitem__)
        else:
            index, _ = choose_interval(mixture, local_uniforms[graph])
        joint_probability = sampled_parent * mixture[index] / sum(mixture)
        selected_indices.append(selected[graph][index])
        selected_logs.append(math.log(max(joint_probability, 1e-12)))
    values = model.value_head(hidden).squeeze(-1) * model.return_scale
    return selected_indices, selected_logs, values, hidden
