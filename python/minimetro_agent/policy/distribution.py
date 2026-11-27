"""Sample the existing joint policy before encoding its selected plan group."""

from __future__ import annotations

import math

import torch

from minimetro_agent.features.plans import object_key
from minimetro_agent.policy.network import grouped_log_softmax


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
    nodes, identities, _ = encoded
    hierarchy = model._prepared(
        "hierarchies", tuple(action_lists), lambda: model._hierarchy(action_lists)
    )
    family_graphs, family_indices, object_families, candidate_objects, representatives, sizes = (
        hierarchy
    )
    graph_rows = family_graphs.tolist()
    family_rows = object_families.tolist()
    candidate_rows = candidate_objects.tolist()
    representative_rows = representatives.tolist()
    offsets, offset = [], 0
    for size in sizes:
        offsets.append(offset)
        offset += size
    object_graphs = [graph_rows[index] for index in family_rows]
    object_nodes = []
    for graph, representative in zip(object_graphs, representative_rows):
        action = action_lists[graph][representative - offsets[graph]]
        identity = identities[graph]
        object_nodes.append(identity.get(object_key(action), identity[("global", 0)]))
    device = nodes.device
    object_graph_tensor = torch.tensor(object_graphs, dtype=torch.long, device=device)
    object_node_tensor = torch.tensor(object_nodes, dtype=torch.long, device=device)
    family_scores = model.family_head(hidden)
    object_inputs = torch.cat((hidden[object_graph_tensor], nodes[object_node_tensor]), 1)
    object_scores = model.object_head(object_inputs).squeeze(-1)
    family_probabilities = (
        grouped_log_softmax(
            family_scores[family_graphs.to(device), family_indices.to(device)],
            family_graphs.to(device),
            len(action_lists),
        )
        .exp()
        .cpu()
        .tolist()
    )
    object_probabilities = (
        grouped_log_softmax(object_scores, object_families.to(device), len(family_indices))
        .exp()
        .cpu()
        .tolist()
    )
    families: list[list[int]] = [[] for _ in action_lists]
    # There is one object group per representative; several can share a node.
    objects: list[list[int]] = [[] for _ in graph_rows]
    plans: list[list[int]] = [[] for _ in representative_rows]
    for index, graph in enumerate(graph_rows):
        families[graph].append(index)
    for index, parent in enumerate(family_rows):
        objects[parent].append(index)
    for index, parent in enumerate(candidate_rows):
        plans[parent].append(index)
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
        indices = [index - offsets[graph] for index in plans[selected_object]]
        local_actions.append([action_lists[graph][index] for index in indices])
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
