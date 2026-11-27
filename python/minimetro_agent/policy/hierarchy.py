"""Legal catalog grouping shared by the actor, sampler and PPO likelihood."""

from itertools import accumulate
from typing import NamedTuple

import torch

from minimetro_agent.features.plans import FAMILIES, family, object_key


def grouped_log_softmax(values, groups, count):
    """Independent stable normalizations without one autograd graph per group."""
    maxima = values.new_full((count,), -torch.inf).scatter_reduce_(
        0, groups, values.detach(), reduce="amax", include_self=True
    )
    shifted = values - maxima[groups]
    totals = values.new_zeros(count).index_add(0, groups, shifted.exp())
    return shifted - totals[groups].log()


def action_groups(actions):
    groups: dict[str, dict[tuple[str, int], list[int]]] = {}
    for index, action in enumerate(actions):
        objects = groups.setdefault(family(action), {})
        objects.setdefault(object_key(action), []).append(index)
    return groups


class CatalogHierarchy(NamedTuple):
    family_graphs: torch.Tensor
    family_indices: torch.Tensor
    object_families: torch.Tensor
    candidate_objects: torch.Tensor
    representatives: torch.Tensor
    sizes: list[int]
    object_keys: tuple[tuple[str, int], ...]
    plan_indices: list[list[int]]

    @property
    def offsets(self):
        return list(accumulate(self.sizes, initial=0))[:-1]

    @property
    def object_graphs(self):
        return self.family_graphs[self.object_families]

    def object_embeddings(self, encoded):
        nodes, identities, _ = encoded
        indices = []
        for graph, key in zip(self.object_graphs.tolist(), self.object_keys):
            identity = identities[graph]
            indices.append(identity.get(key, identity[("global", 0)]))
        return nodes.index_select(0, torch.tensor(indices, device=nodes.device))

    def to(self, device):
        if self.family_graphs.device == device:
            return self
        return CatalogHierarchy(
            self.family_graphs.to(device),
            self.family_indices.to(device),
            self.object_families.to(device),
            self.candidate_objects.to(device),
            self.representatives.to(device),
            self.sizes,
            self.object_keys,
            self.plan_indices,
        )


def catalog_hierarchy(action_lists):
    family_graphs: list[int] = []
    family_indices = []
    object_families: list[int] = []
    object_representatives, candidate_objects, object_keys = [], [], []
    plan_indices = []
    sizes, offset = [], 0
    for graph_index, actions in enumerate(action_lists):
        if not actions:
            raise ValueError("each observation needs at least one candidate action")
        groups = action_groups(actions)
        local_objects = [0] * len(actions)
        for kind, grouped_objects in groups.items():
            family_index = len(family_graphs)
            family_graphs.append(graph_index)
            family_indices.append(FAMILIES.index(kind))
            for key, indices in grouped_objects.items():
                object_keys.append(key)
                plan_indices.append(indices)
                object_index = len(object_families)
                object_families.append(family_index)
                object_representatives.append(offset + indices[0])
                for index in indices:
                    local_objects[index] = object_index
        candidate_objects.extend(local_objects)
        sizes.append(len(actions))
        offset += len(actions)
    return CatalogHierarchy(
        torch.tensor(family_graphs, dtype=torch.long),
        torch.tensor(family_indices, dtype=torch.long),
        torch.tensor(object_families, dtype=torch.long),
        torch.tensor(candidate_objects, dtype=torch.long),
        torch.tensor(object_representatives, dtype=torch.long),
        sizes,
        tuple(object_keys),
        plan_indices,
    )
