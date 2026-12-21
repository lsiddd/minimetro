"""Terminal-return search directions derived from an already trained attention network."""

import numpy as np
import torch


def directions(model):
    """Use SVD of the learned weights. Directions have no game-specific scoring rule."""
    changes = []
    for index in range(8):
        bias = torch.zeros_like(model.family.bias)
        bias[index] = 0.9
        changes.append(("family.bias", bias))
    state = model.state_dict()
    for name, param in model.named_parameters():
        if name.startswith("q.") and name.endswith(".weight"):
            u, s, v = torch.linalg.svd(param.detach(), full_matrices=False)
            for row, col in ((0, 0), (1, 1), (0, 1), (1, 0)):
                changes.append((name, 0.8 * s[row] * torch.outer(u[:, row], v[col])))
        if name in ("pairs.2.weight", "vehicle.2.weight"):
            u, _, _ = torch.linalg.svd(state[name.replace(".2.", ".0.")], full_matrices=False)
            changes.extend((name, u[:, j][None] * 0.8) for j in range(4))
        if name.startswith("blocks.") and name.endswith("attention.in_proj_weight"):
            width = param.shape[1]
            for chunk in range(3):
                band = slice(chunk * width, (chunk + 1) * width)
                u, s, v = torch.linalg.svd(param[band].detach(), full_matrices=False)
                for col in (0, 1):
                    delta = torch.zeros_like(param)
                    delta[band] = 0.18 * s[0] * torch.outer(u[:, 0], v[col])
                    changes.append((name, delta))
    return changes


def trajectory_directions(parent, reference):
    """Joint changes actually made by PPO, grouped so related weights can move together."""
    if set(parent) != set(reference) or any(parent[k].shape != reference[k].shape for k in parent):
        raise ValueError("a PPO trajectory needs matching network parameters")
    grouped: dict[str, dict[str, torch.Tensor]] = {}
    for name, value in parent.items():
        parts = name.split(".")
        if parts[0] == "value":
            continue
        if parts[0] == "blocks":
            group = ".".join(parts[:2])
        elif parts[0] in ("q", "k", "ctx"):
            group = "pointer." + parts[1]
        elif parts[0] in ("family", "kinds", "offer"):
            group = "family-and-upgrade"
        elif parts[0] in ("input", "norm"):
            group = "input-and-norm"
        else:
            group = parts[0]
        delta = value.detach() - reference[name].detach()
        if torch.count_nonzero(delta):
            grouped.setdefault(group, {})[name] = delta
    return [("trajectory." + group, terms) for group, terms in grouped.items()]


@torch.no_grad()
def install(model, parent, basis, vector):
    model.load_state_dict(parent)
    params = dict(model.named_parameters())
    for (name, delta), x in zip(basis, vector, strict=True):
        if isinstance(delta, dict):
            for key, value in delta.items():
                params[key].add_(value, alpha=float(x))
        else:
            params[name].add_(delta, alpha=float(x))


def sample_population(rng, mean, std, count):
    if count < 4 or count % 2:
        raise ValueError("population must be even and at least four")
    z = rng.normal(size=(count // 2, len(mean)))
    return mean + np.concatenate([z, -z]) * std


def select_parents(scores, population, mean, std):
    """Rank relative to the other candidates that played exactly the same cities."""
    relative = ((scores - scores.mean(0)) / np.maximum(scores.std(0), 15.0)).mean(1)
    ids = np.argsort(-relative, kind="stable")[: max(2, len(population) // 4)]
    elite = population[ids]
    return (
        ids,
        0.45 * mean + 0.55 * elite.mean(0),
        np.maximum(0.15, 0.84 * std + 0.16 * elite.std(0)),
    )
