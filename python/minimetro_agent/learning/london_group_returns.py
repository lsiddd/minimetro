"""Use other full trajectories from the same training city as a terminal-return baseline."""

import numpy as np


def training_seeds(rng, games, group_size):
    if group_size < 1 or games % group_size:
        raise ValueError("each fresh training city needs a complete group of games")
    unique = rng.integers(4_000_000, 2**40, size=games // group_size)
    if len(set(unique.tolist())) != len(unique):
        raise ValueError("duplicated independent training city")
    return np.repeat(unique, group_size).tolist()


def leave_one_out_returns(rows, group_size):
    if group_size < 2 or len(rows) % group_size:
        raise ValueError("at least two complete trajectories per city are required")
    result = []
    for start in range(0, len(rows), group_size):
        g = rows[start : start + group_size]
        if (
            len({v["seed"] for v in g}) != 1
            or g[0]["seed"] < 4_000_000
            or any(not v["terminal"] or v["start_tick"] != 0 for v in g)
        ):
            raise ValueError("training groups must share a fresh complete training city")
        scores = np.asarray([v["score"] for v in g], dtype=np.float64)
        result.extend((scores - (scores.sum() - scores) / (group_size - 1)).tolist())
    return np.asarray(result)
