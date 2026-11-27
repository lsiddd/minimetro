"""Public, policy-independent prediction targets and action/outcome memory."""

from __future__ import annotations

import math
from collections import Counter

from minimetro_agent.contracts import rejected
from minimetro_agent.features.actions import ACTION_TYPES
from minimetro_agent.features.graph import SHAPES, queue_shapes
from minimetro_agent.features.plans import as_plan

CONTEXT_DIM = 32
SUMMARY_DIM = 32


def symlog(value):
    return math.copysign(math.log1p(abs(value)), value)


def state_summary(observation):
    """No score, seed, IDs or private clocks in the auxiliary representation."""
    stations = observation.get("stations", [])
    trains = observation.get("trains", [])
    counts = Counter(shape for row in stations for shape in queue_shapes(row.get("queue", [])))
    onboard = Counter(shape for row in trains for shape in queue_shapes(row.get("passengers", [])))
    covered = {stop for row in observation.get("lines", []) for stop in row.get("stops", [])}
    stock = observation.get("stock", {})
    result = [symlog(counts[shape]) / 4 for shape in SHAPES]
    result += [symlog(onboard[shape]) / 4 for shape in SHAPES]
    pressure = [float(row.get("pressure", 0)) for row in stations]
    result += [
        symlog(len(stations)) / 4,
        symlog(len(trains)) / 3,
        max(pressure, default=0),
        sum(pressure) / max(1, len(pressure)),
        sum(station["id"] in covered for station in stations) / max(1, len(stations)),
        sum(bool(row.get("interchange")) for row in stations) / max(1, len(stations)),
    ]
    result += [
        symlog(stock.get(name, 0)) / 3
        for name in ("locomotives", "carriages", "tunnels", "interchanges", "unlocked_lines")
    ]
    result += [float(bool(observation.get("terminal")))]
    return result


def transition_context(before, executed_plan, after, outcomes, ticks):
    result = [0.0] * CONTEXT_DIM
    for action in executed_plan.get("actions", []):
        if action.get("type") in ACTION_TYPES:
            result[ACTION_TYPES.index(action["type"])] += 1 / 3
    if outcomes is not None:
        refused = rejected(outcomes)
        result[9:12] = [float(not refused), float(refused), 1.0]
    result[12:15] = [
        min(ticks / 240, 4),
        math.log1p(ticks) / 8,
        symlog(float(after.get("score", 0)) - float(before.get("score", 0))) / 4,
    ]
    a, b = state_summary(before), state_summary(after)
    result[15] = sum(b[:10]) - sum(a[:10])
    result[16] = b[22] - a[22]
    result[17] = b[20] - a[20]
    result[18:28] = [y - x for x, y in zip(a[:10], b[:10])]
    result[28] = b[21] - a[21]
    result[29] = float(bool(after.get("upgrade_offers")))
    result[30] = float(bool(after.get("terminal")))
    result[31] = float(ticks > 0)
    return result


def following_context(before, candidate, after, outcomes, ticks):
    """Build the same causal input in collection, deployment and replay."""
    return {
        "schema_version": 2,
        "transition": transition_context(before, as_plan(candidate), after, outcomes, ticks),
        "previous_observation": before,
        "previous_candidate": candidate,
    }


def reachable_shapes(observation):
    """Structural reachability is distinct from frequency/capacity of service."""
    stations = {row["id"]: row for row in observation.get("stations", [])}
    parent = {identity: identity for identity in stations}

    def find(identity):
        while parent[identity] != identity:
            parent[identity] = parent[parent[identity]]
            identity = parent[identity]
        return identity

    for line in observation.get("lines", []):
        # The route exposes offscreen IDs. They can join two lines even when
        # the shape or coordinates of their shared station are unavailable.
        stops = line.get("stops", [])
        for stop in stops:
            parent.setdefault(stop, stop)
        for stop in stops[1:]:
            parent[find(stop)] = find(stops[0])
    shapes: dict[int, set[str]] = {}
    for identity, station in stations.items():
        shapes.setdefault(find(identity), set()).add(str(station.get("shape", "")).lower())
    return {identity: shapes[find(identity)] for identity in stations}
