"""A proposal grammar, not an alternative implementation of game validation.

Rust validates every proposal. Uniform catalog sampling gives every station an
opportunity without encoding a route strategy in the learned agent.
"""

from __future__ import annotations

import copy
import json
import math
import random

from minimetro_agent.contracts import Action, Observation

ACTION_TYPES = (
    "wait",
    "set_line",
    "deploy_train",
    "recall_train",
    "attach_carriage",
    "move_train",
    "move_carriage",
    "install_interchange",
    "choose_upgrade",
)
UPGRADE_TYPES = ("line", "carriage", "tunnels", "interchange", "locomotives", "shinkansen")


def adjacent_stops(stops, closed=False):
    """Form adjacency before resolving visible nodes; unknown stops are gaps."""
    pairs = list(zip(stops, stops[1:]))
    if closed and len(stops) > 2:
        pairs.append((stops[-1], stops[0]))
    return pairs


def action_key(action: Action) -> str:
    return json.dumps(action, sort_keys=True, separators=(",", ":"))


def catalog(observation: Observation, *, limit: int = 128, seed: int | None = None) -> list[Action]:
    """Sample atomic actions from the same public grammar as learned multi-action plans."""
    from minimetro_agent.engine.native import native_module

    rng = random.Random(int(observation.get("tick", 0)) if seed is None else seed)
    return native_module().action_catalog(observation, limit, rng.getstate()[1])


def preview(observation: Observation, action: Action, *, isolate=True) -> Observation:
    """Update proposal grammar, never score returns.

    Feature extraction can use ``isolate=False``: copy only changed containers,
    sharing all untouched data read-only. The default retains an isolated copy.
    """
    value = copy.deepcopy(observation) if isolate else dict(observation)
    kind = action["type"]
    stock = dict(value.get("stock", {}))
    value["stock"] = stock
    if kind == "set_line":
        lines = [
            dict(line) if line["index"] == action["line"] else line
            for line in value.get("lines", [])
        ]
        value["lines"] = lines
        target = next((line for line in lines if line["index"] == action["line"]), None)
        if target is None:
            target = {"index": action["line"]}
            lines.append(target)
        target.update(stops=action["stops"], closed=action.get("closed", False))
    elif kind == "deploy_train":
        stock["locomotives"] = max(0, stock.get("locomotives", 0) - 1)
    elif kind == "attach_carriage":
        stock["carriages"] = max(0, stock.get("carriages", 0) - 1)
    elif kind == "install_interchange":
        stock["interchanges"] = max(0, stock.get("interchanges", 0) - 1)
        value["stations"] = [
            {**station, "interchange": True} if station["id"] == action["station"] else station
            for station in value.get("stations", [])
        ]
    return value


def action_features(
    observation: Observation,
    action: Action,
    *,
    stations=None,
    context=None,
    aggregates=None,
) -> list[float]:
    features = [float(action["type"] == kind) for kind in ACTION_TYPES] + [0.0] * 11
    features[9] = float(action.get("line", 0)) / 7
    features[10] = float(action.get("closed", False))
    stops = action.get("stops", [])
    features[11] = len(stops) / 32
    if stations is None:
        stations = {station["id"]: station for station in observation.get("stations", [])}
    route = [stations[station] for station in stops if station in stations]
    if stops:
        first, last = stations.get(stops[0]), stations.get(stops[-1])
        if first is not None:
            features[12:14] = [first["x"] / 1000, first["y"] / 1000]
        if last is not None:
            features[14:16] = [last["x"] / 1000, last["y"] / 1000]
        features[16] = (
            sum(
                math.hypot(stations[a]["x"] - stations[b]["x"], stations[a]["y"] - stations[b]["y"])
                for a, b in adjacent_stops(stops, action.get("closed", False))
                if a in stations and b in stations
            )
            / 2000
        )
    target = stations.get(action.get("station"))
    if target:
        features[17] = len(target.get("queue", [])) / 24
        features[18] = float(target.get("pressure", 0))
    if action["type"] == "choose_upgrade":
        offers = observation.get("upgrade_offers") or []
        index = action.get("index", 0)
        if isinstance(index, int) and 0 <= index < len(offers):
            offered = str(offers[index]).lower()
            # Route coordinate slots are unused for upgrade actions. Encode
            # the actual offered resource as well as its displayed position.
            features[12:18] = [float(offered == kind) for kind in UPGRADE_TYPES]
    features[19] = float(action.get("index", 0)) / 4
    context = action_context(observation) if context is None else context
    lines, fleets, covered, served = context
    previous = lines.get(action.get("line"), {}).get("stops", [])
    if aggregates is None:
        other = {
            stop
            for index, line in lines.items()
            if index != action.get("line")
            for stop in line.get("stops", [])
        }
        queued = sum(len(value.get("queue", [])) for value in stations.values())
        pressure = max((value.get("pressure", 0) for value in stations.values()), default=0)
    else:
        queued, pressure, other_lines = aggregates
        other = other_lines.get(action.get("line"), covered)
    features.extend(
        [
            fleets.get(action.get("line"), 0) / 8,
            len(previous) / 32,
            (len(stops) - len(previous)) / 32 if action["type"] == "set_line" else 0.0,
            len({value.get("shape") for value in route}) / 10,
            len((set(stops) - covered) & stations.keys()) / max(1, len(stations)),
            len((set(previous) - set(stops) - other) & stations.keys()) / max(1, len(stations))
            if action["type"] == "set_line"
            else 0.0,
            sum(len(value.get("queue", [])) for value in route) / 96,
            max((value.get("pressure", 0) for value in route), default=0),
            len(covered & stations.keys()) / max(1, len(stations)),
            len(served & stations.keys()) / max(1, len(stations)),
            queued / 96,
            pressure,
            len(observation.get("trains", [])) / 8,
            observation.get("stock", {}).get("locomotives", 0) / 8,
            len(stations) / 32,
            float(observation.get("elapsed_seconds", 0)) / 600,
        ]
    )
    return features


def action_aggregates(stations, context):
    """Observation totals and other-line coverage shared by all its commands."""
    lines = context[0]
    other_lines = {
        excluded: {
            stop
            for index, line in lines.items()
            if index != excluded
            for stop in line.get("stops", [])
        }
        for excluded in lines
    }
    return (
        sum(len(value.get("queue", [])) for value in stations.values()),
        max((value.get("pressure", 0) for value in stations.values()), default=0),
        other_lines,
    )


def action_context(observation):
    """Public relational counts shared by every proposal in one catalog."""
    lines = {line["index"]: line for line in observation.get("lines", [])}
    fleets: dict[int, int] = {}
    for train in observation.get("trains", []):
        fleets[train["line"]] = fleets.get(train["line"], 0) + 1
    covered = {stop for line in lines.values() for stop in line.get("stops", [])}
    served = {
        stop
        for index, line in lines.items()
        if fleets.get(index, 0)
        for stop in line.get("stops", [])
    }
    return lines, fleets, covered, served
