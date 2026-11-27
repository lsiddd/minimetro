"""Prepare public command and route tensors independently of model parameters."""

from collections import Counter

import torch

from minimetro_agent.features.actions import (
    action_aggregates,
    action_context,
    action_features,
    adjacent_stops,
    preview,
)
from minimetro_agent.features.plans import commands, object_key


def plan_features(observation, actions, identity, *, route_context=False):
    """Optionally count public chord crossings, direct demand, transfers and excess tunnels.

    Use the final routes of all affected lines. Count each waiting passenger and
    transfer station once, even when a compound command touches both lines.
    Offscreen stops leave gaps in the geometry. Crossings approximate the game's
    rounded tracks with straight segments between visible endpoints.
    """
    from minimetro_agent.engine.native import native_module

    native = native_module()
    if all(item.get("type") == "plan" for item in actions):
        buffers = native.plan_features(observation, actions, identity, route_context=route_context)
        columns = {
            "descriptors": 36,
            "segment_positions": 2,
            "durations": 3,
            "costs": 4,
            "route_context": 4,
        }
        result = {}
        for name, buffer in buffers.items():
            dtype = torch.float32 if name in columns else torch.long
            value = torch.frombuffer(buffer, dtype=dtype) if buffer else torch.empty(0, dtype=dtype)
            result[name] = value.reshape(-1, columns[name]) if name in columns else value
        return result
    return reference_plan_features(observation, actions, identity, route_context=route_context)


def _crossing(left, right):
    a, b = left
    c, d = right
    if {a["id"], b["id"]} & {c["id"], d["id"]}:
        return False
    ux, uy = b.get("x", 0) - a.get("x", 0), b.get("y", 0) - a.get("y", 0)
    vx, vy = d.get("x", 0) - c.get("x", 0), d.get("y", 0) - c.get("y", 0)
    dx, dy = c.get("x", 0) - a.get("x", 0), c.get("y", 0) - a.get("y", 0)
    denominator = ux * vy - uy * vx
    return (
        abs(denominator) >= 0.00001
        and 0 <= (dx * vy - dy * vx) / denominator <= 1
        and 0 <= (dx * uy - dy * ux) / denominator <= 1
    )


def _reference_route_context(observation, candidate, stations):
    lines = {
        line["index"]: (line["stops"], line.get("closed", False))
        for line in observation.get("lines", [])
    }
    train_lines = {t["id"]: t["line"] for t in observation.get("trains", [])}
    affected = set()
    for action in commands(candidate):
        if "line" in action:
            affected.add(action["line"])
        for key in ("train", "target"):
            if action.get(key) in train_lines:
                affected.add(train_lines[action[key]])
        if action["type"] == "set_line":
            lines[action["line"]] = (action["stops"], action.get("closed", False))
        elif action["type"] == "move_train":
            train_lines[action["train"]] = action["line"]
        elif action["type"] == "install_interchange" and action["station"] in stations:
            affected.update(
                line for line, (stops, _) in lines.items() if action["station"] in stops
            )

    crossings = 0
    passengers: set[tuple[int, int]] = set()
    transfers: set[int] = set()
    for line in affected & lines.keys():
        stops, closed = lines[line]
        edges = [
            (stations[a], stations[b])
            for a, b in adjacent_stops(stops, closed)
            if a in stations and b in stations
        ]
        crossings += sum(
            _crossing(left, right) for i, left in enumerate(edges) for right in edges[i + 1 :]
        )
        visible = stations.keys() & stops
        shapes = Counter(stations[n].get("shape", "") for n in visible)
        for n in visible:
            origin = stations[n]
            passengers.update(
                (n, i)
                for i, dest in enumerate(origin.get("queue", []))
                if shapes[dest] > int(origin.get("shape", "") == dest)
            )
            if any(n in others for index, (others, _) in lines.items() if index != line):
                transfers.add(n)
    cost = candidate.get("public_cost", {})
    free = cost.get("tunnel_budget", observation.get("stock", {}).get("tunnels", 0))
    excess = max(0, cost.get("estimated_additional_tunnels", 0) - free)
    return [crossings, len(passengers), len(transfers), excess]


def reference_plan_features(observation, actions, identity, *, route_context=False):
    descriptors: list[list[float]] = []
    command_sources, source_commands, command_plan, command_position = [], [], [], []
    segment_starts: list[int] = []
    segment_ends: list[int] = []
    segment_positions: list[tuple[float, float]] = []
    segment_commands = []
    durations, costs, objects = [], [], []
    root_context = action_context(observation)
    root_stations = {station["id"]: station for station in observation.get("stations", [])}
    feature_cache, preview_cache = {}, {}
    contexts: dict[tuple[int, ...], tuple] = {(): root_context}
    aggregates: dict[tuple[int, ...], tuple] = {(): action_aggregates(root_stations, root_context)}
    for plan_index, candidate in enumerate(actions):
        current = observation
        prefix: tuple[int, ...] = ()
        objects.append(identity.get(object_key(candidate), identity[("global", 0)]))
        duration = candidate.get("duration", 1)
        durations.append([float(duration == value) for value in (1, 2, 4)])
        cost = candidate.get("public_cost", {})
        costs.append(
            [
                cost.get("estimated_additional_tunnels", cost.get("estimated_tunnels", 0)) / 8,
                cost.get("tunnel_budget", 0) / 8,
                float(cost.get("complete_geometry", False)),
                float(bool(cost)),
            ]
        )
        plan_commands = commands(candidate)
        for position, action in enumerate(plan_commands):
            if position >= 3:
                raise ValueError("a plan may contain at most three commands")
            keys = [
                ("line", action.get("line")),
                ("station", action.get("station")),
                ("train", action.get("train")),
                ("train", action.get("target")),
            ]
            keys += [("station", stop) for stop in action.get("stops", [])]
            indices = [identity[key] for key in keys if key in identity]
            indices = indices or [identity[("global", 0)]]
            command_sources.extend(indices)
            source_commands.extend([len(descriptors)] * len(indices))
            pairs = adjacent_stops(action.get("stops", []), action.get("closed", False))
            for i, (a, b) in enumerate(pairs):
                if ("station", a) in identity and ("station", b) in identity:
                    segment_starts.append(identity[("station", a)])
                    segment_ends.append(identity[("station", b)])
                    segment_positions.append((i / len(pairs), (i + 1) / len(pairs)))
                    segment_commands.append(len(descriptors))
            path = (*prefix, id(action))
            if path not in feature_cache:
                if prefix not in contexts:
                    contexts[prefix] = action_context(current)
                    aggregates[prefix] = action_aggregates(root_stations, contexts[prefix])
                feature_cache[path] = action_features(
                    current,
                    action,
                    stations=root_stations,
                    context=contexts[prefix],
                    aggregates=aggregates[prefix],
                )
            descriptors.append(feature_cache[path])
            command_plan.append(plan_index)
            command_position.append(position)
            if position + 1 < len(plan_commands):
                if path not in preview_cache:
                    preview_cache[path] = preview(current, action, isolate=False)
                current = preview_cache[path]
            prefix = path
    floats = {
        "descriptors": descriptors,
        "segment_positions": segment_positions,
        "durations": durations,
        "costs": costs,
    }
    integers = {
        "command_sources": command_sources,
        "source_commands": source_commands,
        "command_plan": command_plan,
        "command_position": command_position,
        "segment_starts": segment_starts,
        "segment_ends": segment_ends,
        "segment_commands": segment_commands,
        "objects": objects,
    }
    result = {
        **{name: torch.tensor(values, dtype=torch.long) for name, values in integers.items()},
        **{name: torch.tensor(values, dtype=torch.float32) for name, values in floats.items()},
    }
    result["segment_positions"] = result["segment_positions"].reshape(-1, 2)
    if route_context:
        rows = [_reference_route_context(observation, plan, root_stations) for plan in actions]
        result["route_context"] = torch.tensor(rows, dtype=torch.float32).reshape(-1, 4)
    return result
