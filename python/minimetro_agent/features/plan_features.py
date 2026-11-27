"""Prepare public command and route tensors independently of model parameters."""

import torch

from minimetro_agent.features.actions import (
    action_aggregates,
    action_context,
    action_features,
    preview,
)
from minimetro_agent.features.graph import adjacent_stops
from minimetro_agent.features.plans import commands, object_key


def plan_features(observation, actions, identity):
    from minimetro_agent.engine.native import native_module

    native = native_module()
    if all(item.get("type") == "plan" for item in actions):
        buffers = native.plan_features(observation, actions, identity)
        columns = {"descriptors": 36, "segment_positions": 2, "durations": 3, "costs": 4}
        result = {}
        for name, buffer in buffers.items():
            dtype = torch.float32 if name in columns else torch.long
            value = torch.frombuffer(buffer, dtype=dtype) if buffer else torch.empty(0, dtype=dtype)
            result[name] = value.reshape(-1, columns[name]) if name in columns else value
        return result
    return reference_plan_features(observation, actions, identity)


def reference_plan_features(observation, actions, identity):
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
            pairs = [
                (identity[("station", a)], identity[("station", b)])
                for a, b in adjacent_stops(action.get("stops", []), action.get("closed", False))
                if ("station", a) in identity and ("station", b) in identity
            ]
            if pairs:
                starts, ends = zip(*pairs)
                segment_starts.extend(starts)
                segment_ends.extend(ends)
                segment_positions.extend(
                    (i / len(pairs), (i + 1) / len(pairs)) for i in range(len(pairs))
                )
                segment_commands.extend([len(descriptors)] * len(pairs))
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
    return result
