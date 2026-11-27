"""Independent Python reference for native plan-catalog regression tests."""

import json
import random
from collections import defaultdict

from minimetro_agent.contracts import Action, plan
from minimetro_agent.features.plans import as_plan, commands, key, object_key

GRAMMAR_VERSION = 1


def reference_atomic_catalog(observation, *, limit=128, seed=None):
    offers = observation.get("upgrade_offers") or []
    if offers:
        return [{"type": "choose_upgrade", "index": index} for index in range(len(offers))]
    if observation.get("terminal"):
        return [{"type": "wait"}]
    stock = observation.get("stock", {})
    stations = sorted(observation.get("stations", []), key=lambda value: value["id"])
    station_ids = [station["id"] for station in stations]
    rng = random.Random(int(observation.get("tick", 0)) if seed is None else seed)
    if len(station_ids) > 64:
        station_ids = rng.sample(station_ids, 64)
    lines = sorted(observation.get("lines", []), key=lambda value: value["index"])
    unlocked = stock.get("unlocked_lines", 3)
    lines = [line for line in lines if line["index"] < unlocked]
    if not lines:
        lines = [{"index": index, "stops": [], "closed": False} for index in range(unlocked)]
    trains = observation.get("trains", [])
    groups: dict[str, list[Action]] = {}
    seen: dict[str, int] = {}

    def add(action):
        kind = action["type"]
        values = groups.setdefault(kind, [])
        seen[kind] = seen.get(kind, 0) + 1
        if len(values) < limit:
            values.append(action)
        else:
            index = rng.randrange(seen[kind])
            if index < limit:
                values[index] = action

    for line in lines:
        index, stops = line["index"], line.get("stops", [])
        if len(stops) < 2:
            for first_index, first in enumerate(station_ids):
                for second in station_ids[first_index + 1 :]:
                    add(
                        {
                            "type": "set_line",
                            "line": index,
                            "stops": [first, second],
                            "closed": False,
                        }
                    )
        else:
            for station in station_ids:
                if station not in stops:
                    offsets = list(range(len(stops) + 1))
                    if len(offsets) > 16:
                        offsets = rng.sample(offsets, 16)
                    for offset in offsets:
                        route = stops[:offset] + [station] + stops[offset:]
                        add(
                            {
                                "type": "set_line",
                                "line": index,
                                "stops": route,
                                "closed": line.get("closed", False),
                            }
                        )
            if len(stops) > 2:
                offsets = list(range(len(stops)))
                if len(offsets) > 16:
                    offsets = rng.sample(offsets, 16)
                for offset in offsets:
                    add(
                        {
                            "type": "set_line",
                            "line": index,
                            "stops": stops[:offset] + stops[offset + 1 :],
                            "closed": line.get("closed", False),
                        }
                    )
                add(
                    {
                        "type": "set_line",
                        "line": index,
                        "stops": list(stops),
                        "closed": not line.get("closed", False),
                    }
                )
            add(
                {
                    "type": "set_line",
                    "line": index,
                    "stops": list(reversed(stops)),
                    "closed": line.get("closed", False),
                }
            )
            if stock.get("locomotives", 0) > 0:
                add({"type": "deploy_train", "line": index})
            if any(train.get("line") == index for train in trains):
                add({"type": "recall_train", "line": index})
                if stock.get("carriages", 0) > 0:
                    add({"type": "attach_carriage", "line": index})
            for train in trains:
                if train.get("line") != index:
                    add({"type": "move_train", "train": train["id"], "line": index})
    if stock.get("interchanges", 0) > 0:
        for station in stations:
            if not station.get("interchange"):
                add({"type": "install_interchange", "station": station["id"]})
    for train in trains:
        for carriage in range(1, train.get("carriages", 0) + 1):
            for target in trains:
                if target["id"] != train["id"]:
                    add(
                        {
                            "type": "move_carriage",
                            "train": train["id"],
                            "index": carriage,
                            "target": target["id"],
                        }
                    )
    # Round-robin across action types avoids an O(n^3) route catalog crowding out
    # fleet decisions. Shuffle only for proposal coverage, never by score/distance.
    for values in groups.values():
        rng.shuffle(values)
    result = [{"type": "wait"}]
    while groups and len(result) < limit:
        for kind in list(groups):
            values = groups[kind]
            result.append(values.pop())
            if not values:
                del groups[kind]
            if len(result) >= limit:
                break
    return result


def public_valid(observation, actions):
    """Reject only violations decidable from the public command grammar.

    Vehicle lifecycle flags and occupied old rails are intentionally absent.
    Native validation remains authoritative for uncertain resource constraints.
    """
    if not 1 <= len(actions) <= 3:
        return False
    known = {row["id"] for row in observation.get("stations", [])}
    known.update(stop for line in observation.get("lines", []) for stop in line.get("stops", []))
    unlocked = observation.get("stock", {}).get("unlocked_lines", 3)
    return _public_valid(actions, known, unlocked)


def _public_valid(actions, known, unlocked):
    for action in actions:
        if action.get("type") == "set_line":
            stops = action.get("stops", [])
            if (
                len(stops) == 1
                or len(set(stops)) != len(stops)
                or not set(stops) <= known
                or (action.get("closed", False) and len(stops) < 3)
                or not 0 <= action.get("line", -1) < unlocked
            ):
                return False
    return True


def reference_plan_catalog(observation, *, limit=192, seed=None):
    if limit < 3:
        raise ValueError("plan catalog needs at least three slots")
    rng = random.Random(int(observation.get("tick", 0)) if seed is None else seed)
    groups, seen, proposal_keys = defaultdict(list), set(), {}
    lines = {row["index"]: row for row in observation.get("lines", [])}
    stations = sorted(row["id"] for row in observation.get("stations", []))
    stock = observation.get("stock", {})
    trains = observation.get("trains", [])
    known = set(stations).union(stop for line in lines.values() for stop in line.get("stops", []))
    unlocked = stock.get("unlocked_lines", 3)

    def add(actions, kind, duration=1):
        candidate = {
            "type": "plan",
            "actions": actions,
            "family": kind,
            "duration": duration,
            "grammar_version": GRAMMAR_VERSION,
        }
        identity = key(candidate)
        if identity in seen or not _public_valid(actions, known, unlocked):
            return
        seen.add(identity)
        proposal_keys[id(candidate)] = identity
        groups[(kind, object_key(candidate))].append(candidate)

    if observation.get("terminal"):
        return [
            {
                "type": "plan",
                "actions": [{"type": "wait"}],
                "family": "wait",
                "duration": 1,
                "grammar_version": GRAMMAR_VERSION,
            }
        ]
    if observation.get("upgrade_offers"):
        for index in range(len(observation["upgrade_offers"])):
            add([{"type": "choose_upgrade", "index": index}], "choose_upgrade")
        return [value for values in groups.values() for value in values]
    for duration in (1, 2, 4):
        add([{"type": "wait"}], "wait", duration)
    for action in reference_atomic_catalog(observation, limit=max(limit * 2, 256), seed=seed):
        kind = action["type"]
        if kind == "wait":
            continue
        if kind == "set_line":
            previous = lines.get(action["line"], {})
            before, after = previous.get("stops", []), action["stops"]
            # Removing one stop from a three-stop ring opens it.
            if len(after) < 3:
                action = {**action, "closed": False}
            kind = (
                "extend"
                if len(after) > len(before)
                else "remove"
                if len(after) < len(before)
                else "close"
                if action.get("closed") != previous.get("closed", False)
                else "reorder"
            )
        add([action], kind)
    for index, line in sorted(lines.items()):
        stops = line.get("stops", [])
        if len(stops) < 2:
            continue

        def edit(route, closed=None):
            return {
                "type": "set_line",
                "line": index,
                "stops": route,
                "closed": bool(line.get("closed", False) if closed is None else closed)
                and len(route) >= 3,
            }

        add([edit([], False)], "clear")
        offsets = list(range(len(stops)))
        if len(offsets) > 16:
            offsets = sorted(rng.sample(offsets, 16))
        replacements = [station for station in stations if station not in stops]
        if len(replacements) > 32:
            replacements = sorted(rng.sample(replacements, 32))
        for offset in offsets:
            for station in replacements:
                add([edit(stops[:offset] + [station] + stops[offset + 1 :])], "replace")
            for other in offsets:
                if other <= offset:
                    continue
                swapped = list(stops)
                swapped[offset], swapped[other] = swapped[other], swapped[offset]
                add([edit(swapped)], "reorder")
                if other > offset + 1:
                    add(
                        [
                            edit(
                                stops[:offset]
                                + list(reversed(stops[offset : other + 1]))
                                + stops[other + 1 :]
                            )
                        ],
                        "reorder",
                    )
        # Move a station between lines without requiring a harmful intervening
        # transport step. Every command still passes normal engine validation.
        if len(stops) > 2:
            for target_index, target in sorted(lines.items()):
                target_stops = target.get("stops", [])
                if target_index == index or len(target_stops) < 2:
                    continue
                for offset in offsets:
                    station = stops[offset]
                    if station in target_stops:
                        continue
                    insertion_points = sorted({0, len(target_stops), len(target_stops) // 2})
                    for position in insertion_points:
                        add(
                            [
                                edit(stops[:offset] + stops[offset + 1 :]),
                                {
                                    "type": "set_line",
                                    "line": target_index,
                                    "stops": target_stops[:position]
                                    + [station]
                                    + target_stops[position:],
                                    "closed": target.get("closed", False),
                                },
                            ],
                            "transfer_stop",
                        )
    # Combine building a route and supplying its first vehicle. Limit candidates
    # per group before this expansion to bound generation cost on larger cities.
    route_candidates = [
        item
        for (kind, _), values in list(groups.items())
        if kind in {"extend", "replace"}
        for item in values[:32]
    ]
    for candidate in route_candidates:
        action = commands(candidate)[0]
        index = action["line"]
        if stock.get("locomotives", 0) > 0:
            add([action, {"type": "deploy_train", "line": index}], "route_fleet")
        for train in trains[:16]:
            if train.get("line") != index:
                add(
                    [action, {"type": "move_train", "train": train["id"], "line": index}],
                    "route_fleet",
                )
    # Stable candidates plus a coverage sample; balance both operation and object.
    # Randomness changes support, never the native meaning of an action.
    for values in groups.values():
        values.sort(key=lambda candidate: proposal_keys[id(candidate)])
        stable = values[: max(1, min(4, len(values) // 2))]
        remainder = values[len(stable) :]
        rng.shuffle(remainder)
        values[:] = stable + remainder
    by_family = defaultdict(list)
    for group in sorted(groups):
        by_family[group[0]].append(group)
    result, cursors = [], defaultdict(int)
    while by_family and len(result) < limit:
        for kind in list(by_family):
            available = by_family[kind]
            group = available[cursors[kind] % len(available)]
            result.append(groups[group].pop(0))
            if not groups[group]:
                available.remove(group)
            else:
                cursors[kind] += 1
            if not available:
                del by_family[kind]
            if len(result) == limit:
                break
    if not any(row["family"] == "wait" for row in result):
        result[-1] = groups[("wait", ("global", 0))][0]
    return _attach_public_costs(observation, result)


def _attach_public_costs(observation, candidates, *, native=None):
    """Keep candidate order while querying bounded public-geometry batches."""
    if (
        not (observation.get("schema_version") and observation.get("map") and candidates)
        or observation.get("terminal")
        or observation.get("upgrade_offers")
    ):
        return candidates
    if native is None:
        from minimetro_agent.engine.native import native_module

        native = native_module()
    if not hasattr(native, "public_plan_costs"):
        raise RuntimeError("public_plan_costs is missing from the native binding")
    source = json.dumps(observation, allow_nan=False)
    result = []
    for start in range(0, len(candidates), 255):
        chunk = candidates[start : start + 255]
        cost_plans = [as_plan(item) for item in chunk]
        wait_index = next(
            (index for index, item in enumerate(chunk) if item["family"] == "wait"), None
        )
        if wait_index is None:
            # Reserve one slot for the unchanged-network baseline per batch.
            wait_index = len(cost_plans)
            cost_plans.append(plan())
        costs = json.loads(native.public_plan_costs(source, json.dumps(cost_plans)))
        # The native estimate is the peak cost of the entire network, whereas
        # the visible stock is the number of *unused* tunnels. Compare like
        # quantities in policy features: a route reusing existing crossings
        # needs no additional stock. Retain both estimates as inputs.
        # Geometry is approximate, so this remains a feature, never a mask.
        current_tunnels = costs[wait_index]["estimated_tunnels"]
        costs = [
            {
                **cost,
                "estimated_additional_tunnels": max(0, cost["estimated_tunnels"] - current_tunnels),
            }
            for cost in costs
        ]
        result.extend(
            {**item, "public_cost": cost}
            for item, cost in zip(chunk, costs)
            if cost["structural_valid"]
        )
    return result
