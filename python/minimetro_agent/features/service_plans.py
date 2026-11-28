"""Single-interval moves for actor search over the visible service network."""

import random
from collections import defaultdict
from itertools import combinations, permutations


def service_plans(observation, *, limit, seed):
    rng = random.Random(seed)
    groups: dict[tuple, list[dict]] = defaultdict(list)

    def add(family, *actions, group=None):
        groups[family, group].append(
            {"type": "plan", "actions": list(actions), "family": family, "duration": 1}
        )

    def edit(line, stops, closed=False):
        return {
            "type": "set_line",
            "line": line,
            "stops": list(stops),
            "closed": closed and len(stops) >= 3,
        }

    for index in range(len(observation["upgrade_offers"])):
        add("choose_upgrade", {"type": "choose_upgrade", "index": index})
    if groups:
        return groups["choose_upgrade", None]

    add("wait", {"type": "wait"})
    station_ids = [station["id"] for station in observation["stations"]]
    stock = observation["stock"]
    lines = observation["lines"][: stock["unlocked_lines"]]
    unused = next((row["index"] for row in lines if not row["stops"]), None)
    fleet = {
        row["index"]: [t for t in observation["trains"] if t["line"] == row["index"]]
        for row in lines
    }

    for row in lines:
        line, stops, closed = row["index"], row["stops"], row["closed"]
        deploy = {"type": "deploy_train", "line": line}
        if not stops:
            if line != unused:
                continue
            triples = (
                permutations(station_ids, 3)
                if len(station_ids) <= 8
                else [rng.sample(station_ids, 3) for _ in range(150)]
            )
            for choices in (combinations(station_ids, 2), triples):
                for proposed in choices:
                    action = edit(line, proposed)
                    group = (line, len(proposed))
                    add("extend", action, group=group)
                    if stock["locomotives"]:
                        add("route_fleet", action, deploy, group=group)
                    else:
                        for other, trains in fleet.items():
                            if trains and other != line:
                                move = {
                                    "type": "move_train",
                                    "train": trains[0]["id"],
                                    "line": line,
                                }
                                add("route_fleet", action, move, group=group)
            continue

        for station in station_ids:
            if station in stops:
                continue
            for at in range(len(stops) + 1):
                action = edit(line, stops[:at] + [station] + stops[at:], closed)
                add("extend", action, group=line)
                if stock["locomotives"]:
                    add("route_fleet", action, deploy, group=line)
            for at in range(len(stops)):
                add(
                    "replace",
                    edit(line, stops[:at] + [station] + stops[at + 1 :], closed),
                    group=line,
                )
        if len(stops) > 2:
            for at in range(len(stops)):
                add("remove", edit(line, stops[:at] + stops[at + 1 :], closed), group=line)
            add("close", edit(line, stops, not closed))
            for start, end in combinations(range(len(stops)), 2):
                changed = stops.copy()
                changed[start : end + 1] = reversed(changed[start : end + 1])
                add("reorder", edit(line, changed, closed), group=line)
        if stock["locomotives"]:
            add("deploy_train", deploy)
        if stock["carriages"] and fleet[line]:
            add("attach_carriage", {"type": "attach_carriage", "line": line})
        for other, trains in fleet.items():
            if other != line and trains:
                add("move_train", {"type": "move_train", "train": trains[0]["id"], "line": line})
        add("clear", edit(line, []))
        if fleet[line]:
            add("recall_train", {"type": "recall_train", "line": line})

    if stock["interchanges"]:
        for station in observation["stations"]:
            if not station["interchange"]:
                add(
                    "install_interchange", {"type": "install_interchange", "station": station["id"]}
                )

    # Round-robin sampling preserves smaller families under a bounded catalog.
    for values in groups.values():
        rng.shuffle(values)
    result = []
    while groups:
        for key in list(groups):
            result.append(groups[key].pop())
            if not groups[key]:
                del groups[key]
            if len(result) == limit:
                return result
    return result
