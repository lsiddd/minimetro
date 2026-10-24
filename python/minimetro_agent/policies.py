"""Replaceable policy implementations using exactly the public observation API."""
from __future__ import annotations

import math
import random

from .actions import catalog
from .contracts import Decision, plan


class RandomPolicy:
    name = "random"

    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def reset(self):
        pass

    def reseed(self, seed):
        self.rng.seed(seed)

    def act(self, observation, *, deterministic=False):
        return Decision(plan([self.rng.choice(catalog(observation))]))


class HeuristicPolicy:
    """An explicitly labelled comparison baseline, never a neural demonstration."""
    name = "heuristic"

    def reset(self):
        pass

    def act(self, observation, *, deterministic=False):
        offers = observation.get("upgrade_offers") or []
        if offers:
            index = next((index for index, value in enumerate(offers) if str(value).lower() == "line"), 0)
            return Decision(plan([{"type": "choose_upgrade", "index": index}]))
        stations = observation.get("stations", [])
        lines = observation.get("lines", [])
        stock = observation.get("stock", {})
        trains = observation.get("trains", [])
        available = [line for line in lines if line["index"] < stock.get("unlocked_lines", 3)]
        if not available:
            available = [{"index": 0, "stops": [], "closed": False}]
        line = min(available, key=lambda value: (len(value.get("stops", [])), value["index"]))
        connected = {station for value in available for station in value.get("stops", [])}
        uncovered = [station for station in stations if station["id"] not in connected]
        for existing in available:
            if len(existing.get("stops", [])) >= 2 and stock.get("locomotives", 0) > 0 \
                    and not any(train.get("line") == existing["index"] for train in trains):
                return Decision(plan([{"type": "deploy_train", "line": existing["index"]}]))
        if len(stations) > 1 and uncovered:
            by_id = {station["id"]: station for station in stations}
            if not line.get("stops"):
                first = max(stations, key=lambda value: len(value.get("queue", [])))
                second = min((value for value in stations if value["id"] != first["id"]),
                             key=lambda value: math.hypot(value["x"] - first["x"], value["y"] - first["y"]))
                stops = [first["id"], second["id"]]
            else:
                end = by_id[line["stops"][-1]]
                target = min(uncovered, key=lambda value: math.hypot(value["x"] - end["x"], value["y"] - end["y"]))
                stops = line["stops"] + [target["id"]]
            return Decision(plan([{"type": "set_line", "line": line["index"], "stops": stops, "closed": False}]))
        return Decision(plan())


def make_policy(name, *, seed=0, checkpoint=None):
    if name == "random":
        return RandomPolicy(seed)
    if name == "heuristic":
        return HeuristicPolicy()
    if name in {"policy", "planner"}:
        if checkpoint is None:
            raise ValueError(f"--checkpoint is required for {name}")
        from .model import load_policy
        policy, _ = load_policy(checkpoint, seed=seed)
        return policy
    raise ValueError(f"unknown policy: {name}")
