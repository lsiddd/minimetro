"""Replaceable policy implementations using exactly the public observation API."""

from __future__ import annotations

import json
import math
import random
from itertools import chain

from minimetro_agent.contracts import Decision, plan, public_observation
from minimetro_agent.features.actions import catalog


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
            index = next(
                (index for index, value in enumerate(offers) if str(value).lower() == "line"), 0
            )
            return Decision(plan([{"type": "choose_upgrade", "index": index}]))
        stations = observation.get("stations", [])
        lines = observation.get("lines", [])
        stock = observation.get("stock", {})
        trains = observation.get("trains", [])
        available = [line for line in lines if line["index"] < stock.get("unlocked_lines", 3)]
        if not available:
            available = [{"index": 0, "stops": [], "closed": False}]
        connected = {station for value in available for station in value.get("stops", [])}
        uncovered = [station for station in stations if station["id"] not in connected]
        for existing in available:
            if (
                len(existing.get("stops", [])) >= 2
                and stock.get("locomotives", 0) > 0
                and not any(train.get("line") == existing["index"] for train in trains)
            ):
                return Decision(plan([{"type": "deploy_train", "line": existing["index"]}]))
        if len(stations) > 1 and uncovered:
            by_id = {station["id"]: station for station in stations}
            # A line can expose stop IDs beyond the camera. Rank only lines
            # whose endpoint we can locate before measuring an extension.
            extendable = [
                line
                for line in available
                if not line.get("stops") or line["stops"][-1] in by_id or line["stops"][0] in by_id
            ]
            if not extendable:
                return Decision(plan())
            line = min(extendable, key=lambda value: (len(value.get("stops", [])), value["index"]))
            if not line.get("stops"):
                first = max(stations, key=lambda value: len(value.get("queue", [])))
                second = min(
                    (value for value in stations if value["id"] != first["id"]),
                    key=lambda value: math.hypot(value["x"] - first["x"], value["y"] - first["y"]),
                )
                stops = [first["id"], second["id"]]
            else:
                route = line["stops"]
                append = route[-1] in by_id
                end = by_id[route[-1] if append else route[0]]
                target = min(
                    uncovered,
                    key=lambda value: math.hypot(value["x"] - end["x"], value["y"] - end["y"]),
                )
                stops = route + [target["id"]] if append else [target["id"], *route]
            return Decision(
                plan([{"type": "set_line", "line": line["index"], "stops": stops, "closed": False}])
            )
        return Decision(plan())


class FeasibleHeuristicPolicy(HeuristicPolicy):
    """The original coverage heuristic with alternatives and public feedback.

    Public tunnel costs and straight-segment crossings only rank proposals: their
    quantized geometry cannot certify live legality. Actual rejection temporarily
    excludes a proposal in the same structural context, then permits a retry so
    hidden vehicle transfers or occupied old rails cannot blacklist it forever.
    No simulator, checkpoint, seed of the city or learned value is consulted.
    """

    name = "feasible_heuristic"

    def __init__(self, seed=0, *, retry_ticks=600, candidate_limit=128):
        if retry_ticks < 1 or not 1 <= candidate_limit <= 255:
            raise ValueError("positive retry ticks and 1..255 candidates are required")
        self.retry_ticks = retry_ticks
        self.candidate_limit = candidate_limit
        self.reset()

    def reset(self):
        self._context = None
        self._refused = {}

    def reseed(self, seed):
        # The policy is deterministic; reseeding starts an independent history.
        self.reset()

    @staticmethod
    def _structural_context(observation):
        observation = public_observation(observation, copy=False)
        value = {
            name: observation.get(name)
            for name in ("map", "mode", "stock", "lines", "upgrade_offers")
        }
        value["stations"] = [
            {key: row.get(key) for key in ("id", "x", "y", "shape", "interchange")}
            for row in observation.get("stations", [])
        ]
        value["trains"] = [
            {key: row.get(key) for key in ("id", "line", "carriages", "shinkansen")}
            for row in observation.get("trains", [])
        ]
        return json.dumps(value, sort_keys=True, separators=(",", ":"))

    def observe_transition(self, before, decision, following, outcomes, executed):
        from minimetro_agent.contracts import rejected

        if rejected(outcomes):
            context = self._structural_context(before)
            if context != self._context:
                self._context, self._refused = context, {}
            identity = json.dumps(decision.plan, sort_keys=True, separators=(",", ":"))
            self._refused[identity] = int(before.get("tick", 0)) + self.retry_ticks

    @staticmethod
    def _crossings(action, stations):
        if action["type"] != "set_line":
            return 0
        stops = action["stops"]
        edges = list(zip(stops, stops[1:]))
        if action.get("closed") and len(stops) > 2:
            edges.append((stops[-1], stops[0]))

        def side(a, b, c):
            return (b["x"] - a["x"]) * (c["y"] - a["y"]) - (b["y"] - a["y"]) * (c["x"] - a["x"])

        count = 0
        for index, (a, b) in enumerate(edges):
            for c, d in edges[index + 1 :]:
                if len({a, b, c, d}) < 4:
                    continue
                if a not in stations or b not in stations or c not in stations or d not in stations:
                    continue
                aa, bb, cc, dd = (stations[value] for value in (a, b, c, d))
                count += int(
                    side(aa, bb, cc) * side(aa, bb, dd) < 0
                    and side(cc, dd, aa) * side(cc, dd, bb) < 0
                )
        return count

    def _alternatives(self, observation):
        stations = {row["id"]: row for row in observation.get("stations", [])}
        stock = observation.get("stock", {})
        lines = sorted(
            (
                row
                for row in observation.get("lines", [])
                if row["index"] < stock.get("unlocked_lines", 3)
            ),
            key=lambda row: (len(row.get("stops", [])), row["index"]),
        )
        connected = {station for line in lines for station in line.get("stops", [])}
        uncovered = [row for row in stations.values() if row["id"] not in connected]
        trains = observation.get("trains", [])
        if stock.get("locomotives", 0) > 0:
            for line in lines:
                if len(line.get("stops", [])) >= 2 and not any(
                    train.get("line") == line["index"] for train in trains
                ):
                    yield {"type": "deploy_train", "line": line["index"]}

        def distance(a, b):
            return math.hypot(
                stations[a]["x"] - stations[b]["x"], stations[a]["y"] - stations[b]["y"]
            )

        routes = []
        for line in lines:
            stops = line.get("stops", [])
            if not stops:
                for first in sorted(
                    uncovered, key=lambda row: (-len(row.get("queue", [])), row["id"])
                ):
                    for second in stations:
                        if first["id"] != second:
                            route = [first["id"], second]
                            routes.append(
                                (
                                    (0, distance(*route), line["index"], tuple(route)),
                                    {
                                        "type": "set_line",
                                        "line": line["index"],
                                        "stops": route,
                                        "closed": False,
                                    },
                                )
                            )
            elif len(stops) >= 2 and all(stop in stations for stop in stops):
                for target in uncovered:
                    for offset in range(len(stops) + 1):
                        addition = (
                            (distance(stops[offset - 1], target["id"]) if offset else 0)
                            + (distance(target["id"], stops[offset]) if offset < len(stops) else 0)
                            - (
                                distance(stops[offset - 1], stops[offset])
                                if 0 < offset < len(stops)
                                else 0
                            )
                        )
                        route = stops[:offset] + [target["id"]] + stops[offset:]
                        routes.append(
                            (
                                (len(stops), addition, line["index"], tuple(route)),
                                {
                                    "type": "set_line",
                                    "line": line["index"],
                                    "stops": route,
                                    "closed": line.get("closed", False),
                                },
                            )
                        )
        yield from (action for _, action in sorted(routes, key=lambda row: row[0]))

    def act(self, observation, *, deterministic=False):
        if observation.get("terminal"):
            return Decision(plan())
        reference = super().act(observation, deterministic=deterministic)
        if observation.get("upgrade_offers") or reference.plan == plan():
            return reference
        context = self._structural_context(observation)
        if context != self._context:
            self._context, self._refused = context, {}
        tick = int(observation.get("tick", 0))
        candidates, seen = [], set()
        for action in chain([reference.plan["actions"][0]], self._alternatives(observation)):
            proposed = plan([action])
            identity = json.dumps(proposed, sort_keys=True, separators=(",", ":"))
            if identity in seen or self._refused.get(identity, -1) > tick:
                continue
            seen.add(identity)
            if (
                action["type"] == "deploy_train"
                and observation.get("stock", {}).get("locomotives", 0) <= 0
            ):
                continue
            candidates.append(proposed)
            if len(candidates) == self.candidate_limit:
                break
        if not candidates:
            return Decision(plan(), {"fallback": "all_proposals_temporarily_rejected"})
        from minimetro_agent.engine.native import native_module

        # The last entry supplies current TOTAL estimated tunnel use. Visible
        # stock counts FREE tunnels, so compare only the additional requirement.
        costs = json.loads(
            native_module().public_plan_costs(
                json.dumps(public_observation(observation), allow_nan=False),
                json.dumps(candidates + [plan()]),
            )
        )
        current = costs[-1]["estimated_tunnels"]
        free = observation.get("stock", {}).get("tunnels", 0)
        stations = {row["id"]: row for row in observation.get("stations", [])}
        ranked = []
        for index, (proposed, cost) in enumerate(zip(candidates, costs)):
            if not cost["structural_valid"]:
                continue
            additional = max(0, cost["estimated_tunnels"] - current)
            crossings = self._crossings(proposed["actions"][0], stations)
            shortage = max(0, additional - free)
            ranked.append(
                ((bool(shortage or crossings), crossings, shortage, index), proposed, additional)
            )
        if not ranked:
            return Decision(plan(), {"fallback": "no_structurally_valid_proposal"})
        risk, chosen, additional = min(ranked, key=lambda row: row[0])
        return Decision(
            chosen,
            {
                "public_candidates": len(candidates),
                "estimated_additional_tunnels": additional,
                "approximate_geometry_risk": bool(risk[0]),
                "legality_certified": False,
            },
        )


def make_policy(name, *, seed=0, checkpoint=None):
    if name == "random":
        return RandomPolicy(seed)
    if name == "heuristic":
        return HeuristicPolicy()
    if name == "feasible_heuristic":
        return FeasibleHeuristicPolicy(seed)
    if name in {"policy", "planner"}:
        if checkpoint is None:
            raise ValueError(f"--checkpoint is required for {name}")
        from minimetro_agent.policy.loading import load_policy

        policy, _ = load_policy(checkpoint, seed=seed)
        return policy
    raise ValueError(f"unknown policy: {name}")
