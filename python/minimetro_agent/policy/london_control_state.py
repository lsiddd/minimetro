"""Time and rail context in the unused fields of the existing 52-wide entity tokens."""

from copy import deepcopy
from dataclasses import dataclass, field, replace

from .london_attention import IDX, Frame, History
from .london_control_actions import MAX_EDITS
from .london_memory import WINDOW, EntityStep, entity_step


@dataclass
class ControlHistory(History):
    # Keep the last two distinct instants. Editing while paused must not erase a slope.
    previous_tick: int = -1
    current_tick: int = -1
    previous: dict = field(default_factory=dict)
    current: dict = field(default_factory=dict)

    graph: bool = True
    generations: dict = field(default_factory=dict)
    previous_action: tuple | None = None
    memory: tuple[EntityStep, ...] = ()
    pending: EntityStep | None = None
    edit_tick: int = -1
    edits: int = 0

    def fork(self):
        """Share encoded GRU steps. A future commits or replaces its pending step independently."""
        pending = self.pending
        if pending is not None and pending.hidden is None:
            pending = replace(
                pending,
                rows=pending.rows.copy(),
                raw=pending.raw.copy(),
                feedback=pending.feedback.copy(),
            )
        return replace(
            self,
            line=self.line.copy(),
            train=self.train.copy(),
            pickup=self.pickup.copy(),
            blocked=self.blocked.copy(),
            orders=self.orders.copy(),
            previous=self.previous.copy(),
            current=self.current.copy(),
            generations=self.generations.copy(),
            previous_action=deepcopy(self.previous_action),
            pending=pending,
        )

    def observe(self, tick, plan, ok):
        super().observe(tick, plan, ok)
        if self.graph:
            if self.pending is not None:
                self.memory = (*self.memory, self.pending)[-WINDOW:]
                self.pending = None
            action = plan["actions"][0]
            self.previous_action = (tick, action, ok)
            if ok and action["type"] == "set_line" and not action["stops"]:
                line = action["line"]
                self.generations[line] = self.generations.get(line, 0) + 1
        if self.edit_tick != tick:
            self.edit_tick, self.edits = tick, 0
        if not ok:
            # A refusal forces a clock decision, preventing retries indefinitely at t=0.
            self.edits = MAX_EDITS
        elif plan["actions"][0]["type"] not in ("wait", "choose_upgrade"):
            self.edits += 1

    def enrich(self, f: Frame):
        o = f.public
        tick = o["tick"]
        f.edits_left = max(0, MAX_EDITS - self.edits) if self.edit_tick == tick else MAX_EDITS
        f.x[0, 42] = f.edits_left / MAX_EDITS
        if tick != self.current_tick:
            self.previous_tick, self.current_tick = self.current_tick, tick
            self.previous, self.current = self.current, {}

        def slope(key, value):
            self.current[key] = value
            seconds = (tick - self.previous_tick) / 60
            return (value - self.previous.get(key, value)) / seconds if seconds > 0 else 0

        stations = {s["id"]: f.x[1 + i] for i, s in enumerate(o["stations"])}
        for station in o["stations"]:
            v = stations[station["id"]]
            v[31] = slope(station["id"], station["pressure"])
            for j, shape in enumerate(station["queue"][:6]):
                v[43 + j] = (1 + IDX[shape.lower()]) / 10

        for j, line in enumerate(o["lines"]):
            v = f.x[1 + f.ns + j]
            v[32] = line.get("room", f.sources.count(j) < 4)
            if line["closed"]:
                for i in f.routes[j].visible:
                    f.x[1 + i, 32] = 1

        for i, train in enumerate(o["trains"]):
            service = train.get("service")
            if service is None:
                continue
            v = f.x[1 + f.ns + f.nl + i]
            speed = service["speed"]
            v[31:34] = (speed / 65, slope(train["id"], speed) / 55, service["progress"])
            if self.graph:
                v[49:52] = (train.get("shinkansen", False), v[32] > 0, v[32] < 0)
            v[41:49] = (
                service["placement_pending"],
                service["retired_track"],
                service["holds_tunnel"],
                service["transferable"],
                service["active"],
                1 + train["carriages"] - v[26],
                service["eta"] / 10,
                len(service["excluded"]) / 2,
            )
            # Relative geometry is stable under renumbering of game objects.
            for start, end in ((4, "from"), (7, "to")):
                stop = stations.get(service[end])
                if stop is not None:
                    v[start : start + 2] = stop[24:26] - v[24:26]
                    v[start + 2] = 1
            target = stations.get(service["to"])
            if target is not None and service["active"] and not service["retired_track"]:
                if not target[49] or v[47] < target[33]:
                    target[33], target[49] = v[47], 1
        if self.graph:
            previous = self.memory[-1] if self.memory else None
            self.pending = entity_step(f, self.generations, self.previous_action, previous)
            f.memory = (*self.memory, self.pending)
