"""Time and rail context in the unused fields of the existing 52-wide entity tokens."""

from dataclasses import dataclass, field

from .london_attention import IDX, Frame, History


@dataclass
class ControlHistory(History):
    # Keep the last two distinct instants. Editing while paused must not erase a slope.
    previous_tick: int = -1
    current_tick: int = -1
    previous: dict = field(default_factory=dict)
    current: dict = field(default_factory=dict)

    def enrich(self, f: Frame):
        o = f.public
        tick = o["tick"]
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
