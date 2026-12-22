"""Individual London v6 player inputs, represented by six learned operands."""

from collections import OrderedDict
from enum import IntEnum
from functools import cached_property, lru_cache
from itertools import chain
from threading import local

import numpy as np

from minimetro_agent.engine.native import native_module

from .london_attention import OFFERS, plan_key
from .london_visible_routes import VisibleRoute


class Control(IntEnum):
    ADVANCE = 13
    OPEN = 14
    ALLOCATE = 15
    EXTEND = 16
    INSERT = 17
    REMOVE = 18
    LOOP = 19
    ATTACH = 20
    CARRIAGE = 21
    RECALL = 22
    INTERCHANGE = 23
    UPGRADE = 24
    CLOSE = 25


ADVANCE_TICKS = (25, 75, 200)
EDIT_TICKS = 25
FIRST_CONTROL = int(Control.ADVANCE)
ROUTE = {Control.OPEN, Control.EXTEND, Control.INSERT, Control.REMOVE, Control.LOOP, Control.CLOSE}
WITH_LINE = ROUTE | {Control.ALLOCATE, Control.ATTACH, Control.RECALL}
WITH_SOURCE = {
    Control.OPEN,
    Control.ALLOCATE,
    Control.EXTEND,
    Control.INSERT,
    Control.REMOVE,
    Control.CARRIAGE,
    Control.INTERCHANGE,
}
WITH_DESTINATION = WITH_SOURCE - {Control.REMOVE, Control.INTERCHANGE}


def movable(service):
    return service.get("transferable", True) and not (
        service.get("placement_pending") or service.get("passenger_service")
    )


def control_ticks(action):
    if action[0] == Control.ADVANCE:
        return ADVANCE_TICKS[int(action[5])]
    return 0 if action[0] == Control.UPGRADE else EDIT_TICKS


def _line_edit(ids, stops, closed, op, src, dst):
    if op == Control.OPEN:
        return (ids[src], ids[dst]), False
    if op == Control.EXTEND:
        at = 0 if ids[src] == stops[0] else len(stops)
        stops = stops[:at] + (ids[dst],) + stops[at:]
    elif op == Control.INSERT:
        at = stops.index(ids[src]) + 1
        stops = stops[:at] + (ids[dst],) + stops[at:]
    elif op == Control.REMOVE:
        at = stops.index(ids[src])
        stops = stops[:at] + stops[at + 1 :]
        closed = closed and len(stops) >= 3
    elif op == Control.LOOP:
        closed = not closed
    else:
        return (), False
    return stops, closed


def control_plan(o, action):
    """Decode offsets into public object IDs; no action emits a second command."""
    op, line, src, dst, train, aux = map(int, action)
    op = Control(op)
    stations, trains = o["stations"], o["trains"]
    if op in ROUTE:
        route = o["lines"][line]
        ids = tuple(s["id"] for s in stations)
        stops, closed = _line_edit(ids, tuple(route["stops"]), route["closed"], op, src, dst)
        cmd = dict(type="set_line", line=line, stops=list(stops), closed=closed)
    elif op == Control.ALLOCATE:
        kind = "deploy_train_at" if train == 0 else "move_train_to"
        cmd = {
            "type": kind,
            "line": line,
            "to": stations[src]["id"],
            "from": stations[dst]["id"],
            "fraction": 1.0,
        }
        if train:
            cmd["train"] = trains[train - 1]["id"]
    elif op == Control.CARRIAGE:
        cmd = dict(
            type="move_carriage", train=trains[src]["id"], target=trains[dst]["id"], index=aux
        )
    elif op == Control.UPGRADE:
        index = next(i for i, name in enumerate(o["upgrade_offers"]) if name.lower() == OFFERS[aux])
        cmd = dict(type="choose_upgrade", index=index)
    elif op == Control.INTERCHANGE:
        cmd = dict(type="install_interchange", station=stations[src]["id"])
    elif op == Control.ATTACH:
        cmd = dict(type="attach_carriage_to", train=trains[train]["id"])
    elif op == Control.RECALL:
        cmd = dict(type="recall_train", line=line)
    else:
        cmd = dict(type="wait")
    return {"actions": [cmd]}


class _LineEdits(tuple):
    _native = None

    def packed(self, rows):
        if self._native is None:
            self._native = native_module().LineEdits(
                self, rows[:, 0].astype(np.uint8).tobytes(), rows[:, 2].astype(np.uint8).tobytes()
            )
        return self._native


def _route_proposals(ids, line, stops, closed):
    rows, edits = [], []

    def add(op, src=0, dst=0):
        rows.append((op, line, src, dst, 0, 0))
        edits.append((line, *_line_edit(ids, stops, closed, op, src, dst)))

    if not stops:
        for src in range(len(ids)):
            for dst in range(len(ids)):
                if src != dst:
                    add(Control.OPEN, src, dst)
    elif len(stops) >= 2:
        route = VisibleRoute.from_ids(stops, {s: i for i, s in enumerate(ids)})
        outside = sorted(set(range(len(ids))).difference(route.positions))
        if not closed:
            for src in route.ends:
                for dst in outside:
                    add(Control.EXTEND, src, dst)
        for _, src, _ in route.segments(closed):
            for dst in outside:
                add(Control.INSERT, src, dst)
        if len(stops) >= 3:
            add(Control.LOOP)
            for src in route.visible:
                add(Control.REMOVE, src)
        else:
            add(Control.CLOSE)
    table = np.asarray(rows, dtype=np.int32).reshape(-1, 6)
    table.flags.writeable = False
    return table, _LineEdits(edits)


_cached_routes = lru_cache(maxsize=96)(_route_proposals)


def _blocked_edits(orders):
    blocked: dict[int, set] = {}
    other = False
    for order in orders:
        if len(order) != 1:
            continue
        cmd = dict(order[0])
        fields = {"line", "closed", "stops", "type"}
        if cmd.keys() == fields and cmd["type"] == "set_line":
            edit = (cmd["line"], cmd["stops"], cmd["closed"])
            blocked.setdefault(cmd["line"], set()).add(edit)
        else:
            other = True
    return blocked, other


def _allocations(f, line, route, closed, ids, services, eligible):
    room = f.public["lines"][line].get("room", f.sources.count(line) < 4)
    for _, src, dst in route.segments(closed):
        for x, y in ((src, dst), (dst, src)):
            if f.locomotives and room:
                yield (Control.ALLOCATE, line, x, y, 0, 0)
            for t in eligible:
                if f.sources[t] == line:
                    if [ids[y], ids[x]] in services[t].get("excluded", ()):
                        continue
                elif not room:
                    continue
                yield (Control.ALLOCATE, line, x, y, t + 1, 0)


class _DeferredAllocations:
    def __init__(self):
        self.groups = []

    def add(self, choices, actions):
        if not self.groups:
            first = next(choices, None)
            if first is None:
                return
            actions.append(first)
            self.groups.append((first,))
        self.groups.append(choices)

    @cached_property
    def table(self):
        return np.asarray(list(chain.from_iterable(self.groups)), dtype=np.int32)


def _actions(f, deferred=None):
    C = Control
    actions = []
    routes: list[tuple[int, np.ndarray, _LineEdits, set | None]] = []
    blocked, check_fleet = _blocked_edits(f.blocked)

    def add(op, line=0, src=0, dst=0, train=0, aux=0):
        row = (op, line, src, dst, train, aux)
        if check_fleet and op not in (C.ADVANCE, C.UPGRADE):
            if plan_key(control_plan(f.public, row)) in f.blocked:
                return
        actions.append(row)

    if f.public["terminal"]:
        add(C.ADVANCE)
        return actions, routes
    if f.offers:
        for offer in f.offers:
            add(C.UPGRADE, aux=offer)
        return actions, routes
    for i in range(len(ADVANCE_TICKS)):
        add(C.ADVANCE, aux=i)
    if f.edits_left == 0:
        return actions, routes
    if f.interchanges:
        for i in range(f.ns):
            if not f.upgraded[i]:
                add(C.INTERCHANGE, src=i)
    services = [t.get("service", {}) for t in f.public["trains"]]
    eligible = [i for i, s in enumerate(services) if movable(s)]
    ids = tuple(s["id"] for s in f.public["stations"])
    for line, route in enumerate(f.routes):
        r = f.public["lines"][line]
        stops, closed = tuple(r["stops"]), r["closed"]
        propose = _cached_routes if max(len(ids), len(stops)) <= 40 else _route_proposals
        rows, edits = propose(ids, line, stops, closed)
        if edits:
            routes.append((len(actions), rows, edits, blocked.get(line)))
        if len(stops) < 2:
            continue
        resident = [t for t in eligible if f.sources[t] == line]
        if resident:
            if all(
                not s.get("transferable", True) or movable(s)
                for i, s in enumerate(services)
                if f.sources[i] == line
            ):
                add(C.RECALL, line)
            if f.carriages:
                for t in resident:
                    add(C.ATTACH, line, train=t)
        choices = _allocations(f, line, route, closed, ids, services, eligible)
        if check_fleet:
            for choice in choices:
                add(*choice)
        elif deferred is None:
            actions.extend(choices)
        else:
            deferred.add(choices, actions)
    for src in eligible:
        donor = f.public["trains"][src]
        for index in range(1, donor["carriages"] + 1):
            for dst in eligible:
                if dst != src:
                    add(C.CARRIAGE, src=src, dst=dst, aux=index)
    return actions, routes


def _store_catalog(f, key, actions, routes, allowed=None):
    live = np.asarray(actions, dtype=np.int32)
    if routes:
        masks = None if allowed is None else np.asarray(allowed, bool)
        chunks = []
        start = offset = 0
        for end, rows, edits, denied in routes:
            chunks.append(live[start:end])
            mask = None if masks is None else masks[offset : offset + len(edits)]
            if denied:
                keep = np.array([edit not in denied for edit in edits])
                mask = keep if mask is None else mask & keep
            chunks.append(rows if mask is None else rows[mask])
            offset += len(edits)
            start = end
        chunks.append(live[start:])
        live = np.concatenate(chunks)
    live.flags.writeable = False
    f.legal[key] = live


_route_masks = local()


def _geometry_key(o):
    # PublicRoutePreview reads geometry, tunnel stock and visible train positions.
    # Proposal order depends on the order of the visible stations and lines.
    lines = o["lines"]
    if (
        len(o["stations"]) > 40
        or len(o["trains"]) > 32
        or len(lines) > 7
        or any(len(line["stops"]) > 40 for line in lines)
    ):
        return id(o)
    # Only two-stop lines can retain a crossing in with_visible_occupied_tracks.
    single_legs = {r["index"] for r in lines if len(r["stops"]) == 2}
    return (
        o["map"],
        o["mode"],
        o["stock"]["tunnels"],
        o["stock"]["unlocked_lines"],
        tuple((s["id"], s["x"], s["y"]) for s in o["stations"]),
        tuple((r["index"], tuple(r["stops"]), r["closed"]) for r in lines),
        tuple((t["line"], t["x"], t["y"]) for t in o["trains"] if t["line"] in single_legs),
    )


def control_catalogs(frames, geometry=False):
    key = ("london-controls", geometry)
    missing = {id(f): f for f in frames if key not in f.legal}
    if not hasattr(_route_masks, "cache"):
        _route_masks.cache = OrderedDict()
    cache = _route_masks.cache
    pending: dict = {}
    for f in missing.values():
        actions, routes = _actions(f)
        if not routes or not geometry:
            _store_catalog(f, key, actions, routes)
            continue
        shape = _geometry_key(f.public)
        if shape in cache:
            cache.move_to_end(shape)
            _store_catalog(f, key, actions, routes, cache[shape])
        else:
            pending.setdefault(shape, []).append((f, actions, routes))
    if pending:
        requests = []
        for group in pending.values():
            f, _, routes = group[0]
            requests.append((f.public, [edit for _, _, edits, _ in routes for edit in edits]))
        masks = native_module().public_line_choices(requests)
        for (shape, group), allowed in zip(pending.items(), masks, strict=True):
            mask = np.asarray(allowed, bool)
            mask.flags.writeable = False
            if isinstance(shape, tuple):
                cache[shape] = mask
                if len(cache) > 128:
                    cache.popitem(last=False)
            for f, actions, routes in group:
                _store_catalog(f, key, actions, routes, mask)
    return [f.legal[key] for f in frames]


def sampled_catalogs(frames):
    """Find one legal edit per family before decoding the sampled operands."""
    if not hasattr(_route_masks, "partial"):
        _route_masks.partial = OrderedDict()
    cache = _route_masks.partial
    catalogs = []
    pending = {}
    key = ("london-controls", True)
    for i, f in enumerate(frames):
        if key in f.legal:
            catalogs.append(f.legal[key])
            continue
        deferred = _DeferredAllocations()
        actions, routes = _actions(f, deferred)
        if not routes:
            _store_catalog(f, key, actions, routes)
            catalogs.append(f.legal[key])
            continue
        shape = _geometry_key(f.public)
        if not isinstance(shape, tuple) or any(denied for _, _, _, denied in routes):
            catalogs.append(control_catalog(f, True))
            continue
        if shape in cache:
            cache.move_to_end(shape)
            rows, support, first = cache[shape]
        else:
            rows = np.concatenate([table for _, table, _, _ in routes])
            groups = [changes.packed(table) for _, table, changes, _ in routes]
            support = native_module().LineSupport(f.public, groups)
            first = rows[support.representatives]
            cache[shape] = rows, support, first
            if len(cache) > 128:
                cache.popitem(last=False)
        pending[i] = rows, support, deferred
        catalogs.append(np.concatenate([np.asarray(actions, dtype=np.int32), first]))
    return catalogs, pending


def expand_selected(catalogs, pending, selected, sources=None):
    for i, kind in enumerate(selected):
        source = None if sources is None else sources[i]
        if i in pending and kind in ROUTE:
            rows, support, _ = pending[i]
            yield rows[support.matching(kind, source)]
        else:
            table = catalogs[i]
            if kind == Control.ALLOCATE and i in pending:
                deferred = pending[i][2]
                if deferred.groups:
                    table = deferred.table
            keep = table[:, 0] == kind
            if source is not None:
                keep &= table[:, 2] == source
            yield table[keep]


def control_catalog(f, geometry=False):
    return control_catalogs([f], geometry)[0]


def retain_control_masks(frames, geometry, actions, masks, *, search=False):
    """Keep only the conditional supports visited by sampled controls."""
    width = max(mask.shape[1] for mask in masks.values())
    packed = np.zeros((len(actions), 6, width), bool)
    for column, mask in masks.items():
        packed[:, column, : mask.shape[1]] = mask
    packed.flags.writeable = False
    if search:
        (root,) = frames
        root.legal["london-search", geometry] = {
            tuple(a): mask for a, mask in zip(actions.tolist(), packed, strict=True)
        }
        root.legal.pop(("london-controls", geometry))
        return
    for frame, action, support in zip(frames, actions.tolist(), packed, strict=True):
        frame.legal["london-replay", geometry] = action, support
        frame.legal.pop(("london-controls", geometry))


def replay_control_masks(frames, geometry, fixed):
    key = ("london-search", geometry)
    if key in frames[0].legal:
        if fixed is None:
            raise ValueError("compact search requires stored actions")
        try:
            supports = tuple(
                f.legal[key][tuple(a)] for f, a in zip(frames, fixed.tolist(), strict=True)
            )
        except KeyError as exc:
            raise ValueError("expected an action sampled at this search root") from exc
    else:
        records = [f.legal.get(("london-replay", geometry)) for f in frames]
        if not any(records):
            return None
        if fixed is None or not all(records):
            raise ValueError("compact controls require replay of their sampled actions")
        actions, supports = zip(*records)
        if fixed.tolist() != list(actions):
            raise ValueError("compact controls require replay of their sampled actions")
    masks = np.zeros((len(frames), 6, max(s.shape[1] for s in supports)), bool)
    for i, support in enumerate(supports):
        masks[i, :, : support.shape[1]] = support
    return masks
