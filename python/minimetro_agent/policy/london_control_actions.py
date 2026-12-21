"""Individual London v6 player inputs, represented by six learned operands."""

from enum import IntEnum

import numpy as np

from minimetro_agent.engine.native import native_module

from .london_attention import OFFERS, plan_key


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
MAX_EDITS = 4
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


def control_ticks(action):
    return ADVANCE_TICKS[int(action[5])] if action[0] == Control.ADVANCE else 0


def _line_edit(o, op, line, src, dst, *_):
    stations = o["stations"]
    r = o["lines"][line]
    stops, closed = list(r["stops"]), r["closed"]
    if op == Control.OPEN:
        stops, closed = [stations[src]["id"], stations[dst]["id"]], False
    elif op == Control.EXTEND:
        at = 0 if stations[src]["id"] == stops[0] else len(stops)
        stops.insert(at, stations[dst]["id"])
    elif op == Control.INSERT:
        stops.insert(stops.index(stations[src]["id"]) + 1, stations[dst]["id"])
    elif op == Control.REMOVE:
        stops.remove(stations[src]["id"])
        closed = closed and len(stops) >= 3
    elif op == Control.LOOP:
        closed = not closed
    else:
        stops, closed = [], False
    return line, stops, closed


def control_plan(o, action):
    """Decode offsets into public object IDs; no action emits a second command."""
    op, line, src, dst, train, aux = map(int, action)
    op = Control(op)
    stations, trains = o["stations"], o["trains"]
    if op in ROUTE:
        _, stops, closed = _line_edit(o, op, line, src, dst)
        cmd = dict(type="set_line", line=line, stops=stops, closed=closed)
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


def _actions(f):
    C = Control

    # local indices refer only to objects visible in the current observation.
    def a(op, line=0, src=0, dst=0, train=0, aux=0):
        return (op, line, src, dst, train, aux)

    if f.public["terminal"]:
        yield a(C.ADVANCE)
        return
    if f.offers:
        for offer in f.offers:
            yield a(C.UPGRADE, aux=offer)
        return
    for i in range(len(ADVANCE_TICKS)):
        yield a(C.ADVANCE, aux=i)
    if f.edits_left == 0:
        return
    if f.interchanges:
        for i in range(f.ns):
            if not f.upgraded[i]:
                yield a(C.INTERCHANGE, src=i)
    services = [t.get("service", {}) for t in f.public["trains"]]
    eligible = [i for i, s in enumerate(services) if s.get("transferable", True)]
    ids = [s["id"] for s in f.public["stations"]]
    for line, route in enumerate(f.routes):
        stops = route.positions
        if not stops:
            # Drawing is legal even when all locomotives are busy. The engine owns assignment.
            for src in range(f.ns):
                for dst in range(f.ns):
                    if src != dst:
                        yield a(C.OPEN, line, src, dst)
            continue
        if len(stops) < 2:
            continue
        closed = f.public["lines"][line]["closed"]
        outside = sorted(set(range(f.ns)).difference(stops))
        if not closed:
            for src in route.ends:
                for dst in outside:
                    yield a(C.EXTEND, line, src, dst)
        for _, src, _ in route.segments(closed):
            for dst in outside:
                yield a(C.INSERT, line, src, dst)
        if len(stops) >= 3:
            yield a(C.LOOP, line)
            for src in route.visible:
                yield a(C.REMOVE, line, src)
        else:
            yield a(C.CLOSE, line)
        resident = [t for t in eligible if f.sources[t] == line]
        if resident:
            yield a(C.RECALL, line)
            if f.carriages:
                for t in resident:
                    yield a(C.ATTACH, line, train=t)
        room = f.public["lines"][line].get("room", f.sources.count(line) < 4)
        for _, src, dst in route.segments(closed):
            for x, y in ((src, dst), (dst, src)):
                if f.locomotives and room:
                    yield a(C.ALLOCATE, line, x, y)
                for t in eligible:
                    if f.sources[t] == line:
                        if [ids[y], ids[x]] in services[t].get("excluded", ()):
                            continue
                    elif not room:
                        continue
                    yield a(C.ALLOCATE, line, x, y, t + 1)
    for src in eligible:
        donor = f.public["trains"][src]
        for index in range(1, donor["carriages"] + 1):
            for dst in eligible:
                if dst != src:
                    yield a(C.CARRIAGE, src=src, dst=dst, aux=index)


def _store_catalog(f, key, actions):
    if f.blocked and not f.offers:
        actions = [
            a
            for a in actions
            if a[0] == Control.ADVANCE or plan_key(control_plan(f.public, a)) not in f.blocked
        ]
    result = np.asarray(actions, dtype=np.int32)
    result.flags.writeable = False
    f.legal[key] = result


def control_catalogs(frames, geometry=False):
    key = ("london-controls", geometry)
    missing = {id(f): f for f in frames if key not in f.legal}
    pending, requests = [], []
    for f in missing.values():
        actions = list(_actions(f))
        edits = [i for i, row in enumerate(actions) if row[0] in ROUTE] if geometry else []
        if edits:
            requests.append((f.public, [_line_edit(f.public, *actions[i]) for i in edits]))
            pending.append((f, actions, edits))
        else:
            _store_catalog(f, key, actions)
    if requests:
        masks = native_module().public_line_choices(requests)
        for (f, actions, edits), allowed in zip(pending, masks, strict=True):
            rejected = {i for i, ok in zip(edits, allowed, strict=True) if not ok}
            _store_catalog(f, key, [a for i, a in enumerate(actions) if i not in rejected])
    return [f.legal[key] for f in frames]


def control_catalog(f, geometry=False):
    return control_catalogs([f], geometry)[0]
