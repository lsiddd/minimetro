"""Individual London v6 player inputs, represented by six learned operands."""

from enum import IntEnum

import numpy as np

from minimetro_agent.engine.native import native_module

from .london_attention import OFFERS, plan_key


class Control(IntEnum):
    WAIT = 13
    OPEN = 14
    DEPLOY = 15
    MOVE = 16
    EXTEND = 17
    INSERT = 18
    REMOVE = 19
    LOOP = 20
    ATTACH = 21
    CARRIAGE = 22
    RECALL = 23
    INTERCHANGE = 24
    UPGRADE = 25
    CLOSE = 26


FIRST_CONTROL = int(Control.WAIT)
ROUTE = {Control.OPEN, Control.EXTEND, Control.INSERT, Control.REMOVE, Control.LOOP, Control.CLOSE}
WITH_LINE = ROUTE | {Control.DEPLOY, Control.MOVE, Control.ATTACH, Control.RECALL}
WITH_SOURCE = {
    Control.OPEN,
    Control.DEPLOY,
    Control.MOVE,
    Control.EXTEND,
    Control.INSERT,
    Control.REMOVE,
    Control.CARRIAGE,
    Control.INTERCHANGE,
}
WITH_DESTINATION = WITH_SOURCE - {Control.REMOVE, Control.INTERCHANGE}


def control_plan(o, action):
    """Decode offsets into public object IDs; no action emits a second command."""
    op, line, src, dst, train, aux = map(int, action)
    op = Control(op)
    stations, trains = o["stations"], o["trains"]
    if op in ROUTE:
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
        cmd = dict(type="set_line", line=line, stops=stops, closed=closed)
    elif op in (Control.DEPLOY, Control.MOVE):
        kind = "deploy_train_at" if op == Control.DEPLOY else "move_train_to"
        cmd = {
            "type": kind,
            "line": line,
            "to": stations[src]["id"],
            "from": stations[dst]["id"],
            "fraction": 1.0,
        }
        if op == Control.MOVE:
            cmd["train"] = trains[train]["id"]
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
        yield a(C.WAIT)
        return
    if f.offers:
        for offer in f.offers:
            yield a(C.UPGRADE, aux=offer)
        return
    yield a(C.WAIT)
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
                    yield a(C.DEPLOY, line, x, y)
                for t in eligible:
                    if f.sources[t] == line:
                        if [ids[y], ids[x]] in services[t].get("excluded", ()):
                            continue
                    elif not room:
                        continue
                    yield a(C.MOVE, line, x, y, t)
    for src in eligible:
        donor = f.public["trains"][src]
        for index in range(1, donor["carriages"] + 1):
            for dst in eligible:
                if dst != src:
                    yield a(C.CARRIAGE, src=src, dst=dst, aux=index)


def control_catalog(f, geometry=False):
    """Structural support from public data, cached across PPO passes of the same frame."""
    key = ("independent-controls-v1", geometry)
    if key in f.legal:
        return f.legal[key]
    actions = list(_actions(f))
    if geometry:
        edits = [i for i, row in enumerate(actions) if row[0] in ROUTE]
        if edits:
            plans = [control_plan(f.public, actions[i]) for i in edits]
            allowed = native_module().public_route_choices(
                f.public, plans, fast=False, occupied=True
            )
            rejected = set(edits).difference(edits[i] for i in allowed)
            actions = [a for i, a in enumerate(actions) if i not in rejected]
    if f.blocked and not f.offers:
        actions = [
            a
            for a in actions
            if a[0] == Control.WAIT or plan_key(control_plan(f.public, a)) not in f.blocked
        ]
    result = np.asarray(actions, dtype=np.int32)
    result.flags.writeable = False
    f.legal[key] = result
    return result
