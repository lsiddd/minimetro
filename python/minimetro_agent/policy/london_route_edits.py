"""Additional ordinary player commands for a learned routing and fleet policy."""

import numpy as np

STOCK_ON_ROUTE, MOVE_ON_ROUTE, INSERT_STOP, SWITCH_LOOP, REMOVE_STOP = range(8, 13)


def neighboring_stations(f, line, origin):
    mask = np.zeros(f.ns, bool)
    for _, a, b in f.routes[line].segments(f.public["lines"][line]["closed"]):
        if a == origin:
            mask[b] = True
        if b == origin:
            mask[a] = True
    return mask


def route_edit_plan(o, a):
    kind, line, src, dst, train, _ = map(int, a)
    route = o["lines"][line]
    stops = list(route["stops"])
    closed = route["closed"]
    if kind in (MOVE_ON_ROUTE, STOCK_ON_ROUTE):
        if src == dst:
            return {"actions": [{"type": "wait"}]}
        cmd = {
            "type": "move_train_to" if kind == MOVE_ON_ROUTE else "deploy_train_at",
            "line": line,
            "from": o["stations"][dst]["id"],
            "to": o["stations"][src]["id"],
            "fraction": 1.0,
        }
        if kind == MOVE_ON_ROUTE:
            cmd["train"] = o["trains"][train]["id"]
        return {"actions": [cmd]}
    if kind == INSERT_STOP:
        if src == dst:
            return {"actions": [{"type": "wait"}]}
        stops.insert(stops.index(o["stations"][src]["id"]) + 1, o["stations"][dst]["id"])
    elif kind == REMOVE_STOP:
        stops.remove(o["stations"][src]["id"])
        closed = closed and len(stops) >= 3
    elif kind == SWITCH_LOOP:
        closed = not closed
    else:
        raise ValueError("unknown route editing operation")
    return {"actions": [{"type": "set_line", "line": line, "stops": stops, "closed": closed}]}
