"""Versioned public plan grammar for the transport agent.

Candidates are internal decisions, not engine commands. Their command lists are
submitted atomically; duration is a request that public events can interrupt.
The grammar specifies operations, never a score, preferred route or hidden state.
"""

from __future__ import annotations

import hashlib
import json
import random
from functools import lru_cache

from minimetro_agent.contracts import plan

FAMILIES = (
    "wait",
    "extend",
    "remove",
    "replace",
    "reorder",
    "close",
    "clear",
    "route_fleet",
    "transfer_stop",
    "deploy_train",
    "recall_train",
    "attach_carriage",
    "move_train",
    "move_carriage",
    "install_interchange",
    "choose_upgrade",
)


def commands(candidate):
    return candidate.get("actions", [candidate])


def as_plan(candidate):
    return plan(commands(candidate))


def family(candidate):
    kind = candidate.get("family", candidate.get("type", "wait"))
    return "replace" if kind == "set_line" else kind


def object_key(candidate):
    first = commands(candidate)[0]
    for name in ("line", "station", "train"):
        if name in first:
            return name, first[name]
    return "global", 0


def command_identity(action):
    """Immutable command operands; optional fields remain distinct."""
    return tuple(
        (name, tuple(value) if isinstance(value, list) else value)
        for name, value in sorted(action.items())
    )


@lru_cache(maxsize=16384)
def _encoded_key(actions, duration):
    return json.dumps(
        {"actions": [dict(action) for action in actions], "duration": duration},
        sort_keys=True,
        separators=(",", ":"),
    )


def key(candidate):
    return _encoded_key(
        tuple(command_identity(action) for action in commands(candidate)),
        candidate.get("duration", 1),
    )


def catalog_hash(candidates):
    return hashlib.sha256("\n".join(key(item) for item in candidates).encode()).hexdigest()


def plan_catalog(observation, *, limit=192, seed=None):
    """Generate a native catalog with deterministic sampling."""
    if limit < 3:
        raise ValueError("plan catalog needs at least three slots")
    from minimetro_agent.engine.native import native_module

    native = native_module()
    rng = random.Random(int(observation.get("tick", 0)) if seed is None else seed)
    return native.plan_catalog(observation, limit, rng.getstate()[1])


def interrupt_hold(before, after):
    """An option ends early on public events; no private scheduler is consulted."""
    if after.get("terminal") or after.get("upgrade_offers"):
        return True
    if {s["id"] for s in before.get("stations", [])} != {
        s["id"] for s in after.get("stations", [])
    }:
        return True
    old = {s["id"]: float(s.get("pressure", 0)) for s in before.get("stations", [])}
    return any(
        float(s.get("pressure", 0)) >= 0.75 and old.get(s["id"], 0) < 0.75
        for s in after.get("stations", [])
    )
