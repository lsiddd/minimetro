"""Soft transfer acceptance estimated from information visible to a desktop player."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .london_attention import MOVE, History, LondonAttention

SNAPSHOT = (
    "carriages",
    "distance_to_from",
    "distance_to_pickup",
    "dst_on_own",
    "dst_on_target",
    "elapsed",
    "heading_alignment",
    "other_pressure",
    "other_queue",
    "own_route_size",
    "pickup_pressure",
    "pickup_queue",
    "same_line",
    "same_two_original",
    "score",
    "segment_length",
    "source_fleet",
    "src_on_own",
    "src_on_target",
    "stations",
    "stock_locomotives",
    "target_closed",
    "target_fleet",
    "target_route_size",
    "train_load",
    "trains",
    "tunnels",
    "x",
    "y",
)
HISTORICAL = (
    "accepted_130",
    "accepted_1560",
    "accepted_390",
    "accepted_780",
    "ever_accepted",
    "ever_refused",
    "failed_130",
    "failed_1560",
    "failed_390",
    "failed_780",
    "line_changed",
    "load_changed",
    "observed_before",
    "orders_130",
    "orders_1560",
    "orders_390",
    "orders_780",
    "previous_accepted",
    "previous_command",
    "previous_speed",
    "prior_accepted_age",
    "prior_command_age",
    "prior_refusal_age",
    "repeated_line",
    "repeated_segment",
    "same_position_since_observed",
)


def dist(a, b):
    return math.hypot(a["x"] - b["x"], a["y"] - b["y"])


def age(t, when):
    return 1 if when is None else min(1, (t - when) / 5200)


def age_class(t, last):
    return (
        0
        if last is None
        else 1 + int(np.searchsorted([65, 130, 260, 520, 1040, 2080, 4160], t - last, "left"))
    )


def move_features(o, action, train, mem, previous):
    _, line, src, dst, _, _ = action
    t = o["tick"]
    A = o["stations"][src]
    B = o["stations"][dst]
    T = train
    tid = T["id"]
    route = o["lines"][line]
    stops = route["stops"]
    ps = previous.get(tid)
    window = mem.get(tid, [])
    accept = next((r for r in reversed(window) if r[1]), None)
    reject = next((r for r in reversed(window) if not r[1]), None)
    previous_order = window[-1] if window else None

    def aname(r):
        return None if r is None else r[0]

    unitx = (A["x"] - B["x"]) / max(1e-6, dist(A, B))
    unity = (A["y"] - B["y"]) / max(1e-6, dist(A, B))
    same = T["line"] == line

    def fill(tr):
        return sum(len(car) for car in tr["passengers"])

    own = o["lines"][T["line"]]["stops"]
    snap = {
        "score": o["score"] / 1500,
        "elapsed": t / 65000,
        "trains": len(o["trains"]) / 10,
        "stations": len(o["stations"]) / 32,
        "same_line": same,
        "own_route_size": len(own) / 7,
        "target_route_size": len(stops) / 7,
        "target_closed": route["closed"],
        "target_fleet": sum(q["line"] == line for q in o["trains"]) / 4,
        "source_fleet": sum(q["line"] == T["line"] for q in o["trains"]) / 4,
        "src_on_target": A["id"] in stops,
        "dst_on_target": B["id"] in stops,
        "src_on_own": A["id"] in own,
        "dst_on_own": B["id"] in own,
        "same_two_original": len(stops) == 2 and A["id"] in stops and B["id"] in stops,
        "stock_locomotives": o["stock"]["locomotives"] / 6,
        "tunnels": o["stock"]["tunnels"] / 6,
        "train_load": fill(T) / 12,
        "carriages": T["carriages"] / 4,
        "distance_to_pickup": dist(T, A) / 550,
        "distance_to_from": dist(T, B) / 550,
        "segment_length": dist(A, B) / 550,
        "heading_alignment": unitx * math.cos(T["angle"]) + unity * math.sin(T["angle"]),
        "pickup_queue": len(A["queue"]) / 8,
        "pickup_pressure": A["pressure"],
        "other_queue": len(B["queue"]) / 8,
        "other_pressure": B["pressure"],
        "x": T["x"] / 550,
        "y": T["y"] / 550,
    }
    hist = {
        "observed_before": ps is not None,
        "previous_speed": dist(T, ps) / max(1, t - ps["tick"]) if ps else 0,
        "same_position_since_observed": ps is not None and dist(T, ps) < 0.01,
        "line_changed": ps is not None and ps["line"] != T["line"],
        "load_changed": ps is not None and ps["load"] != fill(T),
        "previous_command": previous_order is not None,
        "previous_accepted": bool(previous_order and previous_order[1]),
        "prior_command_age": age(t, aname(previous_order)),
        "prior_accepted_age": age(t, aname(accept)),
        "prior_refusal_age": age(t, aname(reject)),
        "ever_accepted": accept is not None,
        "ever_refused": reject is not None,
        "repeated_line": bool(previous_order and previous_order[2] == line),
        "repeated_segment": bool(previous_order and previous_order[3:5] == (A["id"], B["id"])),
    }
    for horizon in [130, 390, 780, 1560]:
        recent = [r for r in window if t - r[0] <= horizon]
        hist[f"orders_{horizon}"] = len(recent) / max(1, horizon / 65)
        hist[f"failed_{horizon}"] = sum(not r[1] for r in recent) / max(1, horizon / 65)
        hist[f"accepted_{horizon}"] = sum(r[1] for r in recent) / max(1, horizon / 65)
    return snap, hist, age_class(t, aname(accept))


class MoveHistory(History):
    def __init__(self):
        super().__init__()
        self.moves = {}
        self.previous = {}
        self.current = {}

    def capture(self, observation):
        self.current = {
            tr["id"]: dict(
                tick=observation["tick"],
                x=tr["x"],
                y=tr["y"],
                line=tr["line"],
                load=sum(map(len, tr["passengers"])),
            )
            for tr in observation["trains"]
        }
        return self.moves, self.previous

    def observe(self, tick, plan, ok):
        super().observe(tick, plan, ok)
        self.previous = self.current
        for move in plan["actions"]:
            if move["type"] == "move_train_to":
                tid = move["train"]
                record = (tick, bool(ok), move["line"], move["to"], move["from"])
                self.moves = {**self.moves, tid: (*self.moves.get(tid, ()), record)}


class LondonMoveAcceptanceAttention(LondonAttention):
    new_history = MoveHistory
    move_mean: torch.Tensor
    move_std: torch.Tensor
    move_weight: torch.Tensor
    move_bias: torch.Tensor
    move_scale: torch.Tensor
    move_offset: torch.Tensor

    def __init__(self, width=64, heads=4, depth=2, legality=True):
        super().__init__(width, heads, depth, legality)
        self.config["move_acceptance"] = True
        dimensions = len(SNAPSHOT) + len(HISTORICAL) + 9 + width
        self.register_buffer("move_mean", torch.zeros(dimensions))
        self.register_buffer("move_std", torch.ones(dimensions))
        self.register_buffer("move_weight", torch.zeros(dimensions))
        self.register_buffer("move_bias", torch.zeros(()))
        self.register_buffer("move_scale", torch.ones(()))
        self.register_buffer("move_offset", torch.zeros(()))
        self.move_strength = nn.Parameter(torch.tensor(0.30))

    def move_prior(self, fs, kind, line, origin, dest, tz, has_train):
        out = tz.new_zeros(tz.shape[:2])
        for i in torch.nonzero((kind == MOVE) & has_train).flatten().tolist():
            f = fs[i]
            if f.nt < 2:
                continue
            o = f.public
            ln, src, dst = int(line[i]), int(origin[i]), int(dest[i])
            stops = o["lines"][ln]["stops"]
            if (
                len(stops) == 2
                and o["stations"][src]["id"] in stops
                and o["stations"][dst]["id"] in stops
            ):
                continue
            key = ("move_acceptance", ln, src, dst)
            if key not in f.legal:
                public_features = []
                for tr in o["trains"]:
                    snap, hist, b = move_features(
                        o, (MOVE, ln, src, dst, 0, 0), tr, *f.move_context
                    )
                    public_features.append(
                        [
                            *(snap[k] for k in SNAPSHOT),
                            *(hist[k] for k in HISTORICAL),
                            *(float(k == b) for k in range(9)),
                        ]
                    )
                f.legal[key] = np.array(public_features, dtype=np.float32)
            features = torch.cat([tz.new_tensor(f.legal[key]), tz[i, : f.nt].detach()], dim=1)
            norm = ((features - self.move_mean) / self.move_std).clamp(-8, 8)
            logits = (norm @ self.move_weight + self.move_bias) * self.move_scale + self.move_offset
            out[i, : f.nt] = F.logsigmoid(logits) * self.move_strength
        return out
