"""Simulation and training fixtures shared by multiple contract suites."""

import math
import threading
from copy import deepcopy
from itertools import combinations
from types import SimpleNamespace

import pytest
from minimetro_agent.contracts import plan
from minimetro_agent.engine.native import NativeBatch
from minimetro_agent.runtime import collection
from minimetro_agent.runtime.collection import record_feedback


def observation():
    return {
        "tick": 0,
        "score": 0.0,
        "terminal": False,
        "elapsed_seconds": 0.0,
        "stations": [
            {"id": 1, "x": 0.0, "y": 0.0, "shape": "Circle", "queue": [], "pressure": 0.0},
            {"id": 2, "x": 100.0, "y": 0.0, "shape": "Triangle", "queue": [], "pressure": 0.0},
        ],
        "lines": [{"index": 0, "stops": [], "closed": False}],
        "trains": [],
        "stock": {
            "locomotives": 1,
            "carriages": 0,
            "tunnels": 0,
            "interchanges": 0,
            "unlocked_lines": 1,
        },
    }


@pytest.fixture
def collector(monkeypatch):
    state = SimpleNamespace(calls=[], stop_after=None, stop_event=threading.Event())

    def play(policies, *, seeds, episodes, max_ticks, engine=None, store=None, **kwargs):
        engine = engine or SimpleNamespace(close=lambda: None)
        state.calls.append({"size": len(policies), "cap": max_ticks, "seeds": list(seeds)})
        metrics, traces = [], []
        for policy, seed, episode in zip(policies, seeds, episodes):
            policy.reset()
            policy.available_candidates = lambda _obs: [
                {
                    "type": "plan",
                    "actions": [{"type": "wait"}],
                    "family": "wait",
                    "duration": 4,
                    "grammar_version": 1,
                }
            ]
            before = observation()
            decision = policy.act(before)
            ticks = min(3, max_ticks)
            terminal = ticks == 3
            reward = float(1 + seed % 3)
            after = {
                **deepcopy(before),
                "tick": ticks,
                "score": reward,
                "elapsed_seconds": ticks / 60,
                "terminal": terminal,
            }
            outcome = {"accepted": True}
            record_feedback(policy, before, decision, after, outcome, ticks)
            metric = {
                "episode": episode,
                "seed": seed,
                "ticks": ticks,
                "tick": ticks,
                "score": reward,
                "elapsed_seconds": ticks / 60,
                "terminal": terminal,
                "truncated": not terminal,
                "bootstrap_value": 0.0 if terminal else policy.value(after),
            }
            traces.append(
                [
                    {
                        "observation": before,
                        "next_observation": after,
                        "decision": decision,
                        "reward": reward,
                        "executed_ticks": ticks,
                        "teacher": None,
                        "rejected": False,
                    }
                ]
            )
            metrics.append(metric)
            if store:
                file = f"episodes/{episode:06d}.jsonl"
                store.append(file, {"type": "episode", "seed": seed, "schema_version": 1})
                store.append(file, {"type": "result", **metric})
                store.append("metrics.jsonl", metric)
        if state.stop_after is not None and len(state.calls) >= state.stop_after:
            state.stop_event.set()
        return metrics, traces, engine

    monkeypatch.setattr(collection, "play_batch", play)
    return state


@pytest.fixture(scope="module")
def pending_transfer_witness():
    with NativeBatch([57001]) as engine:
        visible = engine.observe()[0]
        stations = visible["stations"]
        first, second = max(
            combinations(stations, 2),
            key=lambda pair: math.hypot(pair[0]["x"] - pair[1]["x"], pair[0]["y"] - pair[1]["y"]),
        )
        other = next(row for row in stations if row["id"] not in (first["id"], second["id"]))
        route = [first["id"], second["id"], other["id"]]
        setup = plan(
            [
                {"type": "set_line", "line": 0, "stops": route, "closed": False},
                {"type": "set_line", "line": 1, "stops": route[:2], "closed": False},
            ]
        )
        initial = engine.step([setup], 120)
        assert initial["outcomes"][0]["accepted"]
        before = initial["observations"][0]
        trains = {row["line"]: row["id"] for row in before["trains"]}
        checkpoint = engine.checkpoint()
        command_a = plan([{"type": "move_train", "train": trains[0], "line": 1}])
        command_b = plan([{"type": "move_train", "train": trains[1], "line": 0}])
        branch_a = engine.step([command_a], 60)
        future_a = engine.step([plan()], 1800)
        engine.restore(checkpoint)
        branch_b = engine.step([command_b], 60)
        future_b = engine.step([plan()], 1800)
        return {
            "before": before,
            "a": command_a,
            "b": command_b,
            "after_a": branch_a,
            "after_b": branch_b,
            "future_a": future_a,
            "future_b": future_b,
        }
