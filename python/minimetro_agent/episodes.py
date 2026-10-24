"""One actual engine episode, used by both collection and evaluation."""
from __future__ import annotations

import time

from .contracts import SCHEMA_VERSION, plan
from .native import NativeBatch
from .planner import rejected


def play_episode(policy, *, seed, decision_ticks=60, max_ticks=36000, store=None,
                 episode=0, on_decision=None, deterministic=False, engine_factory=NativeBatch):
    engine = engine_factory([seed])
    observation = engine.observe()[0]
    initial_tick = int(observation.get("tick", 0))
    policy.reset()
    trace = []
    last_plan = plan()
    started = time.perf_counter()
    latencies, refused, planning_ticks, decisions, peak_queue = [], 0, 0, 0, 0
    filename = f"episodes/{episode:06d}.jsonl"
    if store:
        store.append(filename, {"type": "episode", "schema_version": SCHEMA_VERSION,
                                "seed": seed, "map": observation.get("map", "London"),
                                "mode": observation.get("mode", "Normal")})
    stalled = 0
    while not observation.get("terminal") and int(observation.get("tick", 0)) - initial_tick < max_ticks:
        tick = int(observation.get("tick", 0))
        peak_queue = max(peak_queue, max((len(value.get("queue", []))
                                        for value in observation.get("stations", [])), default=0))
        before = time.perf_counter()
        decision = policy.act(observation, deterministic=deterministic)
        latency = (time.perf_counter() - before) * 1000
        teacher = on_decision(observation, decision, last_plan) if on_decision else None
        remaining = max_ticks - (tick - initial_tick)
        result = engine.step([decision.plan], min(decision_ticks, remaining))
        following = result["observations"][0]
        reward = float(following.get("score", 0)) - float(observation.get("score", 0))
        outcomes = result.get("outcomes", [[]])[0]
        refused += int(rejected(outcomes))
        entry = {"observation": observation, "decision": decision, "reward": reward, "teacher": teacher}
        trace.append(entry)
        if store:
            store.append(filename, {"type": "decision", "tick": tick, "plan": decision.plan,
                                    "observation": observation, "diagnostics": decision.diagnostics,
                                    "outcomes": outcomes})
        planning_ticks += decision.diagnostics.get("simulated_ticks", 0)
        latencies.append(latency)
        decisions += 1
        stalled = stalled + 1 if following.get("tick") == observation.get("tick") else 0
        if stalled > 32:
            raise RuntimeError("simulation made no progress for 32 decisions")
        observation, last_plan = following, decision.plan
    elapsed = time.perf_counter() - started
    terminal = bool(observation.get("terminal"))
    queues = [len(station.get("queue", [])) for station in observation.get("stations", [])]
    ordered = sorted(latencies)
    def percentile(fraction):
        return ordered[min(len(ordered) - 1, int(fraction * (len(ordered) - 1)))] if ordered else 0.0
    metrics = {"episode": episode, "seed": seed, "score": float(observation.get("score", 0)),
               "tick": int(observation.get("tick", 0)), "ticks": int(observation.get("tick", 0)) - initial_tick,
               "elapsed_seconds": float(observation.get("elapsed_seconds", 0)), "terminal": terminal,
               "truncated": not terminal, "decisions": decisions, "rejected_decisions": refused,
               "max_queue": max(peak_queue, max(queues, default=0)), "wall_seconds": elapsed,
               "decision_ms_p50": percentile(0.5), "decision_ms_p95": percentile(0.95),
               "planning_ticks": planning_ticks,
               "environment_ticks_per_second": (int(observation.get("tick", 0)) - initial_tick) / max(elapsed, 1e-9)}
    if store:
        store.append(filename, {"type": "result", **metrics})
        store.append("metrics.jsonl", metrics)
    return metrics, trace


def play_batch(policies, *, seeds, decision_ticks=60, max_ticks=36000, store=None,
               episodes=None, callbacks=None, engine=None):
    """Collect independent episodes under frozen policies on persistent owners."""
    from .native import ParallelBatch
    count = len(policies)
    episodes = episodes or list(range(count))
    callbacks = callbacks or [None] * count
    if engine is None:
        engine = ParallelBatch(seeds, workers=count)
        observations = engine.observe()
    else:
        observations = engine.reset(seeds)
    starts = [int(value.get("tick", 0)) for value in observations]
    traces = [[] for _ in policies]
    previous_plans = [plan() for _ in policies]
    latencies = [[] for _ in policies]
    peaks, refused, planning, stalls = [0] * count, [0] * count, [0] * count, [0] * count
    started = time.perf_counter()
    files = [f"episodes/{episode:06d}.jsonl" for episode in episodes]
    for index, policy in enumerate(policies):
        policy.reset()
        if store:
            store.append(files[index], {"type": "episode", "schema_version": SCHEMA_VERSION,
                                       "seed": seeds[index], "map": observations[index].get("map", "London"),
                                       "mode": observations[index].get("mode", "Normal")})
    while True:
        active = [not observation.get("terminal") and int(observation.get("tick", 0)) - starts[index] < max_ticks
                  for index, observation in enumerate(observations)]
        if not any(active):
            break
        decisions, labels, ticks = [], [], []
        for index, (policy, observation, running) in enumerate(zip(policies, observations, active)):
            if not running:
                decisions.append(None)
                labels.append(None)
                ticks.append(0)
                continue
            peaks[index] = max(peaks[index], max((len(value.get("queue", []))
                                                  for value in observation.get("stations", [])), default=0))
            before = time.perf_counter()
            decision = policy.act(observation)
            latencies[index].append((time.perf_counter() - before) * 1000)
            label = callbacks[index](observation, decision, previous_plans[index]) if callbacks[index] else None
            decisions.append(decision)
            labels.append(label)
            ticks.append(min(decision_ticks, max_ticks - (int(observation.get("tick", 0)) - starts[index])))
        result = engine.step([decision.plan if decision else plan() for decision in decisions], ticks)
        following = result["observations"]
        outcomes = result.get("outcomes", [[] for _ in policies])
        for index, decision in enumerate(decisions):
            if decision is None:
                continue
            reward = float(following[index].get("score", 0)) - float(observations[index].get("score", 0))
            traces[index].append({"observation": observations[index], "decision": decision,
                                  "reward": reward, "teacher": labels[index]})
            refused[index] += int(rejected(outcomes[index]))
            planning[index] += decision.diagnostics.get("simulated_ticks", 0)
            executed = max(0, int(following[index].get("tick", 0)) - int(observations[index].get("tick", 0)))
            stalls[index] = stalls[index] + 1 if executed == 0 else 0
            if stalls[index] > 32:
                raise RuntimeError(f"simulation slot {index} made no progress for 32 decisions")
            if store:
                store.append(files[index], {"type": "decision", "tick": observations[index].get("tick", 0),
                                           "plan": decision.plan, "observation": observations[index],
                                           "diagnostics": decision.diagnostics, "outcomes": outcomes[index],
                                           "executed_ticks": executed, "teacher": labels[index],
                                           "decision_ms": latencies[index][-1]})
            previous_plans[index] = decision.plan
        observations = following
    duration = time.perf_counter() - started
    metrics = []
    for index, observation in enumerate(observations):
        ordered = sorted(latencies[index])
        def percentile(fraction):
            return ordered[min(len(ordered) - 1, int(fraction * (len(ordered) - 1)))] if ordered else 0.0
        terminal = bool(observation.get("terminal"))
        ticks = int(observation.get("tick", 0)) - starts[index]
        metric = {"episode": episodes[index], "seed": seeds[index], "score": float(observation.get("score", 0)),
                  "tick": int(observation.get("tick", 0)), "ticks": ticks,
                  "elapsed_seconds": float(observation.get("elapsed_seconds", 0)),
                  "terminal": terminal, "truncated": not terminal, "decisions": len(traces[index]),
                  "rejected_decisions": refused[index], "max_queue": max(peaks[index],
                  max((len(value.get("queue", [])) for value in observation.get("stations", [])), default=0)),
                  "decision_ms_p50": percentile(0.5), "decision_ms_p95": percentile(0.95),
                  "planning_ticks": planning[index], "wall_seconds": duration,
                  "environment_ticks_per_second": ticks / max(duration, 1e-9)}
        metrics.append(metric)
        if store:
            store.append(files[index], {"type": "result", **metric})
            store.append("metrics.jsonl", metric)
    return metrics, traces, engine
