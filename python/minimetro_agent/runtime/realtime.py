"""Evaluate the deployed timing contract while the actual engine keeps running.

Unlike accelerated collection, inference time here consumes real game time.
Only public observations cross to the single policy worker.
"""

from __future__ import annotations

import copy
import math
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

from minimetro_agent.contracts import (
    plan,
    public_observation,
    rejected,
    reset_episode_policy,
    validate_episode_horizon,
)
from minimetro_agent.engine import native
from minimetro_agent.engine.native import NativeBatch
from minimetro_agent.runtime.collection import open_episode_engine
from minimetro_agent.runtime.service import confirm_host_action, prepare_background_belief


def _decide(
    policy,
    observation,
    history,
    previous_plan,
    previous_outcome,
    previous,
    background,
    deterministic=True,
):
    inner = getattr(policy, "policy", policy)
    confirm_host_action(inner, observation, previous_plan, previous_outcome, previous)
    consume = getattr(inner, "consume", None)
    if consume:
        for item in history:
            if item.get("tick", 0) < observation.get("tick", 0):
                consume(item)
    if hasattr(policy, "last_plan"):
        policy.last_plan = previous_plan
    if background is not None:
        prepare_background_belief(policy, background, 0, observation, previous_plan)
        return policy.act(observation, deterministic=deterministic, update_belief=False)
    return policy.act(observation, deterministic=deterministic)


def play_realtime_episode(
    policy,
    *,
    seed,
    decision_ticks=60,
    max_ticks=36000,
    budget_ms=200,
    store=None,
    episode=0,
    deterministic=True,
    engine_factory=NativeBatch,
    city="London",
    **_,
):
    validate_episode_horizon(decision_ticks, max_ticks)
    if budget_ms is None:
        budget_ms = 200
    if not math.isfinite(budget_ms) or budget_ms <= 0:
        raise ValueError("realtime budget_ms must be finite and positive")
    with ExitStack() as resources:
        engine = open_episode_engine(engine_factory, [seed], city)
        if hasattr(engine, "close"):
            resources.callback(engine.close)
        observation = engine.observe()[0]
        initial_tick = int(observation.get("tick", 0))
        reset_episode_policy(policy, decision_ticks)
        if hasattr(policy, "budget_ms"):
            policy.budget_ms = max(0, budget_ms - 10)
        filename = f"episodes/{episode:06d}.jsonl"
        if store:
            store.append(
                filename,
                {
                    "type": "episode",
                    "schema_version": 1,
                    "seed": seed,
                    "map": observation.get("map", "London"),
                    "mode": observation.get("mode", "Normal"),
                    "evaluation_mode": "realtime",
                },
            )
        background = None
        if hasattr(policy, "belief"):
            from minimetro_agent.runtime.service import BackgroundBelief

            background = BackgroundBelief()
            resources.callback(background.close)
        # Join inference before releasing the background belief or the engine.
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="agent-evaluation")
        resources.callback(pool.shutdown, wait=True, cancel_futures=True)
        pending = None
        submitted = 0.0
        expired = False
        stalled_upgrades = 0
        # The desktop asks at least once per simulated second. A slow learned
        # option still sees public interruptions between its regular decisions.
        poll_ticks = min(60, decision_ticks)
        next_poll_tick = initial_tick
        last_request_observation = None
        last_plan = plan()
        last_outcome = None
        previous = None
        history = []
        latencies = []
        refusals = timeouts = stale = decisions = planning_ticks = 0
        peak_queue = 0
        started = previous_wall = last_sensor = time.perf_counter()
        accumulator = 0.0
        while (
            not observation.get("terminal")
            and int(observation.get("tick", 0)) - initial_tick < max_ticks
        ):
            now = time.perf_counter()
            elapsed_wall = now - previous_wall
            previous_wall = now
            if observation.get("upgrade_offers"):
                # This pause belongs to the game's rules. Never catch its wall
                # time up as transport ticks after the choice is accepted.
                accumulator = 0.0
            else:
                accumulator += elapsed_wall
                remaining = max_ticks - (int(observation.get("tick", 0)) - initial_tick)
                ticks = min(int(accumulator * 60), remaining, 256)
                if ticks:
                    result = engine.step([plan()], ticks)
                    observation = result["observations"][0]
                    accumulator = max(0.0, accumulator - ticks / 60)
                    if observation.get("upgrade_offers"):
                        accumulator = 0.0
            peak_queue = max(
                peak_queue,
                max(
                    (len(station.get("queue", [])) for station in observation.get("stations", [])),
                    default=0,
                ),
            )
            if (
                observation.get("terminal")
                or observation.get("tick", 0) - initial_tick >= max_ticks
            ):
                break
            sensor_due = now - last_sensor >= min(0.1, poll_ticks / 60)
            if sensor_due:
                history.append(public_observation(observation))
                history = history[-32:]
                last_sensor = now
            if pending is not None and now - submitted > budget_ms / 1000 and not expired:
                expired = True
                timeouts += 1
            if pending is not None and pending[0].done():
                future, source = pending
                latency = (time.perf_counter() - submitted) * 1000
                decision = future.result()
                latencies.append(latency)
                decisions += 1
                planning_ticks += decision.diagnostics.get("simulated_ticks", 0)
                actual_plan = plan()
                reason = None
                if latency > budget_ms and not expired:
                    # Advancing the city may have crossed the deadline during
                    # this iteration, after the loop's initial clock sample.
                    expired = True
                    timeouts += 1
                if expired:
                    reason = "deadline"
                elif not native.public_structure_compatible(source, observation):
                    stale += 1
                    reason = "structural_revision"
                if reason:
                    outcome = {"accepted": False, "applied": 0, "reason": reason}
                    last_outcome = "discarded"
                else:
                    actual_plan = decision.plan
                    committed = engine.step([actual_plan], 0)
                    outcome = committed["outcomes"][0]
                    observation = committed["observations"][0]
                    refusals += int(rejected(outcome))
                    last_outcome = "accepted" if outcome.get("accepted") else "rejected"
                last_plan = actual_plan if outcome.get("accepted") else plan()
                previous = (source, decision)
                if store:
                    store.append(
                        filename,
                        {
                            "type": "decision",
                            "tick": observation["tick"],
                            "observation_tick": source["tick"],
                            "plan": actual_plan,
                            **({"proposed_plan": decision.plan} if reason else {}),
                            "observation": source,
                            "disposition": last_outcome,
                            "outcomes": outcome,
                            "diagnostics": {
                                **decision.diagnostics,
                                "response_ms": latency,
                                "discard_reason": reason,
                            },
                        },
                    )
                if source.get("upgrade_offers") and observation.get("upgrade_offers"):
                    stalled_upgrades += 1
                    if stalled_upgrades >= 32:
                        raise RuntimeError("pending upgrade was unresolved for 32 decisions")
                else:
                    stalled_upgrades = 0
                pending = None
            tick = int(observation.get("tick", 0))
            heartbeat = tick >= next_poll_tick
            public_event = (
                pending is None
                and sensor_due
                and (
                    bool(observation.get("upgrade_offers"))
                    or last_request_observation is None
                    or not native.public_structure_compatible(last_request_observation, observation)
                )
            )
            if pending is None and (heartbeat or public_event):
                source = public_observation(observation)
                submitted = time.perf_counter()
                future = pool.submit(
                    _decide,
                    policy,
                    source,
                    copy.deepcopy(history),
                    copy.deepcopy(last_plan),
                    last_outcome,
                    previous,
                    background,
                    deterministic,
                )
                pending = (future, source)
                expired = False
                if heartbeat:
                    # Revision/upgrade wakeups do not shift the regular policy clock.
                    next_poll_tick += ((tick - next_poll_tick) // poll_ticks + 1) * poll_ticks
                last_request_observation = source
                history.clear()
                last_plan = plan()
                last_outcome = None
            # A short cooperative wait limits CPU spin; transport/physics are
            # still advanced by the elapsed wall time on the following pass.
            time.sleep(0.001)
    elapsed = time.perf_counter() - started
    ordered = sorted(latencies)

    def percentile(fraction):
        return (
            ordered[min(len(ordered) - 1, int(fraction * (len(ordered) - 1)))] if ordered else 0.0
        )

    terminal = bool(observation.get("terminal"))
    metrics = {
        "episode": episode,
        "seed": seed,
        "map": observation.get("map", "London"),
        "score": float(observation.get("score", 0)),
        "tick": int(observation.get("tick", 0)),
        "ticks": int(observation.get("tick", 0)) - initial_tick,
        "elapsed_seconds": float(observation.get("elapsed_seconds", 0)),
        "terminal": terminal,
        "truncated": not terminal,
        "decisions": decisions,
        "rejected_decisions": refusals,
        "deadline_misses": timeouts,
        "stale_decisions": stale,
        "max_queue": peak_queue,
        "wall_seconds": elapsed,
        "decision_ms_p50": percentile(0.5),
        "decision_ms_p95": percentile(0.95),
        "planning_ticks": planning_ticks,
        "pending_at_end": pending is not None,
        "environment_ticks_per_second": (int(observation.get("tick", 0)) - initial_tick)
        / max(elapsed, 1e-9),
        "evaluation_mode": "realtime",
        "budget_ms": budget_ms,
    }
    metrics["scope"] = (
        "wall_clock_headless_with_deployed_belief_scheduling_without_graphics_or_socket_io"
    )
    if store:
        store.append(filename, {"type": "result", **metrics})
        store.append("metrics.jsonl", metrics)
    return metrics, []
