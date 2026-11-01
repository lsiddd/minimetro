"""One actual engine episode, used by both collection and evaluation."""

from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy

from minimetro_agent.contracts import SCHEMA_VERSION, plan, rejected
from minimetro_agent.engine.native import NativeBatch


def option_safe_prefixes(traces, metrics, *, cap, decision_ticks, model):
    """Return aligned learning prefixes with a predictable pre-action cutoff.

    Collection/evaluation outputs remain untouched. A root is eligible only if
    every duration in its recorded catalog fits the remaining collection time.
    Once this fails, no later action or terminal outcome can rescue the suffix.
    Empty prefixes remain aligned here and must be excluded from auxiliary work.
    """
    if len(traces) != len(metrics):
        raise ValueError("provide one result per collected trace")
    prefixes, results, usage = [], [], []
    for trace, metric in zip(traces, metrics):
        prefix, result, cutoff = trace, metric, None
        start = int(trace[0]["observation"]["tick"]) if trace else 0
        for index, item in enumerate(trace):
            observation, training = item["observation"], item["decision"].training
            durations = [action.get("duration", 1) for action in training["catalog"]]
            if not durations or any(type(value) is not int or value < 1 for value in durations):
                raise ValueError("recorded action durations must be positive integers")
            remaining = cap - (int(observation["tick"]) - start)
            if remaining < decision_ticks * max(durations):
                tail = float(training["value"]) + model.potential(observation)
                if not math.isfinite(tail):
                    raise ValueError("the frozen prefix bootstrap must be finite")
                prefix, cutoff = trace[:index], int(observation["tick"])
                result = {
                    **metric,
                    "terminal": False,
                    "truncated": True,
                    "bootstrap_value": tail,
                    "tick": cutoff,
                    "ticks": sum(row["executed_ticks"] for row in prefix),
                    "score": float(observation["score"]),
                    "elapsed_seconds": float(observation.get("elapsed_seconds", 0.0)),
                    "decisions": len(prefix),
                    "rejected_decisions": sum(bool(row.get("rejected")) for row in prefix),
                    "metric_scope": "retained_learning_prefix_at_predictable_option_cutoff",
                }
                break
        used = sum(item["executed_ticks"] for item in prefix)
        consumed = int(metric["ticks"])
        if not 0 <= used <= consumed:
            raise RuntimeError("retained ticks exceed the collected interaction budget")
        prefixes.append(prefix)
        results.append(result)
        usage.append(
            {
                "episode": metric.get("episode"),
                "seed": metric.get("seed"),
                "consumed_ticks": consumed,
                "used_learning_ticks": used,
                "discarded_tail_ticks": consumed - used,
                "raw_decisions": len(trace),
                "used_learning_decisions": len(prefix),
                "discarded_tail_decisions": len(trace) - len(prefix),
                "cutoff_tick": cutoff,
            }
        )
    totals = {
        name: sum(row[name] for row in usage)
        for name in (
            "consumed_ticks",
            "used_learning_ticks",
            "discarded_tail_ticks",
            "raw_decisions",
            "used_learning_decisions",
            "discarded_tail_decisions",
        )
    }
    return (
        prefixes,
        results,
        {
            **totals,
            "episodes": usage,
            "scope": "training collection only; outcome-independent option-safe prefixes",
        },
    )


def step_decisions(engine, observations, decisions, limits, decision_ticks):
    """Execute plans once, then advance interruptible options in public chunks."""
    from minimetro_agent.features.plans import interrupt_hold

    targets = [
        min(limit, decision_ticks * int(decision.diagnostics.get("duration", 1)))
        if decision is not None
        else 0
        for decision, limit in zip(decisions, limits)
    ]
    result = engine.step(
        [decision.plan if decision else plan() for decision in decisions],
        [min(decision_ticks, target) for target in targets],
    )
    outcomes = result.get("outcomes", [[] for _ in decisions])
    starts = [int(value.get("tick", 0)) for value in observations]
    segments = [
        [
            {
                "offset_ticks": 0,
                "reward": float(after.get("score", 0)) - float(before.get("score", 0)),
            }
        ]
        for before, after in zip(observations, result["observations"])
    ]
    while True:
        states = result["observations"]
        executed = [
            max(0, int(state.get("tick", 0)) - start) for state, start in zip(states, starts)
        ]
        remaining = [
            min(decision_ticks, target - count)
            if count > 0 and count < target and not interrupt_hold(before, after)
            else 0
            for before, after, count, target in zip(observations, states, executed, targets)
        ]
        if not any(remaining):
            result["outcomes"] = outcomes
            result["executed_ticks"] = executed
            result["reward_segments"] = segments
            return result
        previous = [state.get("tick", 0) for state in states]
        result = engine.step([plan()] * len(decisions), remaining)
        for index, (before, after) in enumerate(zip(states, result["observations"])):
            if remaining[index]:
                segments[index].append(
                    {
                        "offset_ticks": executed[index],
                        "reward": float(after.get("score", 0)) - float(before.get("score", 0)),
                    }
                )
        if all(
            state.get("tick", 0) == tick for state, tick in zip(result["observations"], previous)
        ):
            result["outcomes"] = outcomes
            result["executed_ticks"] = executed
            result["reward_segments"] = segments
            return result


def recorded_behavior(decision):
    """V4 trajectories retain the actual likelihood context for later audits."""
    if "grammar_version" not in decision.diagnostics or not decision.training:
        return None
    training = decision.training
    result = {
        "schema_version": 1,
        "catalog": training["catalog"],
        "catalog_hash": decision.diagnostics["catalog_hash"],
        "action_index": training["action_index"],
        "log_probability": training["log_probability"],
        "value": training["value"],
        "exploration": training["exploration"],
        "context": training["context"],
        "hidden": training["hidden"].detach().cpu().tolist(),
    }
    return result


def record_feedback(policy, before, decision, following, outcomes, executed):
    inner = getattr(policy, "policy", policy)
    if hasattr(inner, "observe_transition"):
        inner.observe_transition(before, decision, following, outcomes, executed)
        # Collection has already completed or interrupted this option.
        inner.hold_until = int(following.get("tick", 0))


def bootstrap_value(policy, observation):
    if observation.get("terminal"):
        return 0.0
    if not callable(getattr(policy, "value", None)):
        return None
    value = float(policy.value(observation))
    return value if math.isfinite(value) else None


def act_policies(policies, observations, *, deterministic=False):
    """Batch shared models while keeping every policy's memory and RNG separate."""
    if len(policies) != len(observations):
        raise ValueError("provide one observation per policy")
    groups, decisions = {}, [None] * len(policies)
    for index, policy in enumerate(policies):
        method = getattr(type(policy), "act_batch", None)
        if callable(method) and hasattr(policy, "model"):
            groups.setdefault((type(policy), id(policy.model)), []).append(index)
        else:
            decisions[index] = policy.act(observations[index], deterministic=deterministic)
    for indices in groups.values():
        batch = [policies[index] for index in indices]
        results = type(batch[0]).act_batch(
            batch, [observations[index] for index in indices], deterministic=deterministic
        )
        if len(results) != len(indices):
            raise RuntimeError("batched policy returned an incorrect decision count")
        for index, result in zip(indices, results):
            decisions[index] = result
    return decisions


def play_episode(
    policy,
    *,
    seed,
    decision_ticks=60,
    max_ticks=36000,
    store=None,
    episode=0,
    on_decision=None,
    deterministic=False,
    engine_factory=NativeBatch,
):
    engine = engine_factory([seed])
    try:
        return _play_episode(
            policy,
            seed=seed,
            decision_ticks=decision_ticks,
            max_ticks=max_ticks,
            store=store,
            episode=episode,
            on_decision=on_decision,
            deterministic=deterministic,
            engine_factory=lambda _: engine,
        )
    finally:
        if hasattr(engine, "close"):
            engine.close()


def _play_episode(
    policy,
    *,
    seed,
    decision_ticks=60,
    max_ticks=36000,
    store=None,
    episode=0,
    on_decision=None,
    deterministic=False,
    engine_factory=NativeBatch,
):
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
        store.append(
            filename,
            {
                "type": "episode",
                "schema_version": SCHEMA_VERSION,
                "seed": seed,
                "map": observation.get("map", "London"),
                "mode": observation.get("mode", "Normal"),
            },
        )
    stalled = 0
    while (
        not observation.get("terminal")
        and int(observation.get("tick", 0)) - initial_tick < max_ticks
    ):
        tick = int(observation.get("tick", 0))
        peak_queue = max(
            peak_queue,
            max(
                (len(value.get("queue", [])) for value in observation.get("stations", [])),
                default=0,
            ),
        )
        before = time.perf_counter()
        decision = policy.act(observation, deterministic=deterministic)
        latency = (time.perf_counter() - before) * 1000
        if on_decision:
            on_decision(observation, decision, last_plan)
        remaining = max_ticks - (tick - initial_tick)
        result = step_decisions(engine, [observation], [decision], [remaining], decision_ticks)
        following = result["observations"][0]
        reward = float(following.get("score", 0)) - float(observation.get("score", 0))
        outcomes = result.get("outcomes", [[]])[0]
        executed = max(0, int(following.get("tick", 0)) - tick)
        record_feedback(policy, observation, decision, following, outcomes, executed)
        refused += int(rejected(outcomes))
        entry = {
            "observation": observation,
            "next_observation": following,
            "decision": decision,
            "reward": reward,
            "rejected": rejected(outcomes),
            "outcomes": outcomes,
            "executed_ticks": executed,
            "reward_segments": result["reward_segments"][0],
        }
        trace.append(entry)
        if store:
            store.append(
                filename,
                {
                    "type": "decision",
                    "tick": tick,
                    "plan": decision.plan,
                    "observation": observation,
                    "diagnostics": decision.diagnostics,
                    "outcomes": outcomes,
                    "executed_ticks": executed,
                    "reward_segments": result["reward_segments"][0],
                    "behavior": recorded_behavior(decision),
                },
            )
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
        return (
            ordered[min(len(ordered) - 1, int(fraction * (len(ordered) - 1)))] if ordered else 0.0
        )

    metrics = {
        "episode": episode,
        "seed": seed,
        "score": float(observation.get("score", 0)),
        "tick": int(observation.get("tick", 0)),
        "ticks": int(observation.get("tick", 0)) - initial_tick,
        "elapsed_seconds": float(observation.get("elapsed_seconds", 0)),
        "terminal": terminal,
        "truncated": not terminal,
        "decisions": decisions,
        "rejected_decisions": refused,
        "max_queue": max(peak_queue, max(queues, default=0)),
        "wall_seconds": elapsed,
        "decision_ms_p50": percentile(0.5),
        "decision_ms_p95": percentile(0.95),
        "planning_ticks": planning_ticks,
        "bootstrap_value": bootstrap_value(policy, observation),
        "environment_ticks_per_second": (int(observation.get("tick", 0)) - initial_tick)
        / max(elapsed, 1e-9),
    }
    if not terminal and getattr(policy, "last_bootstrap", None) is not None:
        metrics["bootstrap_evidence"] = deepcopy(policy.last_bootstrap)
    if store:
        store.append(filename, {"type": "result", **metrics})
        store.append("metrics.jsonl", metrics)
    return metrics, trace


def play_batch(
    policies,
    *,
    seeds,
    decision_ticks=60,
    max_ticks=36000,
    store=None,
    episodes=None,
    callbacks=None,
    engine=None,
    simulation_workers=None,
    deterministic=False,
    retain_inputs=True,
    catalog_workers=1,
):
    from minimetro_agent.engine.native import ParallelBatch

    count = len(policies)
    if (
        count < 1
        or len(seeds) != count
        or (episodes is not None and len(episodes) != count)
        or (callbacks is not None and len(callbacks) != count)
    ):
        raise ValueError("provide one seed, episode and callback per policy")
    if decision_ticks < 1 or max_ticks < 1:
        raise ValueError("episode tick budgets must be positive")
    if type(catalog_workers) is not int or catalog_workers < 1:
        raise ValueError("catalog workers must be a positive integer")
    created = engine is None
    if created:
        engine = ParallelBatch(seeds, workers=simulation_workers)
    try:
        with _catalog_workers(policies, catalog_workers):
            return _play_batch(
                policies,
                seeds=seeds,
                decision_ticks=decision_ticks,
                max_ticks=max_ticks,
                store=store,
                episodes=episodes,
                callbacks=callbacks,
                engine=engine,
                initial_observations=engine.observe() if created else None,
                deterministic=deterministic,
                retain_inputs=retain_inputs,
            )
    except BaseException:
        engine.close()
        raise


@contextmanager
def _catalog_workers(policies, count):
    supported = [policy for policy in policies if hasattr(policy, "candidate_executor")]
    if count == 1 or len(supported) < 2:
        yield
        return
    previous = [policy.candidate_executor for policy in supported]
    with ThreadPoolExecutor(
        max_workers=min(count, len(supported)), thread_name_prefix="plan-catalog"
    ) as executor:
        for policy in supported:
            policy.candidate_executor = executor
        try:
            yield
        finally:
            for policy, value in zip(supported, previous):
                policy.candidate_executor = value


def _play_batch(
    policies,
    *,
    seeds,
    decision_ticks=60,
    max_ticks=36000,
    store=None,
    episodes=None,
    callbacks=None,
    engine,
    initial_observations=None,
    deterministic=False,
    retain_inputs=True,
):
    """Collect independent episodes under frozen policies on persistent owners."""
    count = len(policies)
    episodes = episodes or list(range(count))
    callbacks = callbacks or [None] * count
    observations = initial_observations if initial_observations is not None else engine.reset(seeds)
    starts = [int(value.get("tick", 0)) for value in observations]
    traces = [[] for _ in policies]
    previous_plans = [plan() for _ in policies]
    latencies = [[] for _ in policies]
    peaks, refused, planning, stalls = [0] * count, [0] * count, [0] * count, [0] * count
    started = time.perf_counter()
    timing = {
        "policy_seconds": 0.0,
        "callback_seconds": 0.0,
        "simulation_seconds": 0.0,
        "record_seconds": 0.0,
    }
    files = [f"episodes/{episode:06d}.jsonl" for episode in episodes]
    for index, policy in enumerate(policies):
        policy.reset()
        if hasattr(policy, "retain_inputs"):
            policy.retain_inputs = retain_inputs
        if store:
            store.append(
                files[index],
                {
                    "type": "episode",
                    "schema_version": SCHEMA_VERSION,
                    "seed": seeds[index],
                    "map": observations[index].get("map", "London"),
                    "mode": observations[index].get("mode", "Normal"),
                },
            )
    while True:
        active = [
            not observation.get("terminal")
            and int(observation.get("tick", 0)) - starts[index] < max_ticks
            for index, observation in enumerate(observations)
        ]
        if not any(active):
            break
        indices = [index for index, running in enumerate(active) if running]
        before = time.perf_counter()
        selected = act_policies(
            [policies[index] for index in indices],
            [observations[index] for index in indices],
            deterministic=deterministic,
        )
        batch_latency = (time.perf_counter() - before) * 1000
        timing["policy_seconds"] += batch_latency / 1000
        decisions = [None] * count
        for index, decision in zip(indices, selected):
            decisions[index] = decision
            latencies[index].append(batch_latency)
        ticks = []
        before = time.perf_counter()
        for index, (policy, observation, running) in enumerate(zip(policies, observations, active)):
            if not running:
                ticks.append(0)
                continue
            peaks[index] = max(
                peaks[index],
                max(
                    (len(value.get("queue", [])) for value in observation.get("stations", [])),
                    default=0,
                ),
            )
            decision = decisions[index]
            if callbacks[index]:
                callbacks[index](observation, decision, previous_plans[index])
            ticks.append(max_ticks - (int(observation.get("tick", 0)) - starts[index]))
        timing["callback_seconds"] += time.perf_counter() - before
        before = time.perf_counter()
        result = step_decisions(engine, observations, decisions, ticks, decision_ticks)
        timing["simulation_seconds"] += time.perf_counter() - before
        before = time.perf_counter()
        following = result["observations"]
        outcomes = result.get("outcomes", [[] for _ in policies])
        for index, decision in enumerate(decisions):
            if decision is None:
                continue
            reward = float(following[index].get("score", 0)) - float(
                observations[index].get("score", 0)
            )
            executed = max(
                0, int(following[index].get("tick", 0)) - int(observations[index].get("tick", 0))
            )
            record_feedback(
                policies[index],
                observations[index],
                decision,
                following[index],
                outcomes[index],
                executed,
            )
            traces[index].append(
                {
                    "observation": decision.training.get("observation", observations[index]),
                    "next_observation": following[index],
                    "decision": decision,
                    "reward": reward,
                    "rejected": rejected(outcomes[index]),
                    "outcomes": outcomes[index],
                    "executed_ticks": executed,
                    "reward_segments": result["reward_segments"][index],
                }
            )
            refused[index] += int(rejected(outcomes[index]))
            planning[index] += decision.diagnostics.get("simulated_ticks", 0)
            executed = max(
                0, int(following[index].get("tick", 0)) - int(observations[index].get("tick", 0))
            )
            stalls[index] = stalls[index] + 1 if executed == 0 else 0
            if stalls[index] > 32:
                raise RuntimeError(f"simulation slot {index} made no progress for 32 decisions")
            if store:
                store.append(
                    files[index],
                    {
                        "type": "decision",
                        "tick": observations[index].get("tick", 0),
                        "plan": decision.plan,
                        "observation": decision.training.get("observation", observations[index]),
                        "diagnostics": decision.diagnostics,
                        "outcomes": outcomes[index],
                        "executed_ticks": executed,
                        "reward_segments": result["reward_segments"][index],
                        "behavior": recorded_behavior(decision),
                        "decision_ms": latencies[index][-1],
                    },
                )
            previous_plans[index] = decision.plan
        observations = following
        timing["record_seconds"] += time.perf_counter() - before
    duration = time.perf_counter() - started
    metrics = []
    for index, observation in enumerate(observations):
        ordered = sorted(latencies[index])

        def percentile(fraction):
            return (
                ordered[min(len(ordered) - 1, int(fraction * (len(ordered) - 1)))]
                if ordered
                else 0.0
            )

        terminal = bool(observation.get("terminal"))
        ticks = int(observation.get("tick", 0)) - starts[index]
        metric = {
            "episode": episodes[index],
            "seed": seeds[index],
            "score": float(observation.get("score", 0)),
            "tick": int(observation.get("tick", 0)),
            "ticks": ticks,
            "elapsed_seconds": float(observation.get("elapsed_seconds", 0)),
            "terminal": terminal,
            "truncated": not terminal,
            "decisions": len(traces[index]),
            "rejected_decisions": refused[index],
            "max_queue": max(
                peaks[index],
                max(
                    (len(value.get("queue", [])) for value in observation.get("stations", [])),
                    default=0,
                ),
            ),
            "decision_ms_p50": percentile(0.5),
            "decision_ms_p95": percentile(0.95),
            "planning_ticks": planning[index],
            "wall_seconds": duration,
            "collection_timing": {"scope": "whole_collection_batch", **timing},
            "bootstrap_value": bootstrap_value(policies[index], observation),
            "environment_ticks_per_second": ticks / max(duration, 1e-9),
        }
        if not terminal and getattr(policies[index], "last_bootstrap", None) is not None:
            metric["bootstrap_evidence"] = deepcopy(policies[index].last_bootstrap)
        metrics.append(metric)
        if store:
            store.append(files[index], {"type": "result", **metric})
            store.append("metrics.jsonl", metric)
    return metrics, traces, engine


class Collector:
    """Reuse simulator owners while parameters remain fixed for a whole batch."""

    def __init__(self, model, config, rng):
        self.model, self.config, self.rng = model, config, rng
        self.engine, self.size = None, 0

    def collect(self, episodes, cap, store, callback=None):
        from minimetro_agent.policy.loading import policy_for_model

        if self.engine is not None and self.size != len(episodes):
            self.close()
        version = self.model.parameter_version
        seeds = [int(self.rng.integers(1, 2**62)) for _ in episodes]
        policies = [
            policy_for_model(self.model, seed=int(self.rng.integers(2**32)), retain_inputs=True)
            for _ in episodes
        ]
        metrics, traces, self.engine = play_batch(
            policies,
            seeds=seeds,
            decision_ticks=self.config.decision_ticks,
            max_ticks=cap,
            store=store,
            episodes=episodes,
            callbacks=[callback] * len(episodes),
            engine=self.engine,
            simulation_workers=self.config.simulation_workers,
            catalog_workers=self.config.catalog_workers,
        )
        self.size = len(episodes)
        if version != self.model.parameter_version:
            raise RuntimeError("model weights changed during collection")
        return metrics, traces

    def close(self):
        if self.engine is not None:
            self.engine.close()
            self.engine = None
            self.size = 0
