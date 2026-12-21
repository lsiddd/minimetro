"""One actual engine episode, used by both collection and evaluation."""

from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field

from minimetro_agent.contracts import (
    CITIES,
    plan,
    rejected,
    reset_episode_policy,
    validate_episode_horizon,
)
from minimetro_agent.contracts import SCHEMA_VERSION as SCHEMA_VERSION
from minimetro_agent.engine.native import NativeBatch

from .episode_records import append_result, decision_record, episode_header
from .episode_records import recorded_behavior as recorded_behavior


def option_safe_prefixes(traces, metrics, *, cap, decision_ticks, model):
    """Return aligned learning prefixes with a predictable pre-action cutoff.

    Collection/evaluation outputs remain untouched. A root is eligible only if
    every duration in its recorded catalog fits the remaining collection time.
    Once this fails, no later action or terminal outcome can rescue the suffix.
    Empty prefixes remain aligned here and must be excluded from auxiliary work.
    """
    if len(traces) != len(metrics):
        raise ValueError("provide one result per collected trace")
    prefixes, results, cutoffs = [], [], []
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
        prefixes.append(prefix)
        results.append(result)
        cutoffs.append(cutoff)
    usage = collection_usage(
        metrics, traces, prefixes, cutoffs, scope="outcome-independent option-safe prefixes"
    )
    return prefixes, results, usage


def collection_usage(metrics, traces, retained, cutoffs, *, scope):
    """Account for every simulated tick, including interactions excluded from learning."""
    usage = []
    for metric, trace, prefix, cutoff in zip(metrics, traces, retained, cutoffs, strict=True):
        used = sum(item["executed_ticks"] for item in prefix)
        consumed = int(metric["ticks"])
        if not 0 <= used <= consumed:
            raise RuntimeError("retained ticks exceed the collected interaction budget")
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
    return {**totals, "episodes": usage, "scope": f"training collection only; {scope}"}


def step_decisions(engine, observations, decisions, limits, decision_ticks):
    """Execute plans once, then advance interruptible options in public chunks."""
    from minimetro_agent.features.plans import interrupt_hold

    if all(d is None or "advance_ticks" in d.diagnostics for d in decisions):
        result = engine.step(
            [d.plan if d else plan() for d in decisions],
            [
                min(limit, d.diagnostics["advance_ticks"]) if d else 0
                for d, limit in zip(decisions, limits, strict=True)
            ],
            events=True,
        )
        result["reward_segments"] = [
            [{"offset_ticks": 0, "reward": float(r)}] for r in result["rewards"]
        ]
        return result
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
    # The live host acknowledges a refused command at its next decision. End
    # only that slot's hold so collection can choose an alternative then too.
    targets = [
        min(target, decision_ticks) if rejected(outcome) else target
        for target, outcome in zip(targets, outcomes, strict=True)
    ]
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
    groups: dict[tuple[type, int], list[int]] = {}
    decisions = [None] * len(policies)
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
    record_behavior=False,
    score_only=False,
    city="London",
):
    validate_episode_horizon(decision_ticks, max_ticks)
    engine = open_episode_engine(engine_factory, [seed], city)
    try:
        results, traces = _collect_episodes(
            [policy],
            seeds=[seed],
            episodes=[episode],
            callbacks=[on_decision],
            observations=engine.observe(),
            engine=engine,
            decision_ticks=decision_ticks,
            max_ticks=max_ticks,
            store=store,
            deterministic=deterministic,
            batched=False,
            record_behavior=record_behavior,
            score_only=score_only,
        )
        return results[0], traces[0]
    finally:
        if hasattr(engine, "close"):
            engine.close()


def open_episode_engine(factory, seeds, city, **options):
    # Hosts have historically supplied single-city factories taking only seeds.
    if city not in CITIES:
        raise ValueError(f"unknown city: {city}")
    if city != "London":
        options["city"] = city
    return factory(seeds, **options)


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
    record_behavior=False,
    score_only=False,
    city="London",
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
    validate_episode_horizon(decision_ticks, max_ticks)
    if type(catalog_workers) is not int or catalog_workers < 1:
        raise ValueError("catalog workers must be a positive integer")
    created = engine is None
    if not created and city not in CITIES:
        raise ValueError(f"unknown city: {city}")
    if created:
        engine = open_episode_engine(ParallelBatch, seeds, city, workers=simulation_workers)
    try:
        with _catalog_workers(policies, catalog_workers):
            metrics, traces = _collect_episodes(
                policies,
                seeds=seeds,
                decision_ticks=decision_ticks,
                max_ticks=max_ticks,
                store=store,
                episodes=episodes if episodes is not None else list(range(count)),
                callbacks=callbacks if callbacks is not None else [None] * count,
                engine=engine,
                observations=engine.observe() if created else engine.reset(seeds),
                deterministic=deterministic,
                retain_inputs=retain_inputs,
                batched=True,
                record_behavior=record_behavior,
                score_only=score_only,
            )
            return metrics, traces, engine
    except BaseException:
        if created:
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


@dataclass
class _Episode:
    number: int
    seed: int
    start_tick: int
    record_behavior: bool
    score_only: bool
    previous_plan: dict = field(default_factory=plan)
    trace: list[dict] = field(default_factory=list)
    latencies: list[float] = field(default_factory=list)
    max_queue: int = 0
    rejected: int = 0
    planning_ticks: int = 0
    stalls: int = 0

    @property
    def filename(self):
        return f"episodes/{self.number:06d}.jsonl"

    def observe_queues(self, observation):
        for station in observation.get("stations", []):
            self.max_queue = max(self.max_queue, len(station.get("queue", [])))

    def record(
        self, decision, before, after, outcome, segments, executed, latency, *, store, batched
    ):
        self.observe_queues(before)
        self.latencies.append(latency)
        self.planning_ticks += decision.diagnostics.get("simulated_ticks", 0)
        self.previous_plan = decision.plan
        refused = rejected(outcome)
        self.rejected += int(refused)
        self.stalls = self.stalls + 1 if executed == 0 else 0
        if self.stalls > 32:
            raise RuntimeError(
                f"simulation episode {self.number} made no progress for 32 decisions"
            )

        # Individual recordings expose the live observation. Accelerated batch
        # traces may carry an input snapshot retained by the training policy.
        observation = decision.training.get("observation", before) if batched else before
        # A population learner ranks final game scores. Keep only durations
        # for its tick ledger; large catalogs can die after each decision.
        transition = {"executed_ticks": executed}
        if not self.score_only:
            transition.update(
                {
                    "observation": observation,
                    "next_observation": after,
                    "decision": decision,
                    "reward": float(after.get("score", 0)) - float(before.get("score", 0)),
                    "rejected": refused,
                    "outcomes": outcome,
                    "reward_segments": segments,
                }
            )
        self.trace.append(transition)
        if store:
            store.append(
                self.filename,
                decision_record(
                    decision,
                    tick=before.get("tick", 0),
                    observation=observation,
                    outcomes=outcome,
                    executed_ticks=executed,
                    reward_segments=segments,
                    decision_ms=latency if batched else None,
                    include_behavior=self.record_behavior,
                ),
            )

    def metrics(self, observation, policy, duration):
        self.observe_queues(observation)
        ordered = sorted(self.latencies)

        def percentile(fraction):
            return ordered[int(fraction * (len(ordered) - 1))] if ordered else 0.0

        tick = int(observation.get("tick", 0))
        ticks = tick - self.start_tick
        terminal = bool(observation.get("terminal"))
        metric = {
            "episode": self.number,
            "seed": self.seed,
            "map": observation.get("map", "London"),
            "score": float(observation.get("score", 0)),
            "tick": tick,
            "ticks": ticks,
            "elapsed_seconds": float(observation.get("elapsed_seconds", 0)),
            "terminal": terminal,
            "truncated": not terminal,
            "decisions": len(self.trace),
            "rejected_decisions": self.rejected,
            "max_queue": self.max_queue,
            "decision_ms_p50": percentile(0.5),
            "decision_ms_p95": percentile(0.95),
            "planning_ticks": self.planning_ticks,
            "wall_seconds": duration,
            "bootstrap_value": bootstrap_value(policy, observation),
            "environment_ticks_per_second": ticks / max(duration, 1e-9),
        }
        if not terminal and getattr(policy, "last_bootstrap", None) is not None:
            metric["bootstrap_evidence"] = deepcopy(policy.last_bootstrap)
        return metric


def _collect_episodes(
    policies,
    *,
    seeds,
    episodes,
    callbacks,
    observations,
    engine,
    decision_ticks,
    max_ticks,
    store,
    deterministic,
    batched,
    retain_inputs=True,
    record_behavior=False,
    score_only=False,
):
    """Advance all active slots, keeping each episode's feedback and records together."""
    if any(getattr(p, "event_clock", False) for p in policies):
        observations = engine.observe(controls=True)
    slots = [
        _Episode(number, seed, int(observation.get("tick", 0)), record_behavior, score_only)
        for number, seed, observation in zip(episodes, seeds, observations, strict=True)
    ]
    started = time.perf_counter()
    timing = dict.fromkeys(
        ("policy_seconds", "callback_seconds", "simulation_seconds", "record_seconds"), 0.0
    )
    for slot, policy, observation in zip(slots, policies, observations):
        reset_episode_policy(policy, decision_ticks)
        if batched and hasattr(policy, "retain_inputs"):
            policy.retain_inputs = retain_inputs
        if store:
            store.append(slot.filename, episode_header(slot.seed, observation))

    while True:
        remaining = [
            0
            if observation.get("terminal")
            else max(0, slot.start_tick + max_ticks - int(observation.get("tick", 0)))
            for slot, observation in zip(slots, observations)
        ]
        indices = [index for index, ticks in enumerate(remaining) if ticks]
        if not indices:
            break
        before = time.perf_counter()
        if batched:
            selected = act_policies(
                [policies[index] for index in indices],
                [observations[index] for index in indices],
                deterministic=deterministic,
            )
        else:
            selected = [policies[0].act(observations[0], deterministic=deterministic)]
        latency = (time.perf_counter() - before) * 1000
        timing["policy_seconds"] += latency / 1000
        before = time.perf_counter()
        decisions = [None] * len(slots)
        for index, decision in zip(indices, selected, strict=True):
            decisions[index] = decision
            if callbacks[index]:
                callbacks[index](observations[index], decision, slots[index].previous_plan)
        timing["callback_seconds"] += time.perf_counter() - before

        before = time.perf_counter()
        result = step_decisions(engine, observations, decisions, remaining, decision_ticks)
        timing["simulation_seconds"] += time.perf_counter() - before
        before = time.perf_counter()
        following = result["observations"]
        for index, decision in zip(indices, selected):
            executed = result["executed_ticks"][index]
            outcome = result["outcomes"][index]
            record_feedback(
                policies[index], observations[index], decision, following[index], outcome, executed
            )
            slots[index].record(
                decision,
                observations[index],
                following[index],
                outcome,
                result["reward_segments"][index],
                executed,
                latency,
                store=store,
                batched=batched,
            )
        observations = following
        timing["record_seconds"] += time.perf_counter() - before

    duration = time.perf_counter() - started
    metrics = []
    for slot, policy, observation in zip(slots, policies, observations):
        metric = slot.metrics(observation, policy, duration)
        if batched:
            metric["collection_timing"] = {"scope": "whole_collection_batch", **timing}
        metrics.append(metric)
        if store:
            append_result(store, slot.filename, metric)
    return metrics, [slot.trace for slot in slots]


class Collector:
    """Reuse simulator owners while parameters remain fixed for a whole batch."""

    def __init__(self, model, config, rng):
        self.model, self.config, self.rng = model, config, rng
        self.engine, self.size = None, 0

    def collect(self, episodes, cap, store, callback=None):
        from minimetro_agent.policy.loading import policy_for_model

        version = self.model.parameter_version
        seeds = [int(self.rng.integers(1, 2**62)) for _ in episodes]
        policies = [
            policy_for_model(self.model, seed=int(self.rng.integers(2**32))) for _ in episodes
        ]
        metrics, traces = self.collect_policies(
            policies,
            seeds,
            episodes,
            cap,
            store,
            callback,
            retain_inputs=self.config.algorithm == "recurrent_ppo",
        )
        if version != self.model.parameter_version:
            raise RuntimeError("model weights changed during collection")
        return metrics, traces

    def collect_policies(
        self, policies, seeds, episodes, cap, store, callback=None, *, retain_inputs=False
    ):
        if self.engine is not None and self.size != len(episodes):
            self.close()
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
            record_behavior=self.config.record_behavior,
            retain_inputs=retain_inputs,
            score_only=self.config.algorithm in {"cem", "afterstate", "dispatch"},
            city=self.config.city,
        )
        self.size = len(episodes)
        return metrics, traces

    def close(self):
        if self.engine is not None:
            self.engine.close()
            self.engine = None
            self.size = 0
