"""Short sampled plans with paired scenarios and successive halving."""

from __future__ import annotations

import copy
import math
import random
import statistics
import time
from dataclasses import asdict, dataclass

from minimetro_agent.contracts import Decision, normalize_plan, plan, public_observation, rejected
from minimetro_agent.engine.native import ScenarioPool
from minimetro_agent.features.actions import action_key, catalog, preview
from minimetro_agent.runtime.belief import PublicBelief


@dataclass
class PlannerConfig:
    candidates: int = 8
    max_edits: int = 3
    horizon_ticks: int = 720
    decision_ticks: int = 60
    particles: int = 16
    random_fraction: float = 0.25
    margin: float = 0.1
    use_value: bool = False
    require_calibration: bool = True
    chunk_ticks: int = 12
    workers: int = 1

    def __post_init__(self):
        if not 2 <= self.candidates <= 64 or not 1 <= self.max_edits <= 3:
            raise ValueError("planner needs 2..64 candidates and 1..3 edits")
        if min(self.horizon_ticks, self.decision_ticks, self.chunk_ticks) < 1:
            raise ValueError("planner tick budgets must be positive")
        if not 1 <= self.particles <= 256 or not 0 <= self.random_fraction <= 1:
            raise ValueError("invalid particles or random proposal fraction")
        if type(self.workers) is not int or not 1 <= self.workers <= 256:
            raise ValueError("planner workers must be in 1..256")


def clone_policy(policy):
    return policy.fork() if hasattr(policy, "fork") else copy.deepcopy(policy)


def continuation_value_valid(calibration, *, allow_discount=False):
    """Search continuations sample actions, even when the deployed root is modal."""
    sampled = calibration.get("stochastic", calibration)
    return (
        bool(sampled.get("validated"))
        and not sampled.get("deterministic", False)
        and (allow_discount or sampled.get("gamma", 1.0) == 1.0)
    )


class SampledPlanner:
    name = "planner"

    def __init__(
        self,
        policy,
        *,
        config=None,
        seed=0,
        factory=None,
        budget_ms=None,
        belief=None,
        value_model=None,
    ):
        if (
            getattr(
                getattr(getattr(policy, "model", None), "config", None), "architecture_version", 0
            )
            >= 5
        ):
            raise ValueError("architecture v5 online search is not supported; use the policy agent")
        self.policy = policy
        self.config = config or PlannerConfig()
        self.rng = random.Random(seed)
        self._owned_factory = ScenarioPool(workers=self.config.workers) if factory is None else None
        self._external_factory = factory
        self.factory = self._owned_factory if factory is None else factory
        self.budget_ms = budget_ms
        self.belief = belief or PublicBelief(
            particles=self.config.particles, seed=seed, factory=factory, workers=self.config.workers
        )
        self._custom_belief = belief is not None
        self.value_model = value_model
        self.last_plan = plan()
        self._tick_cost_ewma = None
        self._last_budget_guard = None

    def reset(self):
        self.policy.reset()
        if self._custom_belief:
            self.belief.reset()
        else:
            self.belief.close()
            self.belief = PublicBelief(
                particles=self.config.particles,
                seed=self.rng.randrange(2**32),
                factory=self._external_factory,
                workers=self.config.workers,
            )
        self.last_plan = plan()

    def close(self):
        if self._owned_factory is not None:
            self._owned_factory.close()
        if hasattr(self.belief, "close"):
            self.belief.close()

    def candidate_plans(self, observation, reference, memory=None, deadline=None):
        plans = [plan(), normalize_plan(reference)]
        keys = {tuple(action_key(action) for action in value["actions"]) for value in plans}
        if (
            getattr(getattr(self.policy, "model", None), "config", None) is not None
            and self.policy.model.config.architecture_version == 4
        ):
            import torch

            from minimetro_agent.features.plans import as_plan

            # Complete v4 plans must survive proposal sampling intact.
            choices = self.policy.model.candidates(observation)
            with torch.no_grad():
                scores, _, _ = self.policy.model(
                    observation, choices, memory, contexts=[self.policy.context]
                )
            weights = scores.softmax(0).cpu().tolist()
            available = list(range(len(choices)))
            while available and len(plans) < self.config.candidates:
                if deadline is not None and time.perf_counter() >= deadline:
                    break
                index = (
                    self.rng.choice(available)
                    if self.rng.random() < self.config.random_fraction
                    else self.rng.choices(available, weights=[weights[i] for i in available])[0]
                )
                available.remove(index)
                candidate = as_plan(choices[index])
                key = tuple(action_key(action) for action in candidate["actions"])
                if key not in keys and len(candidate["actions"]) <= self.config.max_edits:
                    keys.add(key)
                    plans.append(candidate)
            return plans
        attempts = 0
        while len(plans) < self.config.candidates and attempts < self.config.candidates * 8:
            if deadline is not None and time.perf_counter() >= deadline:
                break
            attempts += 1
            current = public_observation(observation)
            proposer = clone_policy(self.policy)
            if hasattr(proposer, "reseed"):
                proposer.reseed(self.rng.randrange(2**63))
            if memory is not None and hasattr(proposer, "hidden"):
                proposer.hidden = memory.detach().clone()
            actions = []
            for _ in range(self.rng.randint(1, self.config.max_edits)):
                choices = catalog(current, seed=self.rng.randrange(2**32))
                if self.rng.random() < self.config.random_fraction:
                    action = self.rng.choice(choices)
                else:
                    action = proposer.act(current).plan["actions"][0]
                if action["type"] == "wait":
                    break
                actions.append(action)
                current = preview(current, action)
            candidate = plan(actions)
            key = tuple(action_key(action) for action in candidate["actions"])
            if key not in keys:
                plans.append(candidate)
                keys.add(key)
        return plans

    def _rollouts(self, observation, candidates, ids, seeds, deadline):
        observations = [observation for _ in ids for _ in seeds]
        paired_seeds = [seed for _ in ids for seed in seeds]
        batch = self.factory(observations, paired_seeds)
        try:
            return self._run_rollouts(
                observation, candidates, ids, seeds, deadline, paired_seeds, batch
            )
        finally:
            if self._owned_factory is None and hasattr(batch, "close"):
                batch.close()

    def _run_rollouts(self, observation, candidates, ids, seeds, deadline, paired_seeds, batch):
        initial_plans = [candidates[index] for index in ids for _ in seeds]
        result = batch.step(initial_plans, 0)
        states = result["observations"]
        invalid = [rejected(value) for value in result.get("outcomes", [None] * len(states))]
        if len(invalid) != len(states):
            invalid = [False] * len(states)
        policies = [clone_policy(self.policy) for _ in states]
        for policy, seed in zip(policies, paired_seeds):
            if hasattr(policy, "reseed"):
                # Independent policy draws across futures, paired across
                # candidate actions. These are the planner's own seeds.
                policy.reseed(seed ^ 0x6A09E667F3BCC909)
        advanced = [0] * len(states)
        continuation_at = [self.config.decision_ticks] * len(states)
        before_action = [observation] * len(states)
        previous_decisions = [Decision(value) for value in initial_plans]
        previous_outcomes = result.get("outcomes", [None] * len(states))
        action_ticks = [0] * len(states)
        uses_options = (
            getattr(
                getattr(getattr(self.policy, "model", None), "config", None),
                "architecture_version",
                0,
            )
            == 4
        )
        stalled = 0
        while any(
            tick < self.config.horizon_ticks and not state.get("terminal") and not bad
            for tick, state, bad in zip(advanced, states, invalid)
        ):
            if deadline is not None and time.perf_counter() >= deadline:
                break
            if deadline is not None and self._tick_cost_ewma is not None:
                remaining = sum(
                    max(0, self.config.horizon_ticks - tick)
                    for tick, state, bad in zip(advanced, states, invalid)
                    if not state.get("terminal") and not bad
                )
                estimate = 1.5 * self._tick_cost_ewma * remaining
                if estimate > max(0, deadline - time.perf_counter()):
                    self._last_budget_guard = "estimated_horizon_exceeds_remaining_budget"
                    break
            from minimetro_agent.features.plans import interrupt_hold

            needs_action = [
                not state.get("terminal")
                and (not bad or not uses_options)
                and (
                    bool(state.get("upgrade_offers"))
                    or tick >= target
                    or (uses_options and interrupt_hold(before, state))
                )
                for state, tick, target, bad, before in zip(
                    states, advanced, continuation_at, invalid, before_action
                )
            ]
            if any(needs_action):
                from minimetro_agent.runtime.collection import act_policies, record_feedback

                indices = [index for index, needed in enumerate(needs_action) if needed]
                for index in indices:
                    record_feedback(
                        policies[index],
                        before_action[index],
                        previous_decisions[index],
                        states[index],
                        previous_outcomes[index],
                        advanced[index] - action_ticks[index],
                    )
                decisions = act_policies(
                    [policies[index] for index in indices], [states[index] for index in indices]
                )
                continuations = [plan() for _ in states]
                for index, decision in zip(indices, decisions):
                    continuations[index] = decision.plan
                    before_action[index], previous_decisions[index] = states[index], decision
                    action_ticks[index] = advanced[index]
                    continuation_at[index] = advanced[index] + self.config.decision_ticks * int(
                        decision.diagnostics.get("duration", 1)
                    )
                committed = batch.step(continuations, 0)
                states = committed["observations"]
                for index in indices:
                    previous_outcomes[index] = committed.get("outcomes", [None] * len(states))[
                        index
                    ]
            ticks = [
                0
                if state.get("terminal") or bad
                else min(
                    self.config.chunk_ticks, self.config.horizon_ticks - tick, max(1, target - tick)
                )
                for state, tick, target, bad in zip(states, advanced, continuation_at, invalid)
            ]
            before = [int(state.get("tick", 0)) for state in states]
            step_started = time.perf_counter()
            result = batch.step([plan()] * len(states), ticks)
            step_duration = time.perf_counter() - step_started
            states = result["observations"]
            executed = result.get(
                "executed_ticks",
                [max(0, int(state.get("tick", 0)) - tick) for state, tick in zip(states, before)],
            )
            if sum(executed):
                cost = step_duration / sum(executed)
                self._tick_cost_ewma = (
                    cost
                    if self._tick_cost_ewma is None
                    else 0.8 * self._tick_cost_ewma + 0.2 * cost
                )
            advanced = [tick + count for tick, count in zip(advanced, executed)]
            stalled = stalled + 1 if not any(executed) else 0
            if stalled > 8:
                break
            if all(state.get("terminal") or bad for state, bad in zip(states, invalid)):
                break
        values = []
        from minimetro_agent.runtime.collection import record_feedback

        for index, (state, policy, bad) in enumerate(zip(states, policies, invalid)):
            record_feedback(
                policy,
                before_action[index],
                previous_decisions[index],
                state,
                previous_outcomes[index],
                advanced[index] - action_ticks[index],
            )
            value = float(state.get("score", 0)) - float(observation.get("score", 0))
            evaluator = self.value_model or policy
            if self.config.use_value and not state.get("terminal") and hasattr(evaluator, "value"):
                value += max(0.0, evaluator.value(state, memory=getattr(policy, "hidden", None)))
            values.append(None if bad or not math.isfinite(value) else value)
        output = {index: {} for index in ids}
        for offset, index in enumerate(ids):
            for seed_index, seed in enumerate(seeds):
                output[index][seed] = values[offset * len(seeds) + seed_index]
        complete = all(
            tick >= self.config.horizon_ticks or state.get("terminal") or bad
            for tick, state, bad in zip(advanced, states, invalid)
        )
        # An invalid proposal consumes no transport ticks. It must not make a
        # completed round appear to have simulated a zero-length horizon.
        surviving = [
            tick
            for tick, state, bad in zip(advanced, states, invalid)
            if not bad and not state.get("terminal")
        ]
        valid = [tick for tick, bad in zip(advanced, invalid) if not bad]
        horizon = min(surviving) if surviving else min(valid, default=0)
        return output, horizon, sum(advanced), len(states), complete

    def act(self, observation, *, deterministic=False, update_belief=True):
        started = time.perf_counter()
        # Leave time to serialize and deliver the fallback before the host's
        # deadline. A partial horizon is never accepted as a completed search.
        deadline = (
            started + max(0, self.budget_ms - 40) / 1000 if self.budget_ms is not None else None
        )
        self._last_budget_guard = None
        reference = self.policy.act(observation, deterministic=deterministic)
        if update_belief:
            self.belief.update(observation, self.last_plan)
        diagnostics = {
            **reference.diagnostics,
            "belief": dict(self.belief.diagnostics),
            "planner_config": asdict(self.config),
        }
        if self.config.require_calibration and not self.belief.diagnostics.get("calibrated"):
            self.last_plan = reference.plan
            return Decision(
                reference.plan,
                {
                    **diagnostics,
                    "fallback": "belief_uncalibrated",
                    "decision_ms": (time.perf_counter() - started) * 1000,
                },
                reference.training,
            )
        if deadline is not None and time.perf_counter() >= deadline:
            self.last_plan = reference.plan
            return Decision(
                reference.plan,
                {
                    **diagnostics,
                    "fallback": "deadline",
                    "decision_ms": (time.perf_counter() - started) * 1000,
                },
                reference.training,
            )
        if deadline is not None and self._tick_cost_ewma is not None:
            estimated = (
                1.5 * self._tick_cost_ewma * self.config.candidates * self.config.horizon_ticks
            )
            if estimated > deadline - time.perf_counter():
                self.last_plan = reference.plan
                return Decision(
                    reference.plan,
                    {
                        **diagnostics,
                        "fallback": "planning_budget_insufficient",
                        "estimated_first_round_ms": estimated * 1000,
                        "decision_ms": (time.perf_counter() - started) * 1000,
                    },
                    reference.training,
                )
        candidates = self.candidate_plans(
            observation, reference.plan, reference.training.get("hidden"), deadline
        )
        returns = {index: {} for index in range(len(candidates))}
        active = list(returns)
        rollouts = 0
        simulated_ticks = 0
        horizons = []
        future_seeds = self.belief.scenario_seeds(4)
        future_offset = 0
        for future_count in (1, 1, 2):
            if deadline is not None and time.perf_counter() >= deadline:
                break
            seeds = future_seeds[future_offset : future_offset + future_count]
            future_offset += future_count
            if not seeds:
                break
            values, horizon, ticks, count, complete = self._rollouts(
                observation, candidates, active, seeds, deadline
            )
            horizons.append(horizon)
            rollouts += count
            simulated_ticks += ticks
            if not complete:
                # Never rank a partial rollout as if it met the requested
                # horizon. Previously completed paired rounds remain usable.
                break
            for index in active:
                returns[index].update(values[index])

            def average(index):
                valid = [value for value in returns[index].values() if value is not None]
                return statistics.fmean(valid) if valid else -math.inf

            survivors = sorted(active, key=average, reverse=True)[: max(2, len(active) // 2)]
            if 1 not in survivors:
                survivors[-1] = 1  # The current policy remains the paired reference.
            active = list(dict.fromkeys(survivors))
        best, best_margin = 1, 0.0
        for index in active:
            values = returns[index]
            paired = [
                value - returns[1][seed]
                for seed, value in values.items()
                if value is not None and returns[1].get(seed) is not None
            ]
            if len(paired) < 2:
                continue
            stderr = statistics.stdev(paired) / math.sqrt(len(paired)) if len(paired) > 1 else 0.0
            margin = statistics.fmean(paired) - stderr - self.config.margin
            if margin > best_margin:
                best, best_margin = index, margin
        selected = candidates[best]
        self.last_plan = selected
        if "duration" in diagnostics:
            # The legacy online planner compares roots at one fixed interval.
            # Multi-interval options remain available in its continuations.
            diagnostics["duration"] = 1
            self.policy.hold_until = int(observation.get("tick", 0)) + self.config.decision_ticks
        summary = [
            {
                "index": index,
                "plan": candidate,
                "returns": [value for value in returns[index].values() if value is not None],
            }
            for index, candidate in enumerate(candidates)
        ]
        diagnostics.update(
            selected=best,
            improved_reference=best != 1,
            estimated_margin=best_margin,
            rollouts=rollouts,
            simulated_ticks=simulated_ticks,
            horizons=horizons,
            candidates=summary,
            decision_ms=(time.perf_counter() - started) * 1000,
            deadline_exceeded=deadline is not None and time.perf_counter() > deadline,
            value_is_conditional_on_policy=True,
            budget_guard=self._last_budget_guard,
            tick_cost_seconds_ewma=self._tick_cost_ewma,
        )
        return Decision(selected, diagnostics, reference.training)
