"""Evaluation-only public-belief improvement with one complete learned option.

No learned weights are updated. The only controller is the supplied v4 policy;
search uses its recorded available grammar, own random seeds and public worlds.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import math
import random
import statistics
import time

from .belief import PublicBelief
from .contracts import Decision, plan, public_observation
from .episodes import record_feedback, step_decisions
from .native import ScenarioPool
from .planner import clone_policy, continuation_value_valid
from .plans import as_plan, family, interrupt_hold, key


@dataclass(frozen=True)
class OneOptionConfig:
    candidates: int = 4
    particles: int = 2
    decision_ticks: int = 60
    random_fraction: float = .25
    use_value: bool = True
    require_calibration: bool = True
    workers: int = 1
    margin: float = 0.0

    def __post_init__(self):
        if type(self.candidates) is not int or not 1 <= self.candidates <= 64 \
                or type(self.particles) is not int or not 1 <= self.particles <= 256 \
                or type(self.decision_ticks) is not int or self.decision_ticks != 60 \
                or type(self.workers) is not int or not 1 <= self.workers <= 256 \
                or not math.isfinite(self.random_fraction) or not 0 <= self.random_fraction <= 1 \
                or not math.isfinite(self.margin) or self.margin < 0:
            raise ValueError("invalid one-option planning configuration (architecture4 requires decision_ticks=60)")


def unsupported_public_reason(observation):
    """Constructor support checks, never a mask on the real policy's actions."""
    if observation.get("schema_version") != 1 or not observation.get("map"):
        return "unsupported_public_schema"
    stations = {row["id"] for row in observation.get("stations", [])}
    if len(stations) != len(observation.get("stations", [])):
        return "duplicate_public_station_ids"
    lines = {row["index"]: row for row in observation.get("lines", [])}
    if any(stop not in stations for row in lines.values() for stop in row.get("stops", [])):
        return "incomplete_public_geometry"
    if any(len(lines.get(row.get("line"), {}).get("stops", [])) < 2
           for row in observation.get("trains", [])):
        return "visible_train_without_active_route"
    return None


def projection_signature(observation):
    """Critical visible resources/topology; quantized poses/cargo are uncertain."""
    return (observation.get("tick"), observation.get("score"), observation.get("map"),
            observation.get("mode"), bool(observation.get("terminal")),
            tuple(sorted((row["id"], row.get("shape"), bool(row.get("interchange")))
                         for row in observation.get("stations", []))),
            tuple(sorted(observation.get("stock", {}).items())),
            tuple(sorted((row["index"], tuple(row.get("stops", [])), bool(row.get("closed")))
                         for row in observation.get("lines", []))),
            tuple(sorted((row["id"], row.get("line"), row.get("carriages", 0))
                         for row in observation.get("trains", []))))


class _CountedBatch:
    def __init__(self, batch, ledger, scope):
        self.batch, self.ledger, self.scope = batch, ledger, scope
        self.observations = batch.observe()

    def observe(self):
        return self.observations

    def step(self, plans, ticks):
        before = self.observations
        result = self.batch.step(plans, ticks)
        self.observations = result["observations"]
        executed = result.get("executed_ticks", [max(0, int(after.get("tick", 0)) - int(old.get("tick", 0)))
                                                  for old, after in zip(before, self.observations)])
        self.ledger[self.scope + "_ticks"] += sum(executed)
        self.ledger[self.scope + "_step_calls"] += 1
        return result

    def close(self):
        if hasattr(self.batch, "close"):
            self.batch.close()


class _CountedPool:
    def __init__(self, factory, ledger, scope):
        self.factory, self.ledger, self.scope = factory, ledger, scope
        self.current = None

    def __call__(self, observations, seeds):
        started = time.perf_counter()
        batch = self.factory(observations, seeds)
        if self.current is None or self.current.batch is not batch:
            if self.current is not None:
                self.current.close()
            self.current = _CountedBatch(batch, self.ledger, self.scope)
        else:
            self.current.observations = batch.observe()
        self.ledger[self.scope + "_reconstructions"] += 1
        self.ledger[self.scope + "_reconstruction_seconds"] += time.perf_counter() - started
        return self.current

    def close(self):
        if hasattr(self.factory, "close"):
            self.factory.close()
        elif self.current is not None:
            self.current.close()
        self.current = None


class OneOptionPlanner:
    """Opt-in v4 evaluation wrapper; K=1 is an exact policy passthrough."""
    name = "one_option_planner"
    _SEARCH_SEED_SALT = 0x6F6E655F6F707469  # Independent planner stream, never a live-game seed/fork.

    def __init__(self, policy, *, config=None, seed=0, factory=None, belief=None,
                 calibration=None, budget_ms=None):
        if getattr(getattr(getattr(policy, "model", None), "config", None), "architecture_version", None) != 4:
            raise ValueError("one-option evaluation currently supports architecture4 only")
        if budget_ms is not None and (not math.isfinite(budget_ms) or budget_ms < 0):
            raise ValueError("one-option budget_ms must be finite and nonnegative")
        self.policy, self.config = policy, config or OneOptionConfig()
        self.rng, self.budget_ms = random.Random(seed), budget_ms
        self.calibration = copy.deepcopy(calibration or {})
        self.belief, self._custom_belief = belief, belief is not None
        self._factory = factory
        self._search_pool = self._belief_pool = None
        self.last_plan = plan()
        self.ledger = {scope + suffix: 0 for scope in ("search", "belief")
                       for suffix in ("_ticks", "_step_calls", "_reconstructions", "_reconstruction_seconds")}

    def reseed(self, seed):
        self.policy.reseed(seed)
        self.rng.seed(int(seed) ^ self._SEARCH_SEED_SALT)

    def reset(self):
        self.policy.reset()
        self.last_plan = plan()
        if self.config.candidates == 1:
            return
        if self._custom_belief:
            self.belief.reset()
        elif self.belief is not None:
            self.belief.close()
            self.belief = None
            if self._belief_pool is not None:
                self._belief_pool.close()
                self._belief_pool = None

    def close(self):
        if self.config.candidates == 1:
            return
        if self.belief is not None and hasattr(self.belief, "close"):
            self.belief.close()
        for pool in (self._search_pool, self._belief_pool):
            if pool is not None:
                pool.close()

    def _ensure_belief(self):
        if self.belief is None:
            self._belief_pool = _CountedPool(ScenarioPool(workers=self.config.workers), self.ledger, "belief")
            self.belief = PublicBelief(particles=self.config.particles, seed=self.rng.randrange(2**63),
                                      factory=self._belief_pool, workers=self.config.workers)

    def _search(self, observations, seeds):
        if self._search_pool is None:
            factory = self._factory or ScenarioPool(workers=self.config.workers)
            self._search_pool = _CountedPool(factory, self.ledger, "search")
        return self._search_pool(observations, seeds)

    def _proposal_probabilities(self, observation, reference):
        import torch
        training = reference.training
        with torch.no_grad():
            scores, _, _ = self.policy.model(observation, training["catalog"], training["hidden"],
                                             contexts=[training["context"]])
        return scores.softmax(0).cpu().tolist()

    def _leaf_values(self, observations, policies):
        import torch
        model = self.policy.model
        with torch.no_grad():
            encoded = model.encode_batch(observations, contexts=[policy.context for policy in policies])
            memories = model.memory(encoded[2], torch.cat([policy.hidden for policy in policies]))
            values = model.value_head(memories).squeeze(-1) * model.return_scale
        return [float(value) + model.potential(observation) for value, observation in zip(values, observations)]

    def _candidates(self, observation, reference):
        catalog, chosen = reference.training["catalog"], reference.training["action_index"]
        probabilities = self._proposal_probabilities(observation, reference)
        if len(probabilities) != len(catalog) or any(not math.isfinite(value) or value < 0 for value in probabilities):
            raise ValueError("provide finite probabilities for the recorded available catalog")
        indices, seen = [chosen], {key(catalog[chosen])}
        available = [index for index in range(len(catalog)) if index != chosen]
        while available and len(indices) < self.config.candidates:
            weights = [probabilities[index] for index in available]
            selected = (self.rng.choice(available) if self.rng.random() < self.config.random_fraction or sum(weights) <= 0
                        else self.rng.choices(available, weights=weights, k=1)[0])
            available.remove(selected)
            if key(catalog[selected]) not in seen:
                indices.append(selected)
                seen.add(key(catalog[selected]))
        return [copy.deepcopy(catalog[index]) for index in indices], indices

    def act(self, observation, *, deterministic=False):
        started = time.perf_counter()
        # This is the ONLY live-policy draw. Planning draws use self.rng/forks.
        previous_context = getattr(self.policy, "context", [])
        previous_plan = (plan() if isinstance(previous_context, list) and len(previous_context) >= 12
                         and previous_context[11] and previous_context[10] else self.last_plan)
        reference = self.policy.act(observation, deterministic=deterministic)
        if self.config.candidates == 1 or reference.diagnostics.get("holding"):
            self.last_plan = reference.plan
            return reference
        visible, before = public_observation(observation), dict(self.ledger)
        deadline = started + self.budget_ms / 1000 if self.budget_ms is not None else None
        timing = {"reference_seconds": time.perf_counter() - started}

        def expired():
            return deadline is not None and time.perf_counter() >= deadline

        def finish(reason=None, *, candidate=None, extra=None):
            diagnostics = {**reference.diagnostics, "planner_mode": "one-option",
                           "planner_config": asdict(self.config), "evaluation_only": True,
                           "value_enabled": self.config.use_value,
                           "simulated_ticks": sum(self.ledger[scope + "_ticks"] - before[scope + "_ticks"]
                                                  for scope in ("search", "belief")),
                           "planning_ledger": {name: value - before[name] for name, value in self.ledger.items()},
                           "planning_timing": timing, "decision_ms": (time.perf_counter() - started) * 1000,
                           "deadline_exceeded": expired(), "belief_is_approximate": True,
                           "value_validation_scope": "own_policy_return_forecasts_not_action_ranking",
                           "r_only_duration_confound": not self.config.use_value,
                           **(extra or {})}
            if reason:
                diagnostics["fallback"] = reason
                self.last_plan = reference.plan
                return Decision(reference.plan, diagnostics, {})
            selected_plan = copy.deepcopy(as_plan(candidate))
            diagnostics["duration"] = candidate.get("duration", 1)
            diagnostics["family"] = family(candidate)
            self.policy.hold_until = int(visible.get("tick", 0)) + diagnostics["duration"] * self.config.decision_ticks
            self.policy.hold_observation = public_observation(visible)
            self.policy.last_observation = public_observation(visible)
            self.policy.last_proposal = copy.deepcopy(selected_plan)
            self.last_plan = selected_plan
            # Search selection is not distributed as the reference actor. Never
            # attach its log-probability as an on-policy PPO training sample.
            return Decision(selected_plan, diagnostics, {})

        unsupported = unsupported_public_reason(visible)
        if unsupported:
            return finish(unsupported)
        if self.config.use_value and not continuation_value_valid(self.calibration):
            return finish("value_uncalibrated")
        if expired():
            return finish("deadline")
        stage = time.perf_counter()
        try:
            self._ensure_belief()
            self.belief.update(visible, previous_plan)
        except (ValueError, RuntimeError, KeyError) as error:
            return finish("public_reconstruction_failed", extra={"reconstruction_error": str(error)})
        timing["belief_seconds"] = time.perf_counter() - stage
        if self.config.require_calibration and not self.belief.diagnostics.get("calibrated"):
            return finish("belief_uncalibrated")
        if expired():
            return finish("deadline")
        stage = time.perf_counter()
        candidates, catalog_indices = self._candidates(visible, reference)
        if any(type(row.get("duration", 1)) is not int or row.get("duration", 1) < 1 for row in candidates):
            raise ValueError("recorded option durations must be positive integers")
        timing["proposal_seconds"] = time.perf_counter() - stage
        if len(candidates) < 2:
            return finish("insufficient_candidates")
        seeds = self.belief.scenario_seeds(self.config.particles)
        if len(seeds) != self.config.particles:
            return finish("insufficient_particles")
        if expired():
            return finish("deadline")
        paired = seeds * len(candidates)
        stage = time.perf_counter()
        try:
            batch = self._search([public_observation(visible) for _ in paired], paired)
        except (ValueError, RuntimeError, KeyError) as error:
            return finish("public_reconstruction_failed", extra={"reconstruction_error": str(error)})
        initial = batch.observe()
        if len(initial) != len(paired) or any(projection_signature(row) != projection_signature(visible) for row in initial):
            return finish("public_projection_mismatch")
        if expired():
            return finish("deadline")
        expanded = [candidate for candidate in candidates for _ in seeds]
        decisions = [Decision(copy.deepcopy(as_plan(candidate)), {"duration": candidate.get("duration", 1)})
                     for candidate in expanded]
        targets = [self.config.decision_ticks * decision.diagnostics["duration"] for decision in decisions]
        result = step_decisions(batch, initial, decisions, targets, self.config.decision_ticks)
        states, outcomes = result["observations"], result.get("outcomes", [None] * len(paired))
        if len(states) != len(paired) or len(outcomes) != len(paired):
            raise RuntimeError("one-option simulation returned an incomplete batch")
        executed = [max(0, int(state.get("tick", 0)) - int(root.get("tick", 0))) for root, state in zip(initial, states)]
        boundaries = [bool(state.get("terminal")) or count >= target or interrupt_hold(root, state)
                      for root, state, count, target in zip(initial, states, executed, targets)]
        timing["search_seconds"] = time.perf_counter() - stage
        if not all(boundaries):
            return finish("incomplete_option_boundary")
        if expired():
            return finish("deadline")
        policies = [clone_policy(self.policy) for _ in states]
        for policy, decision, state, outcome, count in zip(policies, decisions, states, outcomes, executed):
            record_feedback(policy, visible, decision, state, outcome, count)
        active = [index for index, state in enumerate(states) if not state.get("terminal")]
        tails = [0.] * len(states)
        stage = time.perf_counter()
        if self.config.use_value and active:
            values = self._leaf_values([public_observation(states[index]) for index in active],
                                       [policies[index] for index in active])
            if len(values) != len(active):
                raise ValueError("provide one leaf value per nonterminal option boundary")
            for index, value in zip(active, values):
                tails[index] = float(value)
        timing["leaf_seconds"] = time.perf_counter() - stage
        if expired():
            return finish("deadline")
        returns = [float(state.get("score", 0)) - float(visible.get("score", 0)) + tail
                   for state, tail in zip(states, tails)]
        if not all(math.isfinite(value) for value in returns):
            return finish("nonfinite_leaf_value")
        scores = [statistics.fmean(returns[offset:offset + len(seeds)])
                  for offset in range(0, len(returns), len(seeds))]
        selected = max(range(len(scores)), key=lambda index: (scores[index], -index))
        if scores[selected] <= scores[0] + self.config.margin:
            selected = 0
        return finish(candidate=candidates[selected], extra={
            "selected": selected, "selected_catalog_index": catalog_indices[selected],
            "improved_reference": selected != 0, "estimated_advantage": scores[selected] - scores[0],
            "candidate_catalog_indices": catalog_indices, "candidate_durations": [row.get("duration", 1) for row in candidates],
            "candidate_plans": candidates, "scenario_seeds": seeds,
            "candidate_returns": [returns[offset:offset + len(seeds)] for offset in range(0, len(returns), len(seeds))],
            "option_executed_ticks": executed, "option_boundaries_complete": True,
            "leaf_value_queries": len(active) if self.config.use_value else 0,
            "comparison_scope": "one_complete_or_publicly_interrupted_option_then_own_policy_value"})
