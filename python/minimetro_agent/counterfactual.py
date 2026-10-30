"""Budgeted public-scenario comparisons, calibrated on observed continuations.

No live checkpoint, game seed or private engine state enters this teacher.
Teacher targets describe their horizon and frozen continuation policy explicitly.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
import copy
import math
import random
import statistics
import time

import torch

from .contracts import Decision, plan
from .model import NeuralPolicy
from .native import ScenarioPool
from .plans import as_plan, family
from .transport_features import state_summary


class PredictionCalibration:
    def __init__(self):
        self.errors = defaultdict(lambda: deque(maxlen=64))

    def record(self, horizon, predicted, observed, deviation, *, predicted_states=None, observed_state=None):
        error = abs(observed - predicted) / max(5.0, deviation, abs(predicted) * .25)
        if predicted_states and observed_state is not None:
            # A correct zero score alone says little about queue/transport dynamics.
            state_errors = []
            for expected, actual in zip(zip(*predicted_states), observed_state):
                scale = max(.1, statistics.pstdev(expected))
                state_errors.append(abs(statistics.fmean(expected) - actual) / scale)
            error += statistics.fmean(state_errors)
        self.errors[int(horizon)].append(error)

    def confidence(self, horizon):
        errors = self.errors[int(horizon)]
        if len(errors) < 4:
            return 0.0
        return min(1.0, len(errors) / 16) * math.exp(-statistics.fmean(errors))

    def state_dict(self):
        return {str(horizon): list(errors) for horizon, errors in self.errors.items()}

    def load_state_dict(self, state):
        self.errors.clear()
        for horizon, errors in state.items():
            self.errors[int(horizon)].extend(errors)


@dataclass
class TeacherBudget:
    remaining: int
    spent: int = 0
    counters: dict = field(default_factory=dict)

    def reserve(self, amount):
        if amount > self.remaining:
            return False
        self.remaining -= amount
        self.spent += amount
        return True

    def record(self, event, *, source="collection", horizon=None, amount=1):
        row = self.counters.setdefault(source, {"events": {}, "horizons": {}})
        events = row["events"]
        events[event] = events.get(event, 0) + amount
        if horizon is not None:
            events = row["horizons"].setdefault(str(horizon), {})
            events[event] = events.get(event, 0) + amount

    def diagnostics(self):
        return {"remaining_ticks": self.remaining, "executed_ticks": self.spent,
                "sources": copy.deepcopy(self.counters)}


class CounterfactualTeacher:
    def __init__(self, model, *, calibration, budget, seed, workers=1, candidates=8,
                 particles=4, horizons=(720, 1800, 3600), decision_ticks=60,
                 use_value=False, policy_version=0, exploration=0.0, gamma=1.0, stop_event=None, pool=None,
                 source="collection"):
        if getattr(getattr(model, "config", None), "architecture_version", 0) >= 5:
            raise ValueError("architecture v5 counterfactual search is not supported")
        self.model = model
        self.calibration = calibration
        self.budget = budget
        self.rng = random.Random(seed)
        # Collection and replay reanalysis are sequential. A trainer can own one
        # pool for all roots while each teacher retains its own RNG/calibration.
        self.pool = ScenarioPool(workers=workers) if pool is None else pool
        self._owns_pool = pool is None
        self.candidates = candidates
        self.particles = particles
        self.horizons = tuple(horizons)
        self.decision_ticks = decision_ticks
        self.use_value = use_value
        self.policy_version = policy_version
        self.exploration = exploration
        self.gamma = gamma
        self.stop_event = stop_event
        self.pending = []
        self.source = source
        self._closed = False

    def _record(self, event, horizon=None, amount=1):
        self.budget.record(event, source=self.source, horizon=horizon, amount=amount)

    def _skip(self, reason, horizon=None):
        self._record("skipped_" + reason, horizon)
        return None

    def close(self):
        if not self._closed:
            for item in self.pending:
                self._record("unobserved_at_close", item["horizon"])
            self._closed = True
        if self._owns_pool:
            self.pool.close()

    def observe(self, observation):
        keep = []
        for item in self.pending:
            elapsed = int(observation.get("tick", 0)) - item["tick"]
            if elapsed >= item["horizon"] or observation.get("terminal"):
                if elapsed <= item["horizon"] + self.decision_ticks or observation.get("terminal"):
                    self.calibration.record(item["horizon"], item["mean"],
                                            float(observation.get("score", 0)) - item["score"], item["std"],
                                            predicted_states=item["states"], observed_state=state_summary(observation))
                    self._record("calibration_observations", item["horizon"])
                else:
                    self._record("missed_calibration_window", item["horizon"])
            else:
                keep.append(item)
        self.pending = keep

    def compare(self, observation, decision):
        started = time.perf_counter()
        self._record("attempts")
        try:
            return self._compare(observation, decision)
        except BaseException:
            self._record("exceptions")
            raise
        finally:
            self._record("wall_seconds", amount=time.perf_counter() - started)

    def _compare(self, observation, decision):
        from .episodes import act_policies, record_feedback
        from .planner import rejected

        training = decision.training
        catalog = training["catalog"]
        reference = training["action_index"]
        # Collection keeps invoking the callback after a shared budget is spent.
        # Even the smallest useful comparison needs two complete particle sets;
        # avoid another encoder pass when no comparison can possibly be funded.
        if len(catalog) < 2 or not self.horizons:
            return self._skip("insufficient_support")
        if self.budget.remaining < 2 * self.particles * min(self.horizons):
            return self._skip("budget_before_inference")
        with torch.no_grad():
            logits, _, root_hidden = self.model(observation, catalog, training["hidden"],
                                                contexts=[training.get("context", [0.0] * 32)])
        probabilities = logits.softmax(0).cpu().tolist()
        selected = [reference]
        # Include different operation families before spending remaining slots on
        # likely plans. A uniform component retains proposal coverage.
        groups = defaultdict(list)
        for index, candidate in enumerate(catalog):
            groups[family(candidate)].append(index)
        kinds = list(groups)
        self.rng.shuffle(kinds)
        for kind in kinds:
            values = groups[kind]
            index = self.rng.choice(values) if self.rng.random() < .25 else max(values, key=probabilities.__getitem__)
            if index not in selected:
                selected.append(index)
            if len(selected) >= self.candidates:
                break
        if len(selected) < 2:
            return self._skip("insufficient_proposals")
        affordable = [horizon for horizon in self.horizons
                      if len(selected) * self.particles * horizon <= self.budget.remaining]
        if not affordable:
            return self._skip("budget_after_proposals")
        horizon = self.rng.choice(affordable)
        reserved = len(selected) * self.particles * horizon
        if not self.budget.reserve(reserved):
            return self._skip("reservation", horizon)
        self._record("reserved_comparisons", horizon)
        self._record("candidate_count", horizon, len(selected))
        seeds = [self.rng.randrange(1, 2**63) for _ in range(self.particles)]
        paired = seeds * len(selected)
        batch = self.pool([observation] * len(paired), paired)
        initial_plans = [as_plan(catalog[index]) for index in selected for _ in seeds]
        committed = batch.step(initial_plans, 0)
        states = committed["observations"]
        bad = [rejected(outcome) for outcome in committed["outcomes"]]
        valid_candidates = [not any(bad[offset:offset + self.particles])
                            for offset in range(0, len(bad), self.particles)]
        # A rejected reference (or no complete alternative) can never yield a
        # paired label. The zero-tick commit consumed no simulation budget, so
        # refund it now instead of rolling out alternatives only to discard them.
        if not valid_candidates[0] or sum(valid_candidates) < 2:
            self.budget.remaining += reserved
            self.budget.spent -= reserved
            return self._skip("invalid_reference" if not valid_candidates[0] else "invalid_alternatives", horizon)
        policies = []
        for index, (seed, chosen) in enumerate(zip(paired, initial_plans)):
            policy = NeuralPolicy(self.model, seed=seed ^ 0x6A09E667, exploration=self.exploration)
            policy.hidden = root_hidden.detach().clone()
            policy.context = list(training.get("context", [0.0] * 32))
            policy.last_observation = observation
            policy.last_proposal = chosen
            policies.append(policy)
        advanced = [0] * len(states)
        discounted_returns = [0.0] * len(states)
        root_durations = [int(catalog[index].get("duration", 1)) * self.decision_ticks for index in selected for _ in seeds]
        due = list(root_durations)
        before_action = [observation] * len(states)
        previous_decisions = [Decision(chosen) for chosen in initial_plans]
        previous_outcomes = committed["outcomes"]
        action_tick = [0] * len(states)
        actual_ticks = 0
        complete = True
        while any(count < horizon and not state.get("terminal") and not invalid
                  for count, state, invalid in zip(advanced, states, bad)):
            if self.stop_event is not None and self.stop_event.is_set():
                complete = False
                break
            from .plans import interrupt_hold
            indices = [index for index, state in enumerate(states)
                       if not bad[index] and not state.get("terminal") and advanced[index] < horizon
                       and (advanced[index] >= due[index] or state.get("upgrade_offers")
                            or interrupt_hold(before_action[index], state))]
            for index in indices:
                record_feedback(policies[index], before_action[index], previous_decisions[index], states[index],
                                previous_outcomes[index], advanced[index] - action_tick[index])
            if indices:
                decisions = act_policies([policies[index] for index in indices], [states[index] for index in indices])
                plans = [plan()] * len(states)
                for index, choice in zip(indices, decisions):
                    before_action[index], previous_decisions[index] = states[index], choice
                    action_tick[index] = advanced[index]
                    plans[index] = choice.plan
                    due[index] = advanced[index] + self.decision_ticks * int(choice.diagnostics.get("duration", 1))
                result = batch.step(plans, 0)
                states = result["observations"]
                for index in indices:
                    previous_outcomes[index] = result["outcomes"][index]
            ticks = [min(self.decision_ticks, horizon - count) if not invalid and not state.get("terminal") else 0
                     for count, state, invalid in zip(advanced, states, bad)]
            before_scores = [float(state.get("score", 0)) for state in states]
            result = batch.step([plan()] * len(states), ticks)
            states = result["observations"]
            executed = result["executed_ticks"]
            for index, state in enumerate(states):
                discounted_returns[index] += self.gamma ** (advanced[index] / self.decision_ticks) * (
                    float(state.get("score", 0)) - before_scores[index])
            if not any(executed):
                complete = False
                break
            advanced = [count + ticks for count, ticks in zip(advanced, executed)]
            actual_ticks += sum(executed)
        # Reserve pessimistically, then account only for actual engine work.
        self.budget.remaining += reserved - actual_ticks
        self.budget.spent -= reserved - actual_ticks
        self._record("executed_ticks", horizon, actual_ticks)
        decision.diagnostics["simulated_ticks"] = decision.diagnostics.get("simulated_ticks", 0) + actual_ticks
        if not complete:
            return self._skip("incomplete_rollout", horizon)
        returns, short_returns, future_summaries = {}, {}, {}
        for offset, candidate_index in enumerate(selected):
            values, short, summaries = [], [], []
            for particle in range(self.particles):
                index = offset * self.particles + particle
                if bad[index]:
                    continue
                state = states[index]
                earned = float(state.get("score", 0)) - float(observation.get("score", 0))
                short.append(earned)
                record_feedback(policies[index], before_action[index], previous_decisions[index], state,
                                previous_outcomes[index], advanced[index] - action_tick[index])
                tail = policies[index].value(state) if self.use_value and not state.get("terminal") else 0.0
                values.append(discounted_returns[index] + self.gamma ** (advanced[index] / self.decision_ticks) * tail)
                summaries.append(state_summary(state))
            # Pairing requires the same set of valid futures, not a survivor mean.
            if len(values) == self.particles:
                returns[candidate_index], short_returns[candidate_index] = values, short
                future_summaries[candidate_index] = summaries
        if reference not in returns or len(returns) < 2:
            return self._skip("incomplete_pairing", horizon)
        reference_short = short_returns[reference]
        self.pending.append({"tick": int(observation.get("tick", 0)), "horizon": horizon,
                             "score": float(observation.get("score", 0)),
                             "mean": statistics.fmean(reference_short), "std": statistics.pstdev(reference_short),
                             "states": future_summaries[reference]})
        confidence = self.calibration.confidence(horizon)
        improvements, errors = {}, {}
        weights = dict(enumerate(probabilities))
        for index, values in returns.items():
            differences = [value - baseline for value, baseline in zip(values, returns[reference])]
            improvement = statistics.fmean(differences)
            error = statistics.stdev(differences) / math.sqrt(len(differences)) if len(differences) > 1 else math.inf
            improvements[index], errors[index] = improvement, error
        temperature = max(2.0, statistics.pstdev(improvements.values()))
        for index in returns:
            conservative = improvements[index] - errors[index]
            weights[index] = max(probabilities[index], 1e-5) * math.exp(max(-8, min(8, conservative / temperature)))
        total = sum(weights.values())
        target = [weights[index] / total for index in range(len(catalog))]
        best = max(returns, key=lambda index: improvements[index] - errors[index])
        positive_margin = improvements[best] - errors[best]
        # Zero policy weight until predictions have out-of-sample evidence. All
        # comparisons remain useful for the horizon-conditioned critic.
        weight = confidence if positive_margin > 0 else 0.0
        self._record("labels", horizon)
        self._record("positive_weight_labels" if weight > 0 else "zero_weight_labels", horizon)
        self._record("policy_weight_sum", horizon, weight)
        if confidence <= 0:
            self._record("uncalibrated_labels", horizon)
        if positive_margin <= 0:
            self._record("nonpositive_margin_labels", horizon)
        result = {"kind": "comparison", "catalog": catalog, "probabilities": target,
                  "weight": weight, "reference": reference, "best": best,
                  "horizon_ticks": horizon, "use_value": self.use_value,
                  "gamma": self.gamma, "decision_ticks": self.decision_ticks,
                  "continuation_exploration": self.exploration,
                  "policy_version": self.policy_version, "returns": {str(k): v for k, v in returns.items()},
                  "advantages": {str(k): v for k, v in improvements.items()},
                  "standard_errors": {str(k): v for k, v in errors.items()},
                  "prediction_confidence": confidence, "simulated_ticks": actual_ticks,
                  "scope": "approximate_public_scenarios_under_frozen_continuation_policy"}
        decision.diagnostics["counterfactual"] = {key: result[key] for key in
            ("reference", "best", "horizon_ticks", "weight", "prediction_confidence", "simulated_ticks")}
        return result
