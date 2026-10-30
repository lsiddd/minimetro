"""Experimental fresh-data recurrent Q(lambda) over public complete plans.

Peng-style targets follow PQN equations 18-19 (Gallici et al., 2025):
https://arxiv.org/html/2407.04811v6 . Watkins trace cutting is a separate option.
Gamma=1, partial observations, graph recurrence and the R2D2 value transform
are adaptations; the paper's convergence assumptions do not cover this system.
No target network, historical replay, teacher, ensemble or quantiles are used.
"""
from __future__ import annotations

import copy
from contextlib import nullcontext
from dataclasses import dataclass
import math
import statistics
import time

import torch
from torch import nn
from torch.nn import functional as F

from .contracts import Decision, plan, public_observation
from .model import NeuralPolicy, candidate_catalogs
from .plans import catalog_hash, family, interrupt_hold, key
from .ppo import recurrent_workspace, sequence_scores, transition_reward
from .transport_model import TransportPolicyValue

TRANSFORM_EPSILON = 1e-3


def value_transform(value):
    """Signed sqrt plus linear term; stable and differentiable at zero."""
    magnitude = torch.where(value >= 0, value, -value)
    base = magnitude / ((magnitude + 1).sqrt() + 1)
    return torch.where(value >= 0, base, -base) + TRANSFORM_EPSILON * value


def inverse_value_transform(value):
    # Set t=sqrt(|Q|+1)-1, then solve eps*t^2+(1+2eps)*t=|h(Q)|.
    # This rationalized root avoids subtracting nearly equal numbers at zero.
    magnitude = torch.where(value >= 0, value, -value)
    linear = 1 + 2 * TRANSFORM_EPSILON
    root = 2 * magnitude / (linear + (linear * linear + 4 * TRANSFORM_EPSILON * magnitude).sqrt())
    raw = root * (root + 2)
    return torch.where(value >= 0, raw, -raw)


class RecurrentPlanQ(TransportPolicyValue):
    def __init__(self, config):
        if config.architecture_version != 6 or config.shaping_coefficient != 0:
            raise ValueError("RecurrentPlanQ requires architecture6 and raw rewards")
        super().__init__(config)
        # Keep shared graph/history/plan modules; remove unrelated actor and
        # auxiliary heads instead of mistaking normalized log-probabilities for Q.
        for name in ("family_head", "object_head", "action_head", "value_head", "value_quantiles", "q_heads",
                     "transition_head", "future_head", "goal_project", "horizon_head"):
            delattr(self, name)
        width = config.width
        self.q_head = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.LayerNorm(width), nn.Linear(width, 1))
        self.lazy_inference = False

    def score_batch(self, observations, action_lists, encoded, hidden):
        embeddings, graph_ids, _ = self.plan_embeddings(observations, action_lists, encoded)
        transformed = self.q_head(torch.cat((hidden[graph_ids], embeddings), 1)).squeeze(-1)
        scores = list(inverse_value_transform(transformed).split([len(actions) for actions in action_lists]))
        return scores, torch.stack([row.max() for row in scores])

    def auxiliary(self, *args, **kwargs):
        raise ValueError("architecture6 does not support auxiliary/replay objectives")


@dataclass
class EpsilonClock:
    start: float
    end: float
    decay_decisions: int
    decisions: int = 0

    def __post_init__(self):
        if not (math.isfinite(self.start) and math.isfinite(self.end)
                and 0 <= self.end <= self.start <= 1) or type(self.decay_decisions) is not int \
                or self.decay_decisions < 1 or type(self.decisions) is not int or self.decisions < 0:
            raise ValueError("invalid Q epsilon schedule or consumed-decision counter")

    def next(self):
        epsilon = self.start + min(1.0, self.decisions / self.decay_decisions) * (self.end - self.start)
        self.decisions += 1
        return epsilon


def greedy_index(actions, values):
    """Canonical exact-tie breaking, independent of catalog row positions."""
    maximum = max(values)
    return min((index for index, value in enumerate(values) if value == maximum), key=lambda index: key(actions[index]))


class QPolicy(NeuralPolicy):
    def __init__(self, model, *, seed=0, exploration=0.0, retain_inputs=False, exploration_clock=None):
        if model.config.architecture_version != 6:
            raise ValueError("QPolicy requires architecture6")
        if not math.isfinite(exploration) or not 0 <= exploration <= 1:
            raise ValueError("Q exploration probability must be in [0,1]")
        super().__init__(model, seed=seed, exploration=exploration, retain_inputs=retain_inputs)
        self.exploration_clock = exploration_clock
        self.last_bootstrap = None

    def reset(self):
        super().reset()
        self.last_bootstrap = None

    def fork(self):
        value = super().fork()
        value.exploration_clock = copy.deepcopy(self.exploration_clock)
        value.last_bootstrap = copy.deepcopy(self.last_bootstrap)
        return value

    @staticmethod
    def act_batch(policies, observations, *, deterministic=False):
        if len(policies) != len(observations):
            raise ValueError("provide one observation per Q policy")
        if not policies:
            return []
        model = policies[0].model
        if any(policy.model is not model for policy in policies) or len({id(policy) for policy in policies}) != len(policies):
            raise ValueError("Q batch needs independent policies sharing one model")
        held, active = {}, []
        for index, (policy, observation) in enumerate(zip(policies, observations)):
            if int(observation.get("tick", 0)) < policy.hold_until and policy.hold_observation \
                    and not interrupt_hold(policy.hold_observation, observation):
                held[index] = Decision(plan(), {"holding": True, "hold_until": policy.hold_until})
            else:
                active.append(index)
        if held:
            fresh = QPolicy.act_batch([policies[index] for index in active], [observations[index] for index in active],
                                      deterministic=deterministic) if active else []
            held.update(zip(active, fresh))
            return [held[index] for index in range(len(policies))]
        catalogs = candidate_catalogs(policies, observations)
        hidden = torch.cat([policy.hidden.detach() for policy in policies])
        retain = any(policy.retain_inputs for policy in policies)
        with model.cached_features() if retain else nullcontext(), torch.no_grad():
            scores, maxima, following_hidden = model.forward_batch(
                observations, catalogs, hidden, contexts=[policy.context for policy in policies])
            if retain:
                selected = [index for index, policy in enumerate(policies) if policy.retain_inputs]
                model.remember_inputs([observations[index] for index in selected], [catalogs[index] for index in selected])
        decisions = []
        for row, (policy, observation, actions, values) in enumerate(zip(policies, observations, catalogs, scores)):
            frozen = values.cpu().tolist()
            if not all(math.isfinite(value) for value in frozen):
                raise RuntimeError("non-finite Q action values")
            greedy = greedy_index(actions, frozen)
            counter = policy.exploration_clock.decisions if policy.exploration_clock is not None else None
            epsilon = policy.exploration_clock.next() if policy.exploration_clock is not None else policy.exploration
            prior = model.exploration_prior(actions).cpu().numpy().astype(float)
            probabilities = epsilon * prior
            probabilities[greedy] += 1 - epsilon
            probabilities /= probabilities.sum()
            index = greedy if deterministic else int(policy.rng.choice(len(actions), p=probabilities))
            candidate = actions[index]
            selected_plan = model.candidate_plan(candidate)
            policy.hidden = following_hidden[row:row + 1].detach()
            policy.hold_until = int(observation.get("tick", 0)) + candidate.get("duration", 1) * 60
            policy.hold_observation = public_observation(observation)
            policy.last_observation = public_observation(observation)
            policy.last_proposal = copy.deepcopy(selected_plan)
            policy.last_candidate = copy.deepcopy(candidate)
            policy.confirmed_action = None
            log_probability = 0.0 if deterministic else math.log(max(float(probabilities[index]), 1e-300))
            maximum = float(maxima[row])
            decisions.append(Decision(selected_plan,
                {"value": maximum, "q_max": maximum, "q_selected": frozen[index], "epsilon": epsilon,
                 "epsilon_decision": counter, "full_catalog_scoring": True, "catalog_size": len(actions),
                 "duration": candidate.get("duration", 1), "family": family(candidate),
                 "catalog_hash": catalog_hash(actions), "grammar_version": 1},
                {"algorithm": "pqn", "catalog": actions, "action_index": index,
                 "hidden": hidden[row:row + 1].clone(), "context": copy.deepcopy(policy.context),
                 "exploration": epsilon, "epsilon_decision": counter, "log_probability": log_probability,
                 "value": maximum, "q_values": frozen, "q_greedy_index": greedy,
                 "q_action_is_greedy": frozen[index] == maximum}))
        return decisions

    def value(self, observation, memory=None):
        choices = self.available_candidates(observation)
        with torch.no_grad():
            scores, maximum, _ = self.model(observation, choices, self.hidden if memory is None else memory,
                                             contexts=[self.context])
        values = scores.cpu().tolist()
        self.last_bootstrap = {"observation": public_observation(observation), "catalog": copy.deepcopy(choices),
                               "q_values": values, "context": copy.deepcopy(self.context), "value": float(maximum),
                               "source": "actual_available_catalog_after_feedback"}
        if not all(math.isfinite(value) for value in values):
            raise RuntimeError("non-finite Q bootstrap values")
        return float(maximum)


def q_lambda_targets(rewards, maxima, *, terminal, bootstrap_value, durations=None,
                     gamma=1.0, q_lambda=.95, q_trace="peng", greedy_actions=None):
    """Frozen PQN Eq19 returns, with optional Watkins cuts at non-greedy next actions."""
    if len(rewards) != len(maxima) or q_trace not in {"peng", "watkins"} or not 0 <= q_lambda <= 1 \
            or not math.isfinite(gamma) or not 0 < gamma <= 1:
        raise ValueError("invalid Q(lambda) inputs")
    durations = [1.] * len(rewards) if durations is None else durations
    if len(durations) != len(rewards) or any(not math.isfinite(value) or value < 0 for value in durations):
        raise ValueError("provide nonnegative finite durations")
    if q_trace == "watkins" and (greedy_actions is None or len(greedy_actions) != len(rewards)):
        raise ValueError("Watkins traces require each frozen behavior action's greedy status")
    tail = 0.0 if terminal else bootstrap_value
    if tail is None or not all(math.isfinite(float(value)) for value in [*rewards, *maxima, tail]):
        raise ValueError("Q targets require finite frozen values and a nonterminal bootstrap")
    running, targets = float(tail), []
    for index in range(len(rewards) - 1, -1, -1):
        following = maxima[index + 1] if index + 1 < len(maxima) else float(tail)
        coefficient = 0.0 if q_lambda == 0 else q_lambda ** durations[index]
        if q_trace == "watkins" and index + 1 < len(rewards) and not greedy_actions[index + 1]:
            coefficient = 0.0
        running = float(rewards[index]) + gamma ** durations[index] * (
            (1 - coefficient) * following + coefficient * running)
        targets.append(running)
    return list(reversed(targets))


def frozen_targets(trace, metric, config):
    maxima, greedy = [], []
    for index, item in enumerate(trace):
        if index + 1 < len(trace) and public_observation(item["next_observation"]) != public_observation(trace[index + 1]["observation"]):
            raise ValueError("successive Q catalogs must belong to the actual next public root")
        training = item["decision"].training
        values = training.get("q_values")
        if training.get("algorithm") != "pqn" or not values or len(values) != len(training["catalog"]):
            raise ValueError("Q targets require actual recorded candidate catalogs and frozen Q values")
        if not all(math.isfinite(value) for value in values):
            raise ValueError("recorded candidate Q values must be finite")
        maximum = max(values)
        if not math.isclose(maximum, training["value"], abs_tol=1e-6, rel_tol=1e-6):
            raise ValueError("frozen maxQ does not match the recorded available catalog")
        maxima.append(maximum)
        greedy.append(values[training["action_index"]] == maximum)
    if not metric["terminal"]:
        evidence = metric.get("bootstrap_evidence")
        if not evidence or not evidence.get("catalog") or len(evidence.get("q_values", [])) != len(evidence["catalog"]):
            raise ValueError("nonterminal Q targets require a recorded actual bootstrap catalog")
        if not all(math.isfinite(value) for value in evidence["q_values"]):
            raise ValueError("bootstrap candidate Q values must be finite")
        if not math.isclose(max(evidence["q_values"]), metric["bootstrap_value"], abs_tol=1e-6, rel_tol=1e-6):
            raise ValueError("bootstrap maxQ does not match its recorded available catalog")
        if evidence["observation"] != public_observation(trace[-1]["next_observation"]):
            raise ValueError("bootstrap catalog belongs to a different public root")
    return q_lambda_targets([transition_reward(item, config) for item in trace], maxima,
        terminal=metric["terminal"], bootstrap_value=metric.get("bootstrap_value"),
        durations=[item["executed_ticks"] / config.decision_ticks for item in trace], gamma=config.gamma,
        q_lambda=config.q_lambda, q_trace=config.q_trace, greedy_actions=greedy)


def fit_q_batch(model, optimizer, traces, metrics, config):
    """One frozen fresh collection, selected-action SGD with current recurrent prefixes."""
    if model.config.architecture_version != 6 or config.shaping_coefficient != 0 or config.gamma != 1:
        raise ValueError("experimental PQN requires architecture6, raw rewards and gamma=1")
    if len(traces) != len(metrics):
        raise ValueError("provide one metric per fresh Q trajectory")
    chunks, targets, collected, maxima = [], [], [], []
    for trace, metric in zip(traces, metrics):
        if not trace:
            continue
        returns = frozen_targets(trace, metric, config)
        targets.extend(returns)
        collected.extend(item["decision"].training["q_values"][item["decision"].training["action_index"]] for item in trace)
        maxima.extend(item["decision"].training["value"] for item in trace)
        for start in range(0, len(trace), config.sequence_length):
            chunks.append({"trace": trace, "start": start, "items": trace[start:start + config.sequence_length],
                           "targets": returns[start:start + config.sequence_length]})
    if not chunks:
        return {"algorithm": "recurrent_pqn", "optimizer_steps": 0, "value_samples": 0, "teacher_samples": 0,
                "update_skipped": "no_complete_option_prefix"}
    losses, gradients, steps = [], [], 0
    started = time.perf_counter()
    with model.cached_features(), recurrent_workspace(model):
        model.reuse_collected_inputs()
        model.train()
        for _ in range(config.q_epochs):
            order = torch.randperm(len(chunks)).tolist()
            size = max(1, config.minibatch_size // config.sequence_length)
            for start in range(0, len(order), size):
                selected = [chunks[index] for index in order[start:start + size]]
                scores, _ = sequence_scores(model, selected, config.burn_in, selected_only=True)
                prediction = torch.stack([row[0] for row in scores])
                target = prediction.new_tensor([value for chunk in selected for value in chunk["targets"]])
                loss = F.smooth_l1_loss(value_transform(prediction), value_transform(target))
                if not torch.isfinite(loss):
                    raise RuntimeError("non-finite PQN transformed TD objective")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True)
                optimizer.step()
                losses.append(float(loss.detach()))
                gradients.append(float(gradient))
                steps += 1
        model.eval()
    from .diagnostics import explained_variance, parameter_norm
    return {"algorithm": "recurrent_pqn", "optimizer_steps": steps, "value_samples": len(targets), "teacher_samples": 0,
            "q_loss": statistics.fmean(losses), "gradient_norm_mean": statistics.fmean(gradients),
            "gradient_norm_max": max(gradients), "parameter_norm": parameter_norm(model),
            "q_target_mean": statistics.fmean(targets), "q_target_max": max(targets), "q_target_min": min(targets),
            "frozen_selected_q_mean": statistics.fmean(collected), "frozen_max_q_mean": statistics.fmean(maxima),
            "frozen_q_explained_variance": explained_variance(collected, targets),
            "frozen_q_target_bias": statistics.fmean(q - target for q, target in zip(collected, targets)),
            "q_trace": config.q_trace, "q_lambda": config.q_lambda, "q_epochs": config.q_epochs,
            "q_transform": "signed_sqrt_plus_linear_1e-3", "q_score_scope": "raw_passenger_Q_not_log_probability",
            "sgd_catalog_scope": "selected_candidate_only; full maxima frozen during collection",
            "learner_seconds": time.perf_counter() - started}
