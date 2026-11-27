"""Per-episode recurrent state, separate from shared learned parameters."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch

from minimetro_agent.contracts import Decision, plan, public_observation
from minimetro_agent.features.history import CONTEXT_DIM, following_context
from minimetro_agent.features.prepared import freeze
from minimetro_agent.policy.options import PlanSession


def candidate_catalogs(policies, observations):
    """Keep catalog order while independent policies use an optional shared pool."""
    executor = getattr(policies[0], "candidate_executor", None)
    if executor is None or any(
        getattr(policy, "candidate_executor", None) is not executor for policy in policies
    ):
        return [
            policy.available_candidates(observation)
            for policy, observation in zip(policies, observations)
        ]
    futures = [
        executor.submit(policy.available_candidates, observation)
        for policy, observation in zip(policies, observations)
    ]
    choices, error = [], None
    for future in futures:
        try:
            choices.append(future.result())
        except BaseException as caught:
            error = error or caught
    if error is not None:
        raise error
    return choices


class NeuralPolicy(PlanSession):
    def __init__(self, model, *, seed=0, exploration=0.0, retain_inputs=False):
        self.retain_inputs = retain_inputs
        self.candidate_executor = None
        self.rng = np.random.default_rng(seed)
        self.exploration = exploration
        self.context: list[float] | dict[str, Any]
        super().__init__(model)

    def reset(self):
        super().reset()
        self.hidden = self.model.initial_state()
        self.context = [0.0] * CONTEXT_DIM

    def reseed(self, seed):
        self.rng = np.random.default_rng(seed)

    def fork(self):
        value = type(self)(self.model, exploration=self.exploration)
        value.decision_ticks = self.decision_ticks
        value.hidden = self.hidden.detach().clone()
        value.rng.bit_generator.state = copy.deepcopy(self.rng.bit_generator.state)
        value.context = (
            copy.deepcopy(self.context) if isinstance(self.context, dict) else list(self.context)
        )
        value.last_observation = copy.deepcopy(self.last_observation)
        value.last_proposal = copy.deepcopy(self.last_proposal)
        value.hold_until = self.hold_until
        value.rejected_plans = dict(self.rejected_plans)
        value.last_candidate = copy.deepcopy(self.last_candidate)
        value.confirmed_action = self.confirmed_action
        return value

    def observe_transition(self, before, decision, following, outcomes, executed_ticks):
        super().observe_transition(before, decision, following, outcomes, executed_ticks)
        training = decision.training or {}
        candidate = (
            training["catalog"][training["action_index"]]
            if training.get("catalog")
            else {
                "type": "plan",
                "actions": decision.plan["actions"],
                "family": "replace"
                if decision.plan["actions"][0]["type"] == "set_line"
                else decision.plan["actions"][0]["type"],
                "grammar_version": 1,
                "duration": decision.diagnostics.get("duration", 1),
            }
        )
        previous = training.get("observation")
        if previous is None:
            previous = freeze(public_observation(before, copy=False))
        self.context = following_context(
            previous, freeze(candidate), following, outcomes, executed_ticks
        )

    def confirm_previous(self, observation, previous_plan):
        """Deployment feedback contains accepted commands, never assumed proposals."""
        super().confirm_previous(observation, previous_plan)
        if self.last_observation is None:
            return
        tick = int(observation.get("tick", 0))
        self.context = following_context(
            self.last_observation,
            self.last_candidate,
            observation,
            {"accepted": self.confirmed_action},
            max(0, tick - self.last_observation.get("tick", 0)),
        )

    def consume(self, observation):
        """Sensor-only frames do not advance decision-time recurrent memory."""
        return

    def act(self, observation, *, deterministic=False):
        return self.act_batch([self], [observation], deterministic=deterministic)[0]

    @staticmethod
    def act_batch(policies, observations, *, deterministic=False):
        if len(policies) != len(observations):
            raise ValueError("provide one observation per policy")
        if not policies:
            return []
        model = policies[0].model
        if any(policy.model is not model for policy in policies):
            raise ValueError("batched policies must share the same model")
        if len({id(policy) for policy in policies}) != len(policies):
            raise ValueError("each batch slot needs an independent policy state")
        held, active = {}, []
        for index, (policy, observation) in enumerate(zip(policies, observations)):
            if policy.holding(observation):
                held[index] = Decision(plan(), {"holding": True, "hold_until": policy.hold_until})
            else:
                active.append(index)
        if held:
            fresh = (
                NeuralPolicy.act_batch(
                    [policies[i] for i in active],
                    [observations[i] for i in active],
                    deterministic=deterministic,
                )
                if active
                else []
            )
            held.update(zip(active, fresh))
            return [held[i] for i in range(len(policies))]
        observations = [freeze(public_observation(value, copy=False)) for value in observations]
        choices = [freeze(value) for value in candidate_catalogs(policies, observations)]
        hidden = torch.cat([policy.hidden.detach() for policy in policies], dim=0)
        from contextlib import nullcontext

        retain = any(policy.retain_inputs for policy in policies)
        scope = model.cached_features() if retain else nullcontext()
        lazy = getattr(model, "lazy_inference", False)
        with scope, torch.no_grad():
            if lazy:
                from minimetro_agent.policy.distribution import select_hierarchical

                indices, log_probabilities, values, next_hidden = select_hierarchical(
                    model,
                    observations,
                    choices,
                    hidden,
                    contexts=[policy.context for policy in policies],
                    explorations=[policy.exploration for policy in policies],
                    uniforms=[
                        None if deterministic else float(policy.rng.random()) for policy in policies
                    ],
                    deterministic=deterministic,
                )
            else:
                logits, values, next_hidden = model.forward_batch(
                    observations, choices, hidden, contexts=[policy.context for policy in policies]
                )
            if retain:
                retained = [i for i, policy in enumerate(policies) if policy.retain_inputs]
                model.remember_inputs(
                    [observations[i] for i in retained], [choices[i] for i in retained]
                )
        decisions = []
        for offset, (policy, actions) in enumerate(zip(policies, choices)):
            policy.hidden = next_hidden[offset : offset + 1].detach()
            if lazy:
                index, log_probability = indices[offset], log_probabilities[offset]
            else:
                probabilities = torch.softmax(logits[offset], dim=0).cpu().numpy()
                prior = model.exploration_prior(actions).cpu().numpy()
                mixture = (1 - policy.exploration) * probabilities + policy.exploration * prior
                if deterministic:
                    index = model.select_deterministic(actions, mixture)
                else:
                    index = int(policy.rng.choice(len(actions), p=mixture))
                log_probability = float(np.log(max(float(mixture[index]), 1e-12)))
            selected_plan = model.candidate_plan(actions[index])
            diagnostics = {
                "value": float(values[offset]) + model.potential(observations[offset]),
                "catalog_size": len(actions),
            }
            from minimetro_agent.features.plans import catalog_hash, family

            duration = actions[index].get("duration", 1)
            diagnostics.update(
                duration=duration,
                family=family(actions[index]),
                catalog_hash=catalog_hash(actions),
                grammar_version=1,
            )
            policy.remember_choice(observations[offset], actions[index], selected_plan)
            decisions.append(
                Decision(
                    selected_plan,
                    diagnostics,
                    {
                        "observation": observations[offset],
                        "catalog": actions,
                        "action_index": index,
                        "hidden": hidden[offset : offset + 1].clone(),
                        "context": freeze(policy.context),
                        "exploration": policy.exploration,
                        "log_probability": log_probability,
                        "value": float(values[offset]),
                    },
                )
            )
        return decisions

    def value(self, observation, memory=None):
        with torch.no_grad():
            _, _, pooled = self.model.encode_batch([observation], contexts=[self.context])
            next_hidden = self.model.memory(pooled, self.hidden if memory is None else memory)
            return float(self.model.values(next_hidden)[0]) + self.model.potential(observation)
