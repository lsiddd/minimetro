"""Per-episode recurrent state, separate from shared learned parameters."""

from __future__ import annotations

import copy
import json
from typing import Any

import numpy as np
import torch

from minimetro_agent.contracts import Decision, plan, public_observation, rejected
from minimetro_agent.features.prepared import freeze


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


class NeuralPolicy:
    name = "policy"

    def __init__(self, model, *, seed=0, exploration=0.0, retain_inputs=False):
        self.model = model
        self.decision_ticks = 60
        self.retain_inputs = retain_inputs
        self.candidate_executor = None
        self.rng = np.random.default_rng(seed)
        self.exploration = exploration
        self.hidden = model.initial_state()
        self.context: list[float] | dict[str, Any] = [0.0] * 32
        self.last_observation = None
        self.last_proposal = plan()
        self.hold_until = -1
        self.hold_observation = None
        self.rejected_plans = {}
        self.last_candidate = None
        self.confirmed_action = None

    def reset(self):
        self.hidden = self.model.initial_state()
        self.context = [0.0] * 32
        self.last_observation = None
        self.last_proposal = plan()
        self.hold_until = -1
        self.hold_observation = None
        self.rejected_plans.clear()
        self.last_candidate = None
        self.confirmed_action = None

    def reset_for_interval(self, decision_ticks):
        self.decision_ticks = decision_ticks
        self.reset()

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
        value.hold_observation = copy.deepcopy(self.hold_observation)
        value.rejected_plans = dict(self.rejected_plans)
        value.last_candidate = copy.deepcopy(self.last_candidate)
        value.confirmed_action = self.confirmed_action
        return value

    @staticmethod
    def rejection_state(observation):
        """Public resources/topology, excluding clocks and sensor-coordinate jitter.

        Public positions are quantized under changing map zoom; normal gameplay
        does not relocate existing stations. A short TTL also bounds reuse in
        editable scenarios where positions can change without new station IDs.
        """
        return (
            observation.get("map"),
            observation.get("mode"),
            tuple(sorted(observation.get("stock", {}).items())),
            tuple(
                sorted(
                    (row["index"], tuple(row.get("stops", [])), bool(row.get("closed")))
                    for row in observation.get("lines", [])
                )
            ),
            tuple(
                sorted(
                    (row["id"], bool(row.get("interchange")))
                    for row in observation.get("stations", [])
                )
            ),
            tuple(
                sorted(
                    (row["id"], row.get("line"), row.get("carriages", 0))
                    for row in observation.get("trains", [])
                )
            ),
        )

    @staticmethod
    def plan_identity(proposal):
        # Option duration cannot make a rejected command valid.
        return json.dumps(proposal["actions"], sort_keys=True, separators=(",", ":"))

    def remember_rejection(self, observation, proposal):
        identity = (self.rejection_state(observation), self.plan_identity(proposal))
        # Occupied old rails can free resources without a topology change;
        # retry after four simulated seconds rather than masking forever.
        self.rejected_plans[identity] = int(observation.get("tick", 0)) + 240

    def available_candidates(self, observation):
        actions = self.model.candidates(observation)
        if not self.rejected_plans:
            return actions
        tick = int(observation.get("tick", 0))
        state = self.rejection_state(observation)
        self.rejected_plans = {
            key: end for key, end in self.rejected_plans.items() if end > tick and key[0] == state
        }
        available = [
            action
            for action in actions
            if (state, self.plan_identity(self.model.candidate_plan(action)))
            not in self.rejected_plans
        ]
        # The ordinary grammar always contains wait. Retain a safe fallback for
        # custom catalogs rather than producing an empty categorical policy.
        return available or [
            next(
                (action for action in actions if self.model.candidate_plan(action) == plan()),
                actions[0],
            )
        ]

    def observe_transition(self, before, decision, following, outcomes, executed_ticks):
        from minimetro_agent.features.history import transition_context

        if rejected(outcomes):
            self.remember_rejection(before, decision.plan)
        transition = transition_context(before, decision.plan, following, outcomes, executed_ticks)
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
        self.confirmed_action = not rejected(outcomes) if outcomes is not None else None
        self.context = {
            "schema_version": 2,
            "transition": transition,
            "previous_observation": public_observation(before),
            "previous_candidate": copy.deepcopy(candidate),
        }

    def confirm_previous(self, observation, previous_plan):
        """Deployment feedback contains accepted commands, never assumed proposals."""
        if self.last_observation is not None:
            from minimetro_agent.features.history import transition_context

            if self.confirmed_action is None:
                self.confirmed_action = self.plan_identity(previous_plan) == self.plan_identity(
                    self.last_proposal
                )
            if not self.confirmed_action:
                self.hold_until = min(self.hold_until, int(observation.get("tick", 0)))
            outcome = {"accepted": self.confirmed_action}
            self.context = {
                "schema_version": 2,
                "transition": transition_context(
                    self.last_observation,
                    self.last_proposal,
                    observation,
                    outcome,
                    max(0, observation.get("tick", 0) - self.last_observation.get("tick", 0)),
                ),
                "previous_observation": public_observation(self.last_observation),
                "previous_candidate": copy.deepcopy(self.last_candidate),
            }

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
        from minimetro_agent.features.plans import interrupt_hold

        held, active = {}, []
        for index, (policy, observation) in enumerate(zip(policies, observations)):
            if (
                int(observation.get("tick", 0)) < policy.hold_until
                and policy.hold_observation
                and not interrupt_hold(policy.hold_observation, observation)
            ):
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
        observations = [freeze(public_observation(value)) for value in observations]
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
            policy.hold_until = (
                int(observations[offset].get("tick", 0)) + duration * policy.decision_ticks
            )
            policy.hold_observation = public_observation(observations[offset])
            policy.last_observation = public_observation(observations[offset])
            policy.last_proposal = copy.deepcopy(selected_plan)
            policy.last_candidate = copy.deepcopy(actions[index])
            policy.confirmed_action = None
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
            _, value, _ = self.model(
                observation,
                [{"type": "wait"}],
                self.hidden if memory is None else memory,
                contexts=[self.context],
            )
        return float(value) + self.model.potential(observation)
