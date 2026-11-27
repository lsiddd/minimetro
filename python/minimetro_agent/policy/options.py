"""Episode-local option holds and action support shared by learned policies."""

import json

from minimetro_agent.contracts import plan, rejected
from minimetro_agent.features.plans import interrupt_hold
from minimetro_agent.features.prepared import freeze


class PlanSession:
    name = "policy"

    def __init__(self, model):
        self.model = model
        self.decision_ticks = 60
        self.rejected_plans: dict[tuple, int] = {}
        self.last_observation: dict | None
        self.confirmed_action: bool | None
        self.reset()

    def reset(self):
        self.last_observation = None
        self.last_proposal = plan()
        self.last_candidate = None
        self.confirmed_action = None
        self.hold_until = -1
        self.rejected_plans.clear()

    def reset_for_interval(self, decision_ticks):
        self.decision_ticks = decision_ticks
        self.reset()

    def holding(self, observation):
        return (
            self.last_observation is not None
            and int(observation.get("tick", 0)) < self.hold_until
            and not interrupt_hold(self.last_observation, observation)
        )

    def remember_choice(self, observation, candidate, proposal):
        self.last_observation = freeze(observation)
        self.last_candidate = freeze(candidate)
        self.last_proposal = freeze(proposal)
        self.hold_until = (
            int(observation.get("tick", 0)) + candidate.get("duration", 1) * self.decision_ticks
        )
        self.confirmed_action = None

    def observe_transition(self, before, decision, following, outcomes, executed_ticks):
        self.confirmed_action = not rejected(outcomes) if outcomes is not None else None
        if self.confirmed_action is False:
            self.remember_rejection(before, decision.plan, int(following.get("tick", 0)))

    def confirm_previous(self, observation, previous_plan, previous_outcome=None):
        if previous_outcome not in (None, "accepted", "rejected", "discarded"):
            raise ValueError("unknown previous_outcome")
        if self.last_observation is None or self.confirmed_action is not None:
            return
        tick = int(observation.get("tick", 0))
        matches = self.plan_identity(previous_plan) == self.plan_identity(self.last_proposal)
        if previous_outcome == "discarded" or (previous_outcome == "accepted" and not matches):
            # The engine never tried this proposal. Retry from the current
            # observation without treating transport loss as evidence of illegality.
            self.hold_until = min(self.hold_until, tick)
            return
        self.confirmed_action = previous_outcome != "rejected" and matches
        if not self.confirmed_action:
            # A host can report a real refusal on a sensor frame well before
            # the next trained decision. Honor the first collection interval.
            # Older hosts only reported a previous plan and expected immediate retry.
            retry = (
                int(self.last_observation.get("tick", 0)) + self.decision_ticks
                if previous_outcome == "rejected"
                else tick
            )
            self.hold_until = min(self.hold_until, retry)
            self.remember_rejection(self.last_observation, self.last_proposal, tick)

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
            tuple(observation.get("upgrade_offers") or ()),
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

    def remember_rejection(self, observation, proposal, feedback_tick):
        identity = (self.rejection_state(observation), self.plan_identity(proposal))
        # Occupied old rails can free resources without a topology change;
        # retry after four policy intervals rather than masking forever.
        # Long decision intervals still get one chance to choose another plan.
        self.rejected_plans[identity] = max(
            int(observation.get("tick", 0)) + 4 * self.decision_ticks, feedback_tick + 1
        )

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
