"""An explicit, approximate public-history belief, never a fork of the real game.

Particles retain hypothesis seeds, are weighted by their visible predictions,
and are reconstructed from the newest public observation. This is an assumed
state filter, not an exact posterior over the game's hidden schedulers.
"""

from __future__ import annotations

import math
import random

from minimetro_agent.contracts import plan, public_observation
from minimetro_agent.engine.native import ScenarioPool


def prediction_error(predicted, actual):
    first = {value["id"]: value for value in predicted.get("stations", [])}
    second = {value["id"]: value for value in actual.get("stations", [])}
    common = first.keys() & second.keys()
    queue_error = sum(
        abs(len(first[key].get("queue", [])) - len(second[key].get("queue", []))) for key in common
    ) / max(1, len(common))
    count_error = abs(len(first) - len(second))
    return queue_error, count_error


class PublicBelief:
    def __init__(self, *, particles=16, seed=0, factory=None, workers=1):
        if not 1 <= particles <= 256:
            raise ValueError("belief needs 1..256 particles")
        self.rng = random.Random(seed)
        self.seeds = [self.rng.randrange(1, 2**63) for _ in range(particles)]
        self.weights = [1 / particles] * particles
        self.workers = workers
        self._owned_factory = ScenarioPool(workers=workers) if factory is None else None
        self.factory = self._owned_factory if factory is None else factory
        self.predictions = None
        self.last_observation = None
        self.updates = 0
        self.diagnostics = {"approximate": True, "calibrated": False, "particles": particles}

    def reset(self):
        particles, seed = len(self.seeds), self.rng.randrange(2**32)
        factory = None if self._owned_factory is not None else self.factory
        self.close()
        self.__init__(particles=particles, seed=seed, factory=factory, workers=self.workers)

    def close(self):
        if self._owned_factory is not None:
            self._owned_factory.close()
        elif self.predictions is not None and hasattr(self.predictions, "close"):
            self.predictions.close()
        self.predictions = None

    def update(self, observation, previous_plan=None):
        observation = public_observation(observation)
        previous = self.last_observation
        # A repeated observation must not advance the filter or its history.
        if previous is not None and observation.get("tick") == previous.get("tick"):
            return
        if previous is not None and self.predictions is not None:
            ticks = max(0, int(observation.get("tick", 0)) - int(previous.get("tick", 0)))
            result = self.predictions.step([previous_plan or plan()] * len(self.seeds), ticks)
            errors = [prediction_error(value, observation) for value in result["observations"]]
            prior_weights = list(self.weights)
            raw = [
                max(1e-12, weight * math.exp(-min(40, queue + 2 * count)))
                for weight, (queue, count) in zip(self.weights, errors)
            ]
            total = sum(raw)
            self.weights = [value / total for value in raw]
            # Score the predictive ensemble before conditioning on this target.
            # Reweighting first would report an optimistically fitted error.
            queue_mae = sum(weight * error[0] for weight, error in zip(prior_weights, errors))
            count_mae = sum(weight * error[1] for weight, error in zip(prior_weights, errors))
            ess = 1 / sum(value * value for value in self.weights)
            self.updates += 1
            self.diagnostics.update(
                queue_mae=queue_mae,
                station_count_mae=count_mae,
                effective_particles=ess,
                prediction_updates=self.updates,
                calibrated=self.updates >= 8 and queue_mae <= 4 and count_mae <= 1,
                validation_scope="short_horizon_visible_predictions_not_exact_posterior",
            )
            if ess < len(self.seeds) / 2:
                self.seeds = self.rng.choices(self.seeds, weights=self.weights, k=len(self.seeds))
                # Rejuvenation is explicit approximation, not hidden state from
                # the live World. Keep some hypotheses while exploring others.
                for index in range(max(1, len(self.seeds) // 4)):
                    self.seeds[index] = self.rng.randrange(1, 2**63)
                self.weights = [1 / len(self.seeds)] * len(self.seeds)
        self.last_observation = observation
        previous_predictions = self.predictions
        self.predictions = self.factory(observation, self.seeds)
        if (
            previous_predictions is not None
            and previous_predictions is not self.predictions
            and hasattr(previous_predictions, "close")
        ):
            previous_predictions.close()

    def scenario_seeds(self, count):
        # Weighted sampling is shared across candidate actions, not across the
        # real game and the planner. There is no collector/game seed here.
        weights = {}
        for seed, weight in zip(self.seeds, self.weights):
            weights[seed] = weights.get(seed, 0) + weight
        selected = []
        for _ in range(min(count, len(weights))):
            seed = self.rng.choices(list(weights), weights=list(weights.values()), k=1)[0]
            selected.append(seed)
            del weights[seed]
        return selected
