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
        self.factory = ScenarioPool(workers=workers) if factory is None else factory
        self._owns_factory = factory is None
        self._start(particles, seed)

    def _start(self, particles, seed):
        self.rng = random.Random(seed)
        self.seeds = [self.rng.randrange(1, 2**63) for _ in range(particles)]
        self.weights = [1 / particles] * particles
        self.predictions = None
        self.last_observation = None
        self.updates = 0
        self.diagnostics = {"approximate": True, "calibrated": False, "particles": particles}

    def reset(self):
        particles, seed = len(self.seeds), self.rng.randrange(2**32)
        self.close()
        self._start(particles, seed)

    def close(self):
        if self._owns_factory:
            self.factory.close()
        elif self.predictions is not None and hasattr(self.predictions, "close"):
            self.predictions.close()
        self.predictions = None
        self.last_observation = None

    def update(self, observation, previous_plan=None):
        observation = public_observation(observation)
        previous = self.last_observation
        ticks = int(observation.get("tick", 0)) - int((previous or {}).get("tick", 0))
        if previous is not None and ticks == 0 and observation == previous:
            return
        if ticks < 0:
            self.reset()
        try:
            if self.predictions is not None and ticks > 0:
                self._condition(self.predictions, observation, previous_plan, ticks)
            # A route edit or upgrade can change the public state at the same
            # tick. Rebuild the worlds without counting a prediction sample.
            predictions = self.factory(observation, self.seeds)
        except Exception:
            # Some worlds may already have advanced. A retry needs a fresh
            # prior rooted at its current frame, not another step on those worlds.
            self.reset()
            raise
        old = self.predictions
        self.predictions = predictions
        self.last_observation = observation
        if old is not None and old is not predictions and hasattr(old, "close"):
            old.close()

    def _condition(self, predictions, observation, previous_plan, ticks):
        result = predictions.step([previous_plan or plan()] * len(self.seeds), ticks)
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

    def scenario_seeds(self, count):
        # Weighted sampling is shared across candidate actions, not across the
        # real game and the planner. There is no collector/game seed here.
        weights: dict[int, float] = {}
        for seed, weight in zip(self.seeds, self.weights):
            weights[seed] = weights.get(seed, 0) + weight
        selected = []
        for _ in range(min(count, len(weights))):
            seed = self.rng.choices(list(weights), weights=list(weights.values()), k=1)[0]
            selected.append(seed)
            del weights[seed]
        return selected
