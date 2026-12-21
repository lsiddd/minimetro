"""Counterfactual training at public London pressure peaks."""

import copy
from contextlib import closing
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from minimetro_agent.policy.london_attention import frame, to_plan
from minimetro_agent.policy.london_control_actions import control_ticks

from .london_collection import control_physics
from .london_returns import ControlSample, control_replay_frame, discounts, value_estimates

WEEK_TICKS = 7 * 20 * 60
CRISIS_WEEKS = (6, 10)
CRITICAL_PRESSURE = 0.75
RISING_PRESSURE = 0.625


def crisis_week(f, previous_week, minimum_score=0):
    """At most one comparison per city-week, before a structural choice."""
    o = f.public
    week = 1 + o["tick"] // WEEK_TICKS
    if (
        not CRISIS_WEEKS[0] <= week <= CRISIS_WEEKS[1]
        or week == previous_week
        or o["terminal"]
        or o["score"] < minimum_score
        or f.offers
        or not f.edits_left
    ):
        return None
    for pressure, slope in zip(f.x[1 : 1 + f.ns, 27], f.x[1 : 1 + f.ns, 31]):
        if pressure >= CRITICAL_PRESSURE or (pressure >= RISING_PRESSURE and slope > 0):
            return week
    return None


def crisis_seeds(city, iteration, slot, tick, count):
    """Isolate the comparison from the episode, PPO shuffle and evaluation streams."""
    rng = np.random.default_rng([int(city), iteration, slot, tick])
    future = rng.choice(2**62, size=count, replace=False) + 4_000_000
    return future.tolist(), int(rng.integers(2**62))


@dataclass
class CrisisGroup:
    week: int
    score: int
    decisions: int
    roots: list
    values: np.ndarray
    returns: np.ndarray

    def targets(self):
        """Compare independent continuations and adjust each prefix by its critic value."""
        count = len(self.roots)
        if count < 2 or self.returns.shape != (count, 2) or self.values.shape != (count, 6, 2):
            raise ValueError("expected grouped London controls with two return horizons")
        others = (self.returns.sum(0) - self.returns) / (count - 1)
        relative = (self.returns - others)[:, None, :]
        advantage = relative - (self.values - self.values[:, :1])
        return advantage, np.broadcast_to(self.returns[:, None, :], self.values.shape)


@torch.inference_mode()
def crisis_rollouts(net, batch, slot, root, history, config, week, seeds, *, compact):
    """Retain the sampled root controls, using each continuation only to estimate its return."""
    future, policy_seed = seeds
    count = len(future)
    workers = min(config.workers, count)
    with (
        closing(batch.fork_training(slot, future, workers)) as forks,
        torch.random.fork_rng(devices=[]),
    ):
        torch.random.default_generator.manual_seed(policy_seed)
        obs = forks.observe_objects(controls=True)
        if any(o != root.public for o in obs):
            raise RuntimeError("a training fork changed its public crisis state")
        # Confirmed GRU steps are read-only. Each frame builds its own pending step.
        histories = [
            copy.deepcopy(history, {id(history.memory): history.memory, id(history.pending): None})
            for _ in obs
        ]
        active = list(range(count))
        phi = forks.training_potentials()
        weight = np.ones((count, 2))
        returns = np.zeros_like(weight)
        roots = []
        decisions = 0
        for step in range(config.branch_depth):
            fs = [frame(obs[i], histories[i]) for i in active]
            if step == 0:
                physics = control_physics(forks, active)
                act, logp, logits, _, enabled = net.decide(
                    fs,
                    behavior_temperature=config.train_temperature,
                    critic_state=physics,
                    return_tokens=True,
                    compact=compact,
                )
                values = value_estimates(logits).numpy()
                actions = act.tolist()
                for j, (f, action) in enumerate(zip(fs, actions, strict=True)):
                    sample = ControlSample(
                        logp[j].numpy().copy(), physics[j], enabled[j].numpy().copy()
                    )
                    snapshot = control_replay_frame(f, action) if compact else f
                    roots.append((snapshot, action, sample))
            else:
                actions = net.decide(fs, behavior_temperature=config.train_temperature)[0].tolist()
            plans = [to_plan(obs[i], a) for i, a in zip(active, actions, strict=True)]
            ticks = [control_ticks(a) for a in actions]
            result = forks.step_active(active, plans, ticks, controls=True, events=True)
            if result["indices"] != active or any(result["truncated"]):
                raise RuntimeError("incomplete training fork transition")
            decisions += len(active)
            next_phi = forks.training_potentials()
            keep = []
            for j, i in enumerate(active):
                nxt = result["observations"][j]
                histories[i].observe(obs[i]["tick"], plans[j], result["outcomes"][j]["accepted"])
                gamma = discounts(result["executed_ticks"][j], nxt["terminal"])
                reward = result["rewards"][j] + config.shaping * (gamma * next_phi[i] - phi[i])
                returns[i] += weight[i] * reward / config.scale
                weight[i] *= gamma
                obs[i] = nxt
                if not nxt["terminal"]:
                    keep.append(i)
            phi, active = next_phi, keep
            if not active:
                break
        if active:
            fs = [frame(obs[i], histories[i]) for i in active]
            raw = pad_sequence([torch.from_numpy(f.x) for f in fs], batch_first=True)
            state = net.critic(raw, control_physics(forks, active), fs)
            returns[active] += weight[active] * value_estimates(net.value(state)).numpy()
    return CrisisGroup(week, root.public["score"], decisions, roots, values, returns)
