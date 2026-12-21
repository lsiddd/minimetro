"""Reuse an exact frozen opening for independent, on-policy London continuations."""

import copy
import operator
import time
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import torch

from minimetro_agent.engine.native import native_module
from minimetro_agent.policy.london_attention import (
    Frame,
    History,
    frame,
    frozen_decisions,
    potential,
    to_plan,
)
from minimetro_agent.policy.london_endgame import LondonEndgameAttention

_Transition = tuple[Frame, list[int], float, float, float, float]


@dataclass
class _Record:
    history: History = field(default_factory=History)
    families: Counter = field(default_factory=Counter)
    refusals: int = 0


def _uniforms(streams, active):
    return np.asarray([streams[i].random(6) for i in active]) if streams else None


class LondonEndgameRoots:
    """Play each training city from tick zero until its first late decision or game over.

    Use as a context manager. Each collect(net) returns (episodes, terminal_rows) in
    input seed order, including losses during the opening as empty episodes. The
    live model's late parameters may change between calls. Its frozen opening,
    the native root, and the prefix's public history and RNG stay fixed.
    """

    def __init__(self, net, seeds, c, *, reuses=2):
        self.seeds = tuple(operator.index(s) for s in seeds)
        if not self.seeds or any(not 4_000_000 <= s < 2**40 for s in self.seeds):
            raise ValueError("endgame roots require fresh training seeds in [4_000_000, 2**40)")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("pass one unique seed per root and reuse its checkpoint")
        if type(reuses) is not int or not 2 <= reuses <= 4:
            raise ValueError("choose two to four completions per opening")
        if (
            not isinstance(net, LondonEndgameAttention)
            or c.endgame_score != net.config["endgame_score"]
        ):
            raise ValueError("use the endgame actor's public score threshold")
        if any(p.requires_grad for p in net.opening.parameters()):
            raise ValueError("the opening must be frozen")
        self.reuses = reuses
        self.completed_reuses = 0
        self.continuation_cpu_seconds = 0.0
        self._c = c
        self._opening = net.opening
        self._threshold = c.endgame_score
        self._interval = c.interval
        self._temperature = getattr(c, "eval_temperature", 0.0) or 0.0
        rng = getattr(c, "policy_rng", None)
        self._streams = (
            [np.random.default_rng(362983 if rng is None else rng) for _ in self.seeds]
            if self._temperature
            else None
        )
        self._records = [_Record() for _ in self.seeds]
        self._token = None
        start = time.process_time()
        self._batch = native_module().SimBatch(list(self.seeds), c.workers, "London")
        try:
            self._root = self._batch.observe_objects()
            if any(o["tick"] or o["score"] or o["terminal"] for o in self._root):
                raise RuntimeError("fresh training city did not start at tick and score zero")
            self._play_opening()
            self._token = self._batch.checkpoint()
        except BaseException:
            self.close()
            raise
        self.opening_cpu_seconds = time.process_time() - start
        self.opening_decisions = sum(r.families.total() for r in self._records)
        self.entry_tick_scores = tuple(
            None if o["terminal"] else (o["tick"], o["score"]) for o in self._root
        )

    def _step(self, active, frames, acts, records):
        plans = [to_plan(f.public, a) for f, a in zip(frames, acts, strict=True)]
        r = self._batch.step_active(active, plans, [self._interval] * len(active))
        if r["indices"] != active:
            raise RuntimeError("native training steps changed city order")
        for j, i in enumerate(active):
            before, after = frames[j].public, r["observations"][j]
            elapsed, reward = r["executed_ticks"][j], r["rewards"][j]
            ok = r["outcomes"][j]["accepted"]
            if (
                type(ok) is not bool
                or r["truncated"][j]
                or r["terminals"][j] != after["terminal"]
                or after["score"] - before["score"] != reward
                or after["tick"] - before["tick"] != elapsed
                or after["tick"] >= 1_000_000
                or not (elapsed or after["upgrade_offers"] or after["terminal"])
            ):
                raise RuntimeError("inconsistent public training step")
            record = records[i]
            record.families[acts[j][0]] += 1
            record.refusals += int(not ok)
            record.history.observe(before["tick"], plans[j], ok)
            yield i, after, reward, elapsed

    @torch.no_grad()
    def _play_opening(self):
        active = list(range(len(self.seeds)))
        while active:
            fs = [frame(self._root[i], self._records[i].history) for i in active]
            actions = frozen_decisions(
                self._opening,
                fs,
                _uniforms(self._streams, active),
                self._temperature,
                actions_only=True,
            )[0].tolist()
            keep = []
            for i, after, _, _ in self._step(active, fs, actions, self._records):
                self._root[i] = after
                if not after["terminal"] and after["score"] < self._threshold:
                    keep.append(i)
            active = keep

    @torch.no_grad()
    def collect(self, net):
        """Restore all slots, sample a complete late game, and keep the Torch RNG advancing."""
        if self._batch is None:
            raise RuntimeError("endgame roots are closed")
        if net.opening is not self._opening or net.config["endgame_score"] != self._threshold:
            raise ValueError("continuations must share the frozen opening and its score threshold")
        start = time.process_time()
        try:
            result = self._complete(net)
            self.completed_reuses += 1
            if self.completed_reuses == self.reuses:
                self.close()
            return result
        except BaseException:
            self.close()
            raise
        finally:
            self.continuation_cpu_seconds += time.process_time() - start

    def _complete(self, net):
        states = self._batch.restore_objects(self._token)
        if states != self._root:
            raise RuntimeError("restoring a checkpoint changed the public roots")
        records = copy.deepcopy(self._records)
        streams = copy.deepcopy(self._streams)
        episodes: list[list[_Transition]] = [[] for _ in states]
        active = [i for i, entry in enumerate(self.entry_tick_scores) if entry is not None]
        fs = [frame(states[i], records[i].history) for i in active]
        c = self._c
        while active:
            a, lp, v = net.training_decisions(
                fs, _uniforms(streams, active), self._temperature, c.train_temperature
            )
            acts = a.tolist()
            keep, next_frames = [], []
            for j, (i, after, reward, elapsed) in enumerate(self._step(active, fs, acts, records)):
                nf = frame(after, records[i].history)
                discount = 0.0 if after["terminal"] else c.gamma ** (elapsed / self._interval)
                shaped = (
                    reward + c.shaping * (discount * potential(nf) - potential(fs[j]))
                ) / c.scale
                episodes[i].append((fs[j], acts[j], lp[j].item(), v[j].item(), shaped, discount))
                states[i] = after
                if not after["terminal"]:
                    keep.append(i)
                    next_frames.append(nf)
            active, fs = keep, next_frames
        rows = [
            dict(
                seed=seed,
                start_tick=0,
                start_score=0,
                continuation_deliveries=o["score"],
                score=o["score"],
                ticks=o["tick"],
                terminal=o["terminal"],
                decisions=r.families.total(),
                refusals=r.refusals,
                families=dict(r.families),
                endgame_entry_tick_score=list(entry) if entry is not None else None,
                endgame_gradient_steps=len(ep),
            )
            for seed, o, r, ep, entry in zip(
                self.seeds, states, records, episodes, self.entry_tick_scores, strict=True
            )
        ]
        return episodes, rows

    def close(self):
        """Release the native token and all city owners, including on early exit."""
        if self._batch is not None:
            try:
                if self._token is not None:
                    self._batch.release(self._token)
            finally:
                self._token = None
                self._batch.close()
                self._batch = None

    def __enter__(self):
        if self._batch is None:
            raise RuntimeError("endgame roots are closed")
        return self

    def __exit__(self, *_):
        self.close()


def grouped_root_batches(net, config, rng, *, resume=None):
    """Yield on-policy sibling games together, so each city's terminal baseline is local."""
    from .london_group_returns import training_seeds

    group_size, reuses = config.group_size, config.endgame_reuses
    if not (2 <= group_size <= reuses <= 4 and reuses % group_size == 0):
        raise ValueError("each opening needs two to four completions in whole training groups")
    while True:
        if resume is None:
            seeds = training_seeds(rng, config.games, group_size)[::group_size]
            completed = 0
        else:
            seeds, completed = resume["seeds"], resume["completed"]
            if (
                len(seeds) != config.games // group_size
                or not 0 < completed < reuses
                or completed % group_size
            ):
                raise ValueError("invalid saved London root reuse position")
            resume = None
        # Every continuation restores the same city, public history and opening RNG.
        # Only Torch's independent continuation stream advances between groups.
        with LondonEndgameRoots(net, seeds, config, reuses=reuses - completed) as roots:
            for offset in range(completed, reuses, group_size):
                start = roots.continuation_cpu_seconds
                games = [roots.collect(net) for _ in range(group_size)]
                episodes = [
                    ep for group in zip(*(batch[0] for batch in games), strict=True) for ep in group
                ]
                rows = [
                    row
                    for group in zip(*(batch[1] for batch in games), strict=True)
                    for row in group
                ]
                yield (
                    episodes,
                    rows,
                    dict(
                        fresh_training_cities=len(seeds) if offset == 0 else 0,
                        completions_per_city=group_size,
                        completions_per_city_so_far=offset + group_size,
                        opening_decisions_simulated=roots.opening_decisions
                        if offset == completed
                        else 0,
                        opening_cpu_seconds=roots.opening_cpu_seconds
                        if offset == completed
                        else 0.0,
                        continuation_cpu_seconds=roots.continuation_cpu_seconds - start,
                    ),
                )
