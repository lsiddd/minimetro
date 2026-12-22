"""Pipeline London simulator steps behind deterministic inference on the calling thread."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from queue import SimpleQueue
from typing import Any

import numpy as np

from minimetro_agent.engine.native import native_module
from minimetro_agent.policy.london_critic import PHYSICS_WIDTH

from .london_curriculum import replay_prefixes


def use_async_collection(games, workers):
    return games >= 16 and workers >= 2


def control_physics(batch, active, offset=0):
    states = batch.training_entities(packed=True)
    return [
        np.frombuffer(states[i - offset], np.float32).reshape(-1, PHYSICS_WIDTH) for i in active
    ]


@dataclass(frozen=True, slots=True)
class SimulationGroup:
    batch: Any
    offset: int
    size: int


class _Collection:
    def __init__(self, groups, executor, controls, training, graph, search=False):
        self.groups = groups
        self.executor = executor
        self.controls = controls
        self.potentials = training and controls
        self.physics = training and graph and not search

    def observe(self, histories, starts, interval, remember=None):
        observations = []
        for group in self.groups:
            batch = group.batch
            rows = (
                batch.observe_objects(controls=True) if self.controls else batch.observe_objects()
            )
            if starts:
                part = slice(group.offset, group.offset + group.size)
                rows = replay_prefixes(
                    batch, rows, histories[part], starts[part], interval, remember
                )
            observations.extend(rows)
        return observations

    def _inputs(self, group, active, potentials=None):
        phi = physics = None
        if self.potentials:
            if potentials is None:
                potentials = group.batch.training_potentials()
            phi = dict(enumerate(potentials, group.offset))
        if self.physics and active:
            physics = control_physics(group.batch, active, group.offset)
        return phi, physics

    def _step(self, group, active, plans, ticks):
        local = [i - group.offset for i in active]
        if self.controls:
            result = group.batch.step_active(
                local, plans, ticks, controls=True, events=True, potentials=self.potentials
            )
        else:
            result = group.batch.step_active(local, plans, ticks)
        if result["indices"] != local:
            raise RuntimeError("simulator changed the order of the active cities")
        result["indices"] = active
        keep = [
            i for i, obs in zip(active, result["observations"], strict=True) if not obs["terminal"]
        ]
        phi, physics = self._inputs(group, keep, result.get("potentials"))
        return result, keep, phi, physics

    def steps(self, decide):
        """Yield in submission order so simulator latency cannot change RNG consumption."""
        pending: deque[tuple] = deque()
        executor = self.executor

        def launch(group, active, phi, physics):
            plans, ticks, payload = decide(active, physics, group)
            if executor is None:
                step = self._step(group, active, plans, ticks)
            else:
                step = executor.submit(self._step, group, active, plans, ticks)
            pending.append((group, active, payload, phi, step))

        for group in self.groups:
            active = list(range(group.offset, group.offset + group.size))
            launch(group, active, *self._inputs(group, active))
        while pending:
            group, active, payload, phi, step = pending.popleft()
            result, keep, next_phi, physics = step if executor is None else step.result()
            yield active, payload, result, phi, next_phi
            if keep:
                if not pending:
                    executor = None
                launch(group, keep, next_phi, physics)

    def search_steps(self, submit, decide):
        """Keep one search per city in flight. Only the owner updates the episodes."""
        ready: SimpleQueue = SimpleQueue()
        pending = {}
        before = {}
        for group in self.groups:
            phi, _ = self._inputs(group, [])
            if phi is not None:
                before.update(phi)

        def launch(group, slot, remaining):
            future = submit(slot, group, remaining)
            pending[future] = group, slot
            future.add_done_callback(ready.put)

        try:
            total = sum(group.size for group in self.groups)
            for group in self.groups:
                for slot in range(group.offset, group.offset + group.size):
                    launch(group, slot, total)
            while pending:
                future = ready.get()
                group, slot = pending.pop(future)
                active = [slot]
                plans, ticks, payload = decide(active, None, group, [future.result()])
                result, keep, after, _ = self._step(group, active, plans, ticks)
                yield active, payload, result, before if self.potentials else None, after
                if after is not None:
                    before[slot] = after[slot]
                if keep:
                    launch(group, slot, len(pending) + 1)
        finally:
            for future in pending:
                future.cancel()


@contextmanager
def london_collection(seeds, workers, *, asynchronous, controls, training, graph, search=False):
    seeds = [int(seed) for seed in seeds]
    size = len(seeds)
    if not 1 <= size <= 256 or not 1 <= workers <= 256:
        raise ValueError("expected 1..256 seeds and workers")
    workers = min(size, workers)
    parts = [(size, workers)]
    if asynchronous and training and graph and use_async_collection(size, workers):
        parts = [(size - size // 2, workers - workers // 2), (size // 2, workers // 2)]
    with ExitStack() as stack:
        groups = []
        start = 0
        for count, owners in parts:
            batch = native_module().SimBatch(seeds[start : start + count], owners, "London")
            stack.callback(batch.close)
            groups.append(SimulationGroup(batch, start, count))
            start += count
        executor = None
        if len(groups) > 1:
            executor = ThreadPoolExecutor(max_workers=len(groups), thread_name_prefix="london-step")
            stack.callback(executor.shutdown, wait=True, cancel_futures=True)
        yield _Collection(groups, executor, controls, training, graph, search)
