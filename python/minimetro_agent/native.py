"""Direct in-process batches; JSON compatibility for older native extensions."""
from __future__ import annotations

import importlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from .contracts import public_observation


def native_module():
    errors = []
    for name in ("minimetro_agent.minimetro_native", "minimetro_native"):
        try:
            return importlib.import_module(name)
        except ImportError as error:
            errors.append(str(error))
    raise RuntimeError(
        "The Rust simulator binding is not installed. Run `maturin develop --release` "
        "from the repository in its Python virtual environment. " + "; ".join(errors)
    )


def decode(value: Any) -> Any:
    return json.loads(value) if isinstance(value, (str, bytes, bytearray)) else value


def default_worker_count():
    """Conservative owner budget, respecting container/process CPU affinity."""
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    return min(4, max(1, available or 1))


def _seeds(values):
    values = list(values)
    if not 1 <= len(values) <= 256 or any(type(value) is not int or not 0 <= value < 2**64 for value in values):
        raise ValueError("a simulator batch needs 1..256 unsigned 64-bit seeds")
    return values


def _observations(values, count):
    values = [values] if isinstance(values, dict) else list(values)
    if len(values) not in (1, count):
        raise ValueError("provide one public observation or one per scenario seed")
    return [public_observation(value) for value in values]


class NativeBatch:
    def __init__(self, seeds: list[int] | None = None, *, _inner=None):
        self._inner = _inner if _inner is not None else native_module().SimBatch(_seeds([1] if seeds is None else seeds))

    @classmethod
    def scenarios(cls, observations, seeds: list[int], *, workers=1):
        seeds = _seeds(seeds)
        if type(workers) is not int or workers < 1:
            raise ValueError("scenario workers must be a positive integer")
        if workers != 1:
            return ParallelBatch.scenarios(observations, seeds, workers=workers)
        observations = _observations(observations, len(seeds))
        batch = native_module().SimBatch
        inner = (batch.scenario_from_objects(observations, seeds) if hasattr(batch, "scenario_from_objects")
                 else batch.scenario_from_observations(json.dumps(observations, allow_nan=False), seeds))
        return cls(_inner=inner)

    def replace_scenarios(self, observations, seeds):
        seeds = _seeds(seeds)
        values = _observations(observations, len(seeds))
        inner = self._require_open()
        if hasattr(inner, "replace_scenario_objects"):
            inner.replace_scenario_objects(values, seeds)
        else:
            inner.replace_scenarios(json.dumps(values, allow_nan=False), seeds)

    def close(self):
        """Release the Rust owner even if this Python wrapper remains referenced."""
        inner = self._inner
        self._inner = None
        if inner is not None and hasattr(inner, "close"):
            inner.close()

    def __enter__(self):
        self._require_open()
        return self

    def __exit__(self, *_):
        self.close()

    def _require_open(self):
        if self._inner is None:
            raise RuntimeError("native simulator batch is closed")
        return self._inner

    def observe(self):
        inner = self._require_open()
        values = inner.observe_objects() if hasattr(inner, "observe_objects") else decode(inner.observe())
        if isinstance(values, dict):
            values = values["observations"]
        return [public_observation(value, copy=False) for value in values]

    def reset(self, seeds: list[int]):
        inner = self._require_open()
        values = inner.reset_objects(_seeds(seeds)) if hasattr(inner, "reset_objects") else decode(inner.reset(_seeds(seeds)))
        if isinstance(values, dict):
            values = values["observations"]
        return [public_observation(value, copy=False) for value in values]

    def step(self, plans: list[dict[str, Any]], n_ticks: int | list[int]):
        inner = self._require_open()
        if isinstance(n_ticks, list):
            if len(n_ticks) != len(plans) or any(value < 0 for value in n_ticks):
                raise ValueError("one non-negative tick count is required per plan")
            result = (inner.step_objects(plans, n_ticks) if hasattr(inner, "step_objects")
                      else decode(inner.step_each(json.dumps(plans, allow_nan=False), n_ticks)))
        elif n_ticks < 0:
            raise ValueError("n_ticks must be non-negative")
        else:
            result = (inner.step_objects(plans, [n_ticks]) if hasattr(inner, "step_objects")
                      else decode(inner.step(json.dumps(plans, allow_nan=False), n_ticks)))
        result["observations"] = [public_observation(value, copy=False) for value in result["observations"]]
        return result

    def checkpoint(self):
        return self._require_open().checkpoint()

    def restore(self, tokens):
        return [public_observation(value) for value in decode(self._require_open().restore(tokens))]


@dataclass(frozen=True)
class ParallelCheckpoint:
    owner: object
    generation: int
    tokens: tuple


class ParallelBatch:
    """A bounded group of persistent Rust owners with stable simulator order.

    Each native App stays on its owning Rust thread. There is no Send coercion
    of a Bevy App and no model inference inside these engine worker threads.
    """
    def __init__(self, seeds, *, workers=None, _observations=None):
        seeds = _seeds(seeds)
        workers = default_worker_count() if workers is None else workers
        if type(workers) is not int or workers < 1:
            raise ValueError("a parallel batch needs at least one integer worker")
        self.workers = min(workers, len(seeds))
        self.size = len(seeds)
        self.closed = False
        self._identity = object()
        self._generation = 0
        self.batches = []
        self.executor = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="sim-batch")
        futures = []
        try:
            observation_chunks = self._scenario_chunks(_observations) if _observations is not None else None
            for index, chunk in enumerate(self._chunks(seeds)):
                if observation_chunks is None:
                    futures.append(self.executor.submit(NativeBatch, chunk))
                else:
                    futures.append(self.executor.submit(NativeBatch.scenarios, observation_chunks[index], chunk))
            self.batches = [future.result() for future in futures]
        except BaseException:
            # Other constructor jobs may have succeeded before a sibling failed.
            # Finish/cancel them, then explicitly release every completed owner.
            self.executor.shutdown(wait=True, cancel_futures=True)
            for future in futures:
                if future.done() and not future.cancelled():
                    try:
                        batch = future.result()
                    except BaseException:
                        continue
                    batch.close()
            self.batches.clear()
            self.closed = True
            raise

    @classmethod
    def scenarios(cls, observations, seeds, *, workers=None):
        seeds = _seeds(seeds)
        return cls(seeds, workers=workers, _observations=_observations(observations, len(seeds)))

    def _scenario_chunks(self, observations):
        return [observations] * self.workers if len(observations) == 1 else self._chunks(observations)

    def _chunks(self, values):
        size, extra = divmod(len(values), self.workers)
        chunks, offset = [], 0
        for index in range(self.workers):
            count = size + int(index < extra)
            chunks.append(values[offset:offset + count])
            offset += count
        return chunks

    def _require_open(self):
        if self.closed:
            raise RuntimeError("parallel simulator batch is closed")

    def _results(self, futures):
        # Always drain siblings before returning an error: a failed batch cannot
        # leave other owners advancing behind the caller's next operation.
        results, error = [], None
        for future in futures:
            try:
                results.append(future.result())
            except BaseException as caught:
                error = error or caught
        if error is not None:
            try:
                self.close()
            except BaseException:
                pass
            raise error
        return results

    def observe(self):
        self._require_open()
        futures = [self.executor.submit(batch.observe) for batch in self.batches]
        return [value for result in self._results(futures) for value in result]

    def reset(self, seeds):
        self._require_open()
        seeds = _seeds(seeds)
        if len(seeds) != self.size:
            raise ValueError("reset requires one seed per existing simulator")
        futures = [self.executor.submit(batch.reset, chunk) for batch, chunk in
                   zip(self.batches, self._chunks(seeds))]
        results = self._results(futures)
        self._generation += 1
        return [value for result in results for value in result]

    def replace_scenarios(self, observations, seeds):
        self._require_open()
        seeds = _seeds(seeds)
        if len(seeds) != self.size:
            raise ValueError("scenario replacement requires one seed per existing simulator")
        chunks = self._scenario_chunks(_observations(observations, len(seeds)))
        self._results([self.executor.submit(batch.replace_scenarios, values, seed_chunk)
                       for batch, values, seed_chunk in zip(self.batches, chunks, self._chunks(seeds))])
        self._generation += 1

    def step(self, plans, n_ticks):
        self._require_open()
        if len(plans) != self.size:
            raise ValueError("one plan is required per simulator")
        if isinstance(n_ticks, list):
            if len(n_ticks) != self.size or any(value < 0 for value in n_ticks):
                raise ValueError("one non-negative tick count is required per simulator")
        elif n_ticks < 0:
            raise ValueError("n_ticks must be non-negative")
        chunks = self._chunks(plans)
        ticks = self._chunks(n_ticks) if isinstance(n_ticks, list) else [n_ticks] * self.workers
        futures = [self.executor.submit(batch.step, chunk, tick) for batch, chunk, tick in
                   zip(self.batches, chunks, ticks)]
        results = self._results(futures)
        keys = set().union(*(result.keys() for result in results))
        return {key: [value for result in results for value in result.get(key, [])] for key in keys}

    def checkpoint(self):
        self._require_open()
        tokens = self._results([self.executor.submit(batch.checkpoint) for batch in self.batches])
        return ParallelCheckpoint(self._identity, self._generation, tuple(tuple(value) for value in tokens))

    def restore(self, checkpoint):
        self._require_open()
        if not isinstance(checkpoint, ParallelCheckpoint) or checkpoint.owner is not self._identity \
                or checkpoint.generation != self._generation:
            raise ValueError("checkpoint belongs to another batch or an earlier reset")
        results = self._results([self.executor.submit(batch.restore, list(tokens))
                                for batch, tokens in zip(self.batches, checkpoint.tokens)])
        return [value for result in results for value in result]

    def __enter__(self):
        self._require_open()
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.executor.shutdown(wait=True, cancel_futures=True)
        finally:
            error = None
            for batch in self.batches:
                try:
                    batch.close()
                except BaseException as caught:
                    error = error or caught
            self.batches.clear()
            if error is not None:
                raise error


class ScenarioPool:
    """Reuse bounded owners between public reconstructions; no live-game access."""
    def __init__(self, workers=1):
        if type(workers) is not int or workers < 1:
            raise ValueError("scenario workers must be a positive integer")
        self.workers = workers
        self.batch = None
        self.size = 0

    def __call__(self, observations, seeds):
        seeds = _seeds(seeds)
        if self.batch is not None and self.size != len(seeds):
            self.close()
        try:
            if self.batch is None:
                self.batch = NativeBatch.scenarios(observations, seeds, workers=self.workers)
                self.size = len(seeds)
            else:
                self.batch.replace_scenarios(observations, seeds)
        except BaseException:
            self.close()
            raise
        return self.batch

    def close(self):
        batch, self.batch = self.batch, None
        self.size = 0
        if batch is not None:
            batch.close()
