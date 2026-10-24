"""JSON is used once per batch, never once per simulation tick."""
from __future__ import annotations

import importlib
import json
from concurrent.futures import ThreadPoolExecutor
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


class NativeBatch:
    def __init__(self, seeds: list[int] | None = None, *, _inner=None):
        self._inner = _inner if _inner is not None else native_module().SimBatch(seeds or [1])

    @classmethod
    def scenarios(cls, observations, seeds: list[int]):
        if isinstance(observations, dict):
            observations = public_observation(observations)
        else:
            observations = [public_observation(value) for value in observations]
        inner = native_module().SimBatch.scenario_from_observations(
            json.dumps(observations, allow_nan=False), seeds
        )
        return cls(_inner=inner)

    def observe(self):
        values = decode(self._inner.observe())
        if isinstance(values, dict):
            values = values["observations"]
        return [public_observation(value) for value in values]

    def reset(self, seeds: list[int]):
        values = decode(self._inner.reset(seeds))
        if isinstance(values, dict):
            values = values["observations"]
        return [public_observation(value) for value in values]

    def step(self, plans: list[dict[str, Any]], n_ticks: int | list[int]):
        if isinstance(n_ticks, list):
            if len(n_ticks) != len(plans) or any(value < 0 for value in n_ticks):
                raise ValueError("one non-negative tick count is required per plan")
            result = decode(self._inner.step_each(json.dumps(plans, allow_nan=False), n_ticks))
        elif n_ticks < 0:
            raise ValueError("n_ticks must be non-negative")
        else:
            result = decode(self._inner.step(json.dumps(plans, allow_nan=False), n_ticks))
        result["observations"] = [public_observation(value) for value in result["observations"]]
        return result


class ParallelBatch:
    """Two persistent Rust owners; Python only exchanges batched public data.

    Each native App stays on its owning Rust thread. There is no Send coercion
    of a Bevy App and no model inference inside these engine worker threads.
    """
    def __init__(self, seeds, *, workers=2):
        self.workers = min(workers, len(seeds))
        self.executor = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="sim-batch")
        chunks = self._chunks(seeds)
        self.batches = [future.result() for future in
                        [self.executor.submit(NativeBatch, chunk) for chunk in chunks]]

    def _chunks(self, values):
        size, extra = divmod(len(values), self.workers)
        chunks, offset = [], 0
        for index in range(self.workers):
            count = size + int(index < extra)
            chunks.append(values[offset:offset + count])
            offset += count
        return chunks

    def observe(self):
        futures = [self.executor.submit(batch.observe) for batch in self.batches]
        return [value for future in futures for value in future.result()]

    def reset(self, seeds):
        futures = [self.executor.submit(batch.reset, chunk) for batch, chunk in
                   zip(self.batches, self._chunks(seeds))]
        return [value for future in futures for value in future.result()]

    def step(self, plans, n_ticks):
        chunks = self._chunks(plans)
        ticks = self._chunks(n_ticks) if isinstance(n_ticks, list) else [n_ticks] * self.workers
        futures = [self.executor.submit(batch.step, chunk, tick) for batch, chunk, tick in
                   zip(self.batches, chunks, ticks)]
        results = [future.result() for future in futures]
        keys = set().union(*(result.keys() for result in results))
        return {key: [value for result in results for value in result.get(key, [])] for key in keys}

    def close(self):
        self.executor.shutdown(wait=True)
