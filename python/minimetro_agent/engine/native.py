"""Rust simulation owners and batch scheduling."""

from __future__ import annotations

import importlib
import os
from dataclasses import dataclass
from functools import wraps
from itertools import islice
from threading import Lock
from typing import Any

from minimetro_agent.contracts import (
    CITIES,
    MAX_STEP_TICKS,
    RULES_VERSION,
    plan,
    public_observation,
)

API_VERSION = 11


def native_module():
    try:
        module = importlib.import_module("minimetro_agent.minimetro_native")
    except ImportError as error:
        raise RuntimeError(
            "Build the Rust binding with `maturin develop --release` in the project virtualenv"
        ) from error
    if getattr(module, "API_VERSION", None) != API_VERSION:
        raise RuntimeError(
            "native API mismatch; rebuild the binding with `maturin develop --release`"
        )
    if getattr(module, "RULES_VERSION", None) != RULES_VERSION:
        raise RuntimeError(f"native extension must use simulation rules {RULES_VERSION}")
    return module


def public_structure_compatible(before, after):
    """Compare visible command-relevant structure across two sensor samples."""
    if any("unlocked_lines" not in item.get("stock", {}) for item in (before, after)):
        # Minimal external engines may expose only an opaque structural revision.
        if "revision" in before and "revision" in after:
            return before["revision"] == after["revision"]
        return before == after
    return native_module().public_structure_compatible(before, after)


def default_worker_count():
    """Conservative owner budget, respecting container/process CPU affinity."""
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    return min(4, max(1, available or 1))


def _seeds(values):
    # One extra item distinguishes a full batch from an oversized iterable.
    values = list(islice(values, 257))
    if not 1 <= len(values) <= 256 or any(
        type(value) is not int or not 0 <= value < 2**64 for value in values
    ):
        raise ValueError("a simulator batch needs 1..256 unsigned 64-bit seeds")
    return values


def _observations(values, count):
    values = [values] if isinstance(values, dict) else list(islice(values, count + 1))
    if len(values) not in (1, count):
        raise ValueError("provide one public observation or one per scenario seed")
    return [public_observation(value) for value in values]


@dataclass(frozen=True)
class NativeCheckpoint:
    owner: object
    generation: int
    tokens: tuple[int, ...]


def _batch_operation(method):
    @wraps(method)
    def serialized(self, *args, **kwargs):
        # Native owners serialize dispatch. The matching snapshot and checkpoint
        # generation must change in that same order when the GIL is released.
        with self._lock:
            return method(self, *args, **kwargs)

    return serialized


class NativeBatch:
    def __init__(self, seeds=None, *, workers=1, city="London", _inner=None, _size=None):
        seeds = _seeds([1] if seeds is None else seeds)
        if type(workers) is not int or not 1 <= workers <= 256:
            raise ValueError("workers must be an integer in 1..256")
        if city not in CITIES:
            raise ValueError(f"unknown city {city!r}; expected one of {', '.join(CITIES)}")
        self._inner = (
            _inner if _inner is not None else native_module().SimBatch(seeds, workers, city)
        )
        self.size = len(seeds) if _size is None else _size
        self.workers = min(workers, self.size)
        self._lock = Lock()
        self._identity = object()
        self._generation = 0
        self._observed = None

    @classmethod
    def scenarios(cls, observations, seeds, *, workers=1):
        seeds = _seeds(seeds)
        values = _observations(observations, len(seeds))
        inner = native_module().SimBatch.scenario_from_objects(values, seeds, workers)
        return cls(seeds, workers=workers, _inner=inner)

    def _require_open(self):
        if self._inner is None:
            raise RuntimeError("native simulator batch is closed")
        return self._inner

    @property
    def closed(self):
        return self._inner is None

    def _remember(self, values, *, controls=False):
        # Native results are freshly allocated and owned by this adapter.
        self._observed = (controls, values)
        return [public_observation(value) for value in values]

    @_batch_operation
    def observe(self, *, controls=False):
        inner = self._require_open()
        return self._remember(inner.observe_objects(controls=controls), controls=controls)

    @_batch_operation
    def reset(self, seeds):
        seeds = _seeds(seeds)
        if len(seeds) != self.size:
            raise ValueError("reset must preserve batch size")
        result = self._require_open().reset_objects(seeds)
        self._generation += 1
        return self._remember(result)

    @_batch_operation
    def replace_scenarios(self, observations, seeds):
        seeds = _seeds(seeds)
        if len(seeds) != self.size:
            raise ValueError("scenario replacement must preserve batch size")
        self._require_open().replace_scenario_objects(_observations(observations, self.size), seeds)
        self._generation += 1
        self._observed = None

    @_batch_operation
    def step(self, plans, n_ticks, *, events=False):
        inner = self._require_open()
        if len(plans) != self.size:
            raise ValueError("one plan per simulator is required")
        ticks = n_ticks if isinstance(n_ticks, list) else [n_ticks] * self.size
        if len(ticks) != self.size or any(
            type(n) is not int or not 0 <= n <= MAX_STEP_TICKS for n in ticks
        ):
            raise ValueError("one integer tick budget in 0..1000000 per simulator is required")
        active = [
            index
            for index, (proposal, count) in enumerate(zip(plans, ticks))
            if count or proposal != plan()
        ]
        result: dict[str, list[Any]]
        if len(active) == self.size:
            result = inner.step_active(active, plans, ticks, events=events, controls=events)
            del result["indices"]
            result["observations"] = self._remember(result["observations"], controls=events)
            return result
        cached_controls, observed = self._observed or (False, None)
        if observed is None or cached_controls != events:
            observed = inner.observe_objects(controls=events)
        result = {
            "observations": list(observed),
            "rewards": [0.0] * self.size,
            "terminals": [row["terminal"] for row in observed],
            "truncated": [False] * self.size,
            "executed_ticks": [0] * self.size,
            "outcomes": [{"accepted": True, "applied": 1, "reason": None} for _ in ticks],
        }
        if active:
            following = inner.step_active(
                active,
                [plans[i] for i in active],
                [ticks[i] for i in active],
                events=events,
                controls=events,
            )
            for offset, index in enumerate(following.pop("indices")):
                for key, values in following.items():
                    result[key][index] = values[offset]
        result["observations"] = self._remember(result["observations"], controls=events)
        return result

    @_batch_operation
    def checkpoint(self):
        return NativeCheckpoint(
            self._identity, self._generation, tuple(self._require_open().checkpoint())
        )

    def _tokens(self, checkpoint):
        self._require_open()
        if (
            not isinstance(checkpoint, NativeCheckpoint)
            or checkpoint.owner is not self._identity
            or checkpoint.generation != self._generation
        ):
            raise ValueError("checkpoint belongs to another batch or an earlier reset")
        return list(checkpoint.tokens)

    @_batch_operation
    def restore(self, checkpoint):
        return self._remember(self._require_open().restore_objects(self._tokens(checkpoint)))

    @_batch_operation
    def release(self, checkpoint):
        self._require_open().release(self._tokens(checkpoint))

    @_batch_operation
    def close(self):
        inner, self._inner = self._inner, None
        self._observed = None
        if inner is not None:
            inner.close()

    def __enter__(self):
        self._require_open()
        return self

    def __exit__(self, *_):
        self.close()


class ParallelBatch(NativeBatch):
    """Convenience batch using the configured number of native owners."""

    def __init__(self, seeds, *, workers=None, city="London", **kwargs):
        super().__init__(
            seeds,
            workers=default_worker_count() if workers is None else workers,
            city=city,
            **kwargs,
        )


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
