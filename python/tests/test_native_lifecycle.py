"""Ownership tests using fakes, without loading Rust or starting simulators."""
from __future__ import annotations

import gc
import threading
import weakref

import pytest

from minimetro_agent import native


class FakeOwner:
    pass


def test_native_close_releases_owner_while_wrapper_is_still_alive():
    owner = FakeOwner()
    reference = weakref.ref(owner)
    batch = native.NativeBatch(_inner=owner)
    del owner
    batch.close()
    batch.close()
    gc.collect()
    assert reference() is None
    with pytest.raises(RuntimeError, match="closed"):
        batch.observe()


def test_parallel_close_releases_each_owner_once_and_shuts_down_executor(monkeypatch):
    created = []

    class FakeBatch:
        def __init__(self, seeds):
            self.seeds = seeds
            self.closes = 0
            created.append(self)

        def close(self):
            self.closes += 1

    monkeypatch.setattr(native, "NativeBatch", FakeBatch)
    batch = native.ParallelBatch([1, 2, 3], workers=2)
    assert len(batch.batches) == 2
    batch.close()
    batch.close()
    assert not batch.batches
    assert [value.closes for value in created] == [1, 1]
    with pytest.raises(RuntimeError, match="closed"):
        batch.observe()
    with pytest.raises(RuntimeError, match="shutdown"):
        batch.executor.submit(lambda: None)


def test_parallel_constructor_failure_closes_successful_sibling_owners(monkeypatch):
    successful = threading.Event()
    created = []

    class FakeBatch:
        def __init__(self, seeds):
            self.closes = 0
            if seeds == [2]:
                assert successful.wait(timeout=2)
                raise RuntimeError("second owner failed")
            created.append(self)
            successful.set()

        def close(self):
            self.closes += 1

    monkeypatch.setattr(native, "NativeBatch", FakeBatch)
    with pytest.raises(RuntimeError, match="second owner failed"):
        native.ParallelBatch([1, 2], workers=2)
    assert len(created) == 1 and created[0].closes == 1


def test_parallel_batch_rejects_empty_or_invalid_worker_configuration():
    with pytest.raises(ValueError):
        native.ParallelBatch([], workers=2)
    with pytest.raises(ValueError):
        native.ParallelBatch([1], workers=0)
