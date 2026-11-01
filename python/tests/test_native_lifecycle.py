"""Adapter ownership plus bounded, independently owned native worlds."""
import gc
import weakref
from types import SimpleNamespace
import pytest
from minimetro_agent.engine import native
from minimetro_agent.contracts import plan


def test_close_releases_exactly_once_while_wrapper_remains_alive():
    calls=[]
    owner=SimpleOwner(calls)
    reference=weakref.ref(owner)
    batch=native.NativeBatch(_inner=owner)
    del owner
    batch.close()
    batch.close()
    gc.collect()
    assert reference() is None and calls == [1]
    with pytest.raises(RuntimeError, match="closed"):
        batch.observe()


class SimpleOwner:
    def __init__(self, calls):
        self.calls=calls
    def close(self):
        self.calls.append(1)


def test_api_version_mismatch_fails_at_import_boundary(monkeypatch):
    monkeypatch.setattr(native.importlib, "import_module", lambda _: SimpleNamespace(API_VERSION=1))
    with pytest.raises(RuntimeError, match="API mismatch"):
        native.native_module()


def test_native_checkpoint_release_and_batch_isolation():
    with native.ParallelBatch([42, 43, 44], workers=2) as batch:
        original=batch.observe()
        checkpoint=batch.checkpoint()
        batch.step([plan()] * 3, [1, 0, 2])
        assert batch.restore(checkpoint) == original
        batch.release(checkpoint)
        with pytest.raises(RuntimeError, match="unknown checkpoint"):
            batch.restore(checkpoint)


@pytest.mark.parametrize("seeds,workers", [([], 1), ([1], 0), ([1], 257)])
def test_invalid_native_configuration_fails_before_construction(seeds, workers):
    with pytest.raises(ValueError):
        native.ParallelBatch(seeds, workers=workers)
