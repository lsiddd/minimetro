"""Adapter ownership plus bounded, independently owned native worlds."""
import gc
import weakref
from types import SimpleNamespace

import pytest
from minimetro_agent.contracts import CITIES, plan
from minimetro_agent.engine import native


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


@pytest.mark.parametrize("seed", [42, 2**42 + 13])
def test_restoring_a_running_line_reproduces_deliveries_and_rewards(seed):
    with native.NativeBatch([seed]) as batch:
        stops = [station["id"] for station in batch.observe()[0]["stations"]]
        route = {"type": "set_line", "line": 0, "stops": stops, "closed": False}
        edit = batch.step([plan([route])], 180)
        assert edit["outcomes"][0]["accepted"]
        checkpoint = batch.checkpoint()
        trip = batch.step([plan()], 3600)
        delivered = trip["observations"][0]["score"] - edit["observations"][0]["score"]
        assert delivered > 0
        assert trip["rewards"] == [delivered]
        assert batch.restore(checkpoint) == edit["observations"]
        assert batch.step([plan()], 3600) == trip
        batch.release(checkpoint)


@pytest.mark.parametrize("seeds,workers", [([], 1), ([1], 0), ([1], 257)])
def test_invalid_native_configuration_fails_before_construction(seeds, workers):
    with pytest.raises(ValueError):
        native.ParallelBatch(seeds, workers=workers)


@pytest.mark.parametrize("seeds,workers", [([42], 1), ([42, 43, 44], 2)])
def test_checkpoint_limit_preserves_batch_and_outstanding_handles(seeds, workers):
    with native.NativeBatch(seeds, workers=workers) as batch:
        initial = batch.observe()
        handles = [batch.checkpoint() for _ in range(64)]
        with pytest.raises(RuntimeError, match="checkpoint capacity"):
            batch.checkpoint()
        assert not batch.closed
        batch.release(handles[0])
        batch.step([plan()] * len(seeds), 3)
        replacement = batch.checkpoint()
        assert batch.restore(handles[-1]) == initial
        assert batch.restore(replacement)[0]["tick"] == 3
        batch.reset(seeds)
        assert batch.restore(batch.checkpoint()) == initial


@pytest.mark.parametrize("workers", [1, 2])
def test_invalid_checkpoint_operation_preserves_all_worlds_and_handles(workers):
    batch = native.native_module().SimBatch([42, 43], workers)
    try:
        initial = batch.observe_objects()
        tokens = batch.checkpoint()
        batch.step_active([0, 1], [plan(), plan()], [2, 3])
        advanced = batch.observe_objects()
        for invalid in [tokens[::-1], [tokens[0], 0]]:
            for operation in [batch.restore_objects, batch.release]:
                with pytest.raises(RuntimeError, match="unknown checkpoint"):
                    operation(invalid)
                assert batch.observe_objects() == advanced
        assert batch.restore_objects(tokens) == initial
        batch.release(tokens)
        with pytest.raises(RuntimeError, match="unknown checkpoint"):
            batch.release(tokens)
        assert batch.observe_objects() == initial
    finally:
        batch.close()


@pytest.mark.parametrize("workers", [1, 2])
def test_failed_scenario_replacement_preserves_all_worlds_and_checkpoints(workers):
    with native.NativeBatch([1, 2], workers=workers) as batch:
        initial = batch.observe()
        checkpoint = batch.checkpoint()
        advanced = batch.step([plan(), plan()], [10, 20])["observations"]
        # The train is allocated after validation, while the world is built.
        broken = {**initial[1], "stock": {**initial[1]["stock"], "locomotives": 2**64 - 1}}
        route = [station["id"] for station in broken["stations"][:2]]
        broken["lines"] = [{"index": 0, "closed": False, "stops": route}]
        broken["trains"] = [{
            "id": max(route) + 100, "line": 0, "x": 0., "y": 0., "angle": 0.,
            "carriages": 0, "shinkansen": False, "passengers": [[]],
        }]
        with pytest.raises(RuntimeError):
            batch.replace_scenarios([initial[0], broken], [3, 4])
        assert batch.observe() == advanced
        assert batch.restore(checkpoint) == initial
        batch.replace_scenarios(initial, [3, 4])
        with pytest.raises(ValueError, match="earlier reset"):
            batch.restore(checkpoint)


def test_batch_stops_reading_seed_iterator_at_capacity():
    def oversized():
        yield from range(257)
        pytest.fail("read beyond the native batch capacity")

    with pytest.raises(ValueError, match="1..256"):
        native.NativeBatch(oversized())


def test_scenario_input_stops_after_the_first_excess_observation():
    def oversized():
        yield from ({}, {}, {})
        pytest.fail("read beyond the required observation count")

    with pytest.raises(ValueError, match="one public observation or one per scenario seed"):
        native.NativeBatch.scenarios(oversized(), [1, 2])


@pytest.mark.parametrize("city", CITIES)
def test_scored_cities_keep_their_rules_on_checkpoint_restore_and_seed_reset(city):
    seeds = [17, 23]
    with native.ParallelBatch(seeds, workers=2, city=city) as batch:
        opening = batch.observe()
        assert all((row["map"], row["mode"]) == (city, "Normal") for row in opening)
        checkpoint = batch.checkpoint()
        stepped = batch.step([plan(), plan()], [60, 90])
        assert batch.restore(checkpoint) == opening
        assert batch.step([plan(), plan()], [60, 90]) == stepped
        with native.NativeBatch(seeds[::-1], city=city) as fresh:
            assert batch.reset(seeds[::-1]) == fresh.observe() == opening[::-1]


def test_native_city_selectors_reject_an_unknown_city_before_a_batch_is_started():
    with pytest.raises(ValueError, match="city"):
        native.NativeBatch([42], city="Unknown")
    with pytest.raises(ValueError, match="city"):
        native.native_module().SimBatch([42], city="Unknown")
