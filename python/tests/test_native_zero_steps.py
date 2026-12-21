"""Idle slot snapshots remain isolated and do not change future simulation."""
from copy import deepcopy

import pytest
from minimetro_agent.contracts import plan
from minimetro_agent.engine.native import NativeBatch, native_module


@pytest.fixture(autouse=True)
def require_native_binding():
    try:
        native_module()
    except RuntimeError as error:
        pytest.skip(str(error))


def test_idle_steps_preserve_snapshot_ownership_and_future_ticks():
    with NativeBatch([42, 43]) as idle, NativeBatch([42, 43]) as reference:
        initial = idle.observe()
        expected = deepcopy(initial)
        initial[0]["stock"]["tunnels"] = 999
        initial[0]["stations"][0]["x"] = 999
        assert idle.step([plan(), plan()], 0)["observations"] == expected
        for _ in range(4):
            for _ in range(3):
                result = idle.step([plan(), plan()], 0)
                assert result["observations"] == reference.observe()
                assert result["executed_ticks"] == [0, 0]
                assert result["rewards"] == [0.0, 0.0]
            assert idle.step([plan(), plan()], [60, 120]) == reference.step([plan(), plan()], [60, 120])


def test_idle_cache_refreshes_after_edits_reset_and_restore():
    with NativeBatch([42]) as batch:
        observation = batch.observe()[0]
        stops = [station["id"] for station in observation["stations"][:2]]
        edited = batch.step([plan([{"type": "set_line", "line": 0, "stops": stops, "closed": False}])], 0)
        assert edited["outcomes"][0]["accepted"]
        assert edited["observations"][0]["lines"][0]["stops"] == stops
        assert batch.step([plan()], 0)["observations"] == edited["observations"]
        tokens = batch.checkpoint()
        batch.step([plan()], 60)
        restored = batch.restore(tokens)
        assert batch.step([plan()], 0)["observations"] == restored
        reset = batch.reset([7])
        assert batch.step([plan()], 0)["observations"] == reset


@pytest.mark.parametrize("initial_controls", [False, True])
def test_idle_slots_follow_the_current_control_mode(initial_controls):
    with NativeBatch([42, 43], workers=2) as batch:
        stops = [station["id"] for station in batch.observe()[0]["stations"]]
        route = {"type": "set_line", "line": 0, "stops": stops, "closed": False}
        batch.step([plan([route]), plan()], [1, 0])
        before = batch.observe(controls=initial_controls)[0]
        for events in (not initial_controls, initial_controls):
            result = batch.step([plan(), plan()], [0, 25], events=events)
            idle, moving = result["observations"]
            assert result["executed_ticks"] == [0, 25]
            assert idle["tick"] == before["tick"]
            assert ("room" in idle["lines"][0]) is events
            assert ("room" in moving["lines"][0]) is events
            assert ("service" in idle["trains"][0]) is events
        assert idle == before


def test_directed_drop_preserves_its_target_through_a_native_checkpoint():
    with NativeBatch([42]) as batch:
        stops = [station["id"] for station in batch.observe()[0]["stations"][:3]]
        route = {"type": "set_line", "line": 0, "stops": stops, "closed": False}
        target = {"line": 0, "from": stops[1], "to": stops[0], "fraction": 0.5}
        deployed = batch.step([plan([route, {"type": "deploy_train_at", **target}])], 0)
        assert deployed["outcomes"][0]["accepted"]
        train, = deployed["observations"][0]["trains"]
        move = {
            "type": "move_train_to", "train": train["id"], "line": 0,
            "from": stops[2], "to": stops[1], "fraction": 0.0,
        }
        pending = batch.step([plan([move])], 0)
        assert pending["outcomes"][0]["accepted"]
        assert pending["observations"][0]["trains"] == [train]
        checkpoint = batch.checkpoint()
        try:
            completed = batch.step([plan()], 600)
            batch.restore(checkpoint)
            assert batch.step([plan()], 600) == completed
        finally:
            batch.release(checkpoint)


def test_idle_cache_refreshes_after_public_scenario_replacement():
    with NativeBatch([42]) as source:
        first = source.observe()[0]
        source.step([plan()], 60)
        following = source.observe()[0]
    with NativeBatch.scenarios(first, [71]) as reused:
        reused.step([plan()], 0)
        reused.replace_scenarios(following, [72])
        with NativeBatch.scenarios(following, [72]) as fresh:
            assert reused.step([plan()], 0) == fresh.step([plan()], 0)


def test_concurrent_steps_keep_cached_idle_slots_at_the_latest_native_ticks():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    with NativeBatch([42, 43], workers=2) as batch:
        batch.observe()
        start = Barrier(2)

        def advance_slot(slot):
            ticks = [0, 0]
            ticks[slot] = 200
            start.wait()
            for _ in range(3):
                batch.step([plan(), plan()], ticks)

        with ThreadPoolExecutor(max_workers=2) as workers:
            list(workers.map(advance_slot, (0, 1)))

        idle = batch.step([plan(), plan()], 0)["observations"]
        assert [row["tick"] for row in idle] == [600, 600]
        assert idle == batch.observe()


def test_observe_after_active_step_refreshes_only_the_changed_slot_and_separates_controls():
    from contextlib import closing

    with closing(native_module().SimBatch([24, 92], 2)) as batch:
        before = batch.observe_objects()
        result = batch.step_active([1], [plan()], [75], controls=True)
        controls = batch.observe_objects(controls=True)
        assert controls[1] == result["observations"][0]
        plain = batch.observe_objects()
        assert plain[0] == before[0]
        assert plain[1]["tick"] == controls[1]["tick"] == 75
        assert "room" in controls[1]["lines"][0]
        assert "room" not in plain[1]["lines"][0]
        assert plain == batch.observe_objects()


def test_sparse_active_steps_keep_global_indices_across_idle_partitions():
    from contextlib import closing

    with closing(native_module().SimBatch(list(range(11)), 5)) as batch:
        for changed in ([], [9, 3], [5, 6], [10, 0]):
            result = batch.step_active(changed, [plan()] * len(changed), [25] * len(changed))
            assert result["indices"] == sorted(changed)
            assert result["executed_ticks"] == [25] * len(changed)
        with pytest.raises(RuntimeError, match="invalid active batch"):
            batch.step_active([6, 6], [plan(), plan()], [25, 25])
        assert [o["tick"] for o in batch.observe_objects()] == [
            25, 0, 0, 25, 0, 25, 25, 0, 0, 25, 25
        ]
