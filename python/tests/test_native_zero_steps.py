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
