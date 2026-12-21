from contextlib import closing

import pytest
from minimetro_agent.contracts import plan
from minimetro_agent.engine.native import native_module


def test_training_forks_preserve_the_exact_slot_and_resample_only_future_events():
    seeds = [0, 1, 77, 2**64 - 1]
    ids = list(range(len(seeds)))
    with closing(native_module().SimBatch([89, 43, 42], 2, "London")) as parent:
        stops = [s["id"] for s in parent.observe_objects()[2]["stations"]]
        edit = plan([dict(type="set_line", line=0, stops=stops, closed=False)])
        step = parent.step_active([2], [edit], [1800], controls=True)
        assert step["outcomes"][0]["accepted"]
        root = step["observations"][0]
        assert root["trains"] and root["tick"] == 1800
        rows = parent.training_entities(packed=True)[2]
        potential = parent.training_potentials()[2]
        checkpoint = parent.checkpoint()
        with (
            closing(parent.fork_training(2, seeds, 2)) as forks,
            closing(parent.fork_training(2, seeds, 1)) as repeat,
        ):
            assert forks.observe_objects(controls=True) == [root] * len(seeds)
            assert forks.training_entities(packed=True) == [rows] * len(seeds)
            assert forks.training_potentials() == pytest.approx([potential] * len(seeds))
            future = forks.step_active(
                ids, [plan()] * len(seeds), [4200] * len(seeds), controls=True
            )
            assert parent.observe_objects(controls=True)[2] == root
            assert repeat.observe_objects(controls=True) == [root] * len(seeds)
            assert (
                repeat.step_active(ids, [plan()] * len(seeds), [4200] * len(seeds), controls=True)
                == future
            )
            assert len({o["revision"] for o in future["observations"]}) > 1
        before = parent.step_active([2], [plan()], [4200], controls=True)
        parent.restore_objects(checkpoint)
        parent.release(checkpoint)
        assert parent.step_active([2], [plan()], [4200], controls=True) == before


def test_invalid_training_forks_do_not_change_the_source_batch():
    with closing(native_module().SimBatch([42])) as parent:
        root = parent.observe_objects(controls=True)
        for slot, seeds, workers in (
            (1, [1, 2], 1),
            (0, [], 1),
            (0, [1], 1),
            (0, [1, 1], 1),
            (0, list(range(257)), 1),
            (0, [1, 2], 0),
            (0, [1, 2], 257),
        ):
            with pytest.raises(RuntimeError):
                parent.fork_training(slot, seeds, workers)
        assert parent.observe_objects(controls=True) == root
        child = parent.fork_training(0, [2, 3], 2)
    with closing(child):
        assert child.observe_objects(controls=True) == root * 2
    with pytest.raises(RuntimeError, match="closed"):
        parent.fork_training(0, [2, 3], 1)
