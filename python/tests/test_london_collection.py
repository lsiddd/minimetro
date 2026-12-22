import gzip
import json
from contextlib import closing
from threading import Event, current_thread
from types import SimpleNamespace

import numpy as np
import pytest
from minimetro_agent.engine.native import native_module
from minimetro_agent.learning import london_collection as collection
from minimetro_agent.learning.london_curriculum import Root
from minimetro_agent.policy.london_attention import History
from minimetro_agent.policy.london_critic import PHYSICS_WIDTH


def _pool(seeds, workers, asynchronous=True):
    return collection.london_collection(
        seeds, workers, asynchronous=asynchronous, controls=True, training=True, graph=True
    )


@pytest.mark.parametrize(
    "size, workers, training, graph",
    [(8, 8, True, True), (64, 1, True, True), (64, 8, False, True), (64, 8, True, False)],
)
def test_small_or_legacy_collection_uses_one_batch_without_an_executor(
    size, workers, training, graph, monkeypatch
):
    def factory(*args):
        return SimpleNamespace(close=lambda: None)

    monkeypatch.setattr(collection, "native_module", lambda: SimpleNamespace(SimBatch=factory))
    with collection.london_collection(
        range(size), workers, asynchronous=True, controls=graph, training=training, graph=graph
    ) as pool:
        assert len(pool.groups) == 1 and pool.executor is None


def test_partitioned_steps_match_native_single_batch_with_a_prefix_in_the_second_group(tmp_path):
    seeds = list(range(6_201_001, 6_201_018))
    starts = [None] * len(seeds)
    wait = {"actions": [{"type": "wait"}]}
    with closing(native_module().SimBatch([seeds[12]], 1, "London")) as batch:
        r = batch.step_active([0], [wait], [25], controls=True, events=True)
        o = r["observations"][0]
        path = tmp_path / "root.json.gz"
        row = dict(plan=wait, advance=25, accepted=True, tick=o["tick"], score=o["score"])
        path.write_bytes(gzip.compress(json.dumps([row]).encode()))
        starts[12] = Root(seeds[12], 1, o["tick"], o["score"], path)

    def collect(asynchronous):
        history = [History() for _ in seeds]
        seen = []
        steps = [[] for _ in seeds]

        def decide(active, physics, group):
            return [wait] * len(active), [75] * len(active), physics

        with _pool(seeds, 5, asynchronous) as pool:
            obs = pool.observe(history, starts, 25, seen.append)
            assert obs[12] == o and len(seen) == 1
            assert all(row["tick"] == 0 for i, row in enumerate(obs) if i != 12)
            for active, physics, result, before, after in pool.steps(decide):
                assert result["indices"] == active
                for j, i in enumerate(active):
                    steps[i].append(
                        (result["observations"][j], before[i], after[i], physics[j].tobytes())
                    )
                if all(len(entries) == 2 for entries in steps):
                    break
        return steps

    assert collect(True) == collect(False)


@pytest.mark.parametrize("failure", [None, "create", "inference", "step"])
def test_overlap_keeps_slot_order_and_closes_each_batch_after_pending_work(monkeypatch, failure):
    caller = current_thread()
    first_started, second_started = Event(), Event()
    batches = []

    class Batch:
        def __init__(self, seeds, workers, city):
            if failure == "create" and batches:
                raise RuntimeError(failure)
            self.seeds, self.workers = seeds, workers
            self.round = 0
            self.closed = self.busy = False
            batches.append(self)

        def training_potentials(self):
            return [s + 100 * self.round for s in self.seeds]

        def training_entities(self, *, packed):
            assert packed
            return [
                np.full(PHYSICS_WIDTH, x, np.float32).tobytes() for x in self.training_potentials()
            ]

        def step_active(self, indices, plans, ticks, *, controls, events, potentials):
            assert controls and events and potentials
            assert (current_thread() is caller) == (self.round == 3)
            assert not self.busy and not self.closed
            self.busy = True
            try:
                if self is batches[0]:
                    first_started.set()
                    assert second_started.wait(5)
                    if failure == "step":
                        raise RuntimeError(failure)
                assert plans == [self.seeds[i] for i in indices]
                self.round += 1
                rows = [{"terminal": self.round == 1 + s % (4 if s < 33 else 2)} for s in plans]
                return dict(
                    indices=indices, observations=rows, potentials=self.training_potentials()
                )
            finally:
                self.busy = False

        def close(self):
            assert not self.busy and not self.closed
            self.closed = True

    monkeypatch.setattr(collection, "native_module", lambda: SimpleNamespace(SimBatch=Batch))

    def decide(active, physics, group):
        assert current_thread() is caller
        if group.offset:
            assert first_started.wait(5)
            second_started.set()
            if failure == "inference":
                raise RuntimeError(failure)
        return active, [25] * len(active), [int(row[0, 0]) for row in physics]

    def collect():
        order = []
        with _pool(range(65), 5) as pool:
            assert [b.workers for b in batches] == [3, 2]
            for active, entities, result, before, after in pool.steps(decide):
                order.append(active)
                assert result["indices"] == active
                assert entities == [before[i] for i in active]
                assert all(after[i] == before[i] + 100 for i in active)
        return order

    if failure:
        with pytest.raises(RuntimeError, match=failure):
            collect()
    else:
        assert collect() == [
            [i for i in slots if i % limit >= step]
            for step in range(4)
            for slots, limit in ((range(33), 4), (range(33, 65), 2))
            if step < limit
        ]
    assert batches and all(batch.closed for batch in batches)
