"""Bounded concurrency, slot ordering and frozen-policy collection contracts."""
import threading
import time

import pytest

from minimetro_agent import native
from minimetro_agent.contracts import Decision, plan
from minimetro_agent.episodes import play_batch


def observation(seed, tick=0, terminal=False):
    return {"schema_version": 1, "tick": tick, "score": seed, "terminal": terminal,
            "stations": [], "lines": [], "trains": [], "stock": {}}


def test_parallel_owners_overlap_and_preserve_slots_and_tick_budgets(monkeypatch):
    barrier = threading.Barrier(3)
    created = []

    class Batch:
        def __init__(self, seeds):
            self.seeds = list(seeds)
            self.closed = False
            created.append(self)

        def step(self, plans, ticks):
            barrier.wait(timeout=3)
            # Completion order is deliberately different from simulator order.
            time.sleep((5 - self.seeds[0]) * 0.001)
            return {"observations": [observation(seed, tick) for seed, tick in zip(self.seeds, ticks)],
                    "executed_ticks": ticks, "outcomes": [value["actions"] for value in plans]}

        def close(self):
            self.closed = True

    monkeypatch.setattr(native, "NativeBatch", Batch)
    with native.ParallelBatch([1, 2, 3, 4, 5], workers=3) as engine:
        plans = [plan([{"type": "wait", "slot": index}]) for index in range(5)]
        result = engine.step(plans, [1, 2, 3, 4, 5])
        assert [value["score"] for value in result["observations"]] == [1, 2, 3, 4, 5]
        assert result["executed_ticks"] == [1, 2, 3, 4, 5]
        assert [value[0]["slot"] for value in result["outcomes"]] == list(range(5))
        assert len(created) == 3
    assert all(value.closed for value in created)


def test_failed_operation_drains_and_closes_sibling_owners(monkeypatch):
    finished, created = threading.Event(), []

    class Batch:
        def __init__(self, seeds):
            self.seed = seeds[0]
            self.closed = False
            created.append(self)

        def observe(self):
            if self.seed == 1:
                raise RuntimeError("owner failed")
            time.sleep(0.02)
            finished.set()
            return [observation(self.seed)]

        def close(self):
            self.closed = True

    monkeypatch.setattr(native, "NativeBatch", Batch)
    batch = native.ParallelBatch([1, 2], workers=2)
    with pytest.raises(RuntimeError, match="owner failed"):
        batch.observe()
    assert finished.is_set() and all(value.closed for value in created)
    with pytest.raises(RuntimeError, match="closed"):
        batch.observe()


def test_scenario_pool_reuses_owners_and_replaces_public_worlds(monkeypatch):
    created = []

    class Batch:
        def __init__(self, observations, seeds, workers):
            self.replacements = []
            self.closed = False
            self.workers = workers
            created.append(self)

        def replace_scenarios(self, observations, seeds):
            self.replacements.append((observations, seeds))

        def close(self):
            self.closed = True

    monkeypatch.setattr(native.NativeBatch, "scenarios", staticmethod(
        lambda observations, seeds, workers: Batch(observations, seeds, workers)))
    pool = native.ScenarioPool(workers=4)
    first = pool(observation(1), [1, 2])
    assert pool(observation(3), [3, 4]) is first
    assert len(created) == 1 and len(first.replacements) == 1
    assert pool(observation(5), [5]) is not first
    assert first.closed
    pool.close()
    assert all(batch.closed for batch in created)


def test_batched_collection_preserves_hidden_slots_and_bootstraps_before_training():
    calls = []
    shared_model = object()

    class Policy:
        model = shared_model

        def __init__(self, seed):
            self.seed = seed
            self.memory = 0

        def reset(self):
            self.memory = 0

        @staticmethod
        def act_batch(policies, observations, *, deterministic=False):
            calls.append([policy.seed for policy in policies])
            for policy in policies:
                policy.memory += 1
            return [Decision(plan(), training={"memory": policy.memory}) for policy in policies]

        def act(self, *_args, **_kwargs):
            raise AssertionError("shared model should use joint inference")

        def value(self, following):
            return self.memory + following["tick"]

    class Engine:
        def reset(self, seeds):
            self.seeds, self.ticks = seeds, [0] * len(seeds)
            return [observation(seed) for seed in seeds]

        def step(self, plans, ticks):
            self.ticks = [tick + count for tick, count in zip(self.ticks, ticks)]
            return {"observations": [observation(seed, tick, terminal=index == 0 and tick >= 1)
                                      for index, (seed, tick) in enumerate(zip(self.seeds, self.ticks))]}

        def close(self):
            raise AssertionError("successful persistent engine remains owned by caller")

    engine = Engine()
    metrics, traces, returned = play_batch([Policy(1), Policy(2)], seeds=[1, 2], engine=engine,
                                          decision_ticks=1, max_ticks=2)
    assert returned is engine and calls == [[1, 2], [2]]
    assert [metric["bootstrap_value"] for metric in metrics] == [0.0, 4.0]
    assert traces[1][-1]["next_observation"]["tick"] == 2
    assert [entry["decision"].training["memory"] for entry in traces[1]] == [1, 2]


def test_parallel_checkpoint_rejects_other_owner_and_reset_generation(monkeypatch):
    class Batch:
        def __init__(self, seeds):
            self.seeds = seeds

        def checkpoint(self):
            return [1] * len(self.seeds)

        def reset(self, seeds):
            return [observation(seed) for seed in seeds]

        def restore(self, tokens):
            return [observation(seed) for seed in self.seeds]

        def close(self):
            pass

    monkeypatch.setattr(native, "NativeBatch", Batch)
    with native.ParallelBatch([1, 2], workers=2) as first, native.ParallelBatch([1, 2], workers=2) as second:
        checkpoint = first.checkpoint()
        assert len(first.restore(checkpoint)) == 2
        with pytest.raises(ValueError, match="another batch"):
            second.restore(checkpoint)
        first.reset([3, 4])
        with pytest.raises(ValueError, match="earlier reset"):
            first.restore(checkpoint)


def test_real_native_parallel_trajectory_and_checkpoint_isolation():
    # A missing binding remains an explicit optional dependency for pure Python
    # unit tests. Installed bindings must satisfy the full ownership contract.
    try:
        module = native.native_module()
    except RuntimeError as error:
        pytest.skip(str(error))
    from minimetro_agent.policies import HeuristicPolicy
    seeds = [42, 43, 44, 45]
    with native.NativeBatch(seeds) as serial, native.ParallelBatch(seeds, workers=4) as parallel:
        initial = serial.observe()
        assert parallel.observe() == initial
        policies = [HeuristicPolicy() for _ in seeds]
        for _ in range(8):
            plans = [policy.act(state).plan for policy, state in zip(policies, initial)]
            a, b = serial.step(plans, [12, 24, 36, 48]), parallel.step(plans, [12, 24, 36, 48])
            assert a == b
            initial = a["observations"]
        checkpoint = parallel.checkpoint()
        after = parallel.step([plan()] * 4, 24)
        parallel.restore(checkpoint)
        assert parallel.step([plan()] * 4, 24) == after
    first, second = module.SimBatch([7]), module.SimBatch([8])
    try:
        tokens = first.checkpoint()
        second.checkpoint()
        with pytest.raises(RuntimeError, match="unknown checkpoint"):
            second.restore(tokens)
        first.close()
        first.close()
        with pytest.raises(RuntimeError, match="closed"):
            first.observe()
    finally:
        first.close()
        second.close()


def test_real_public_scenario_reconstruction_reuses_and_invalidates_snapshots():
    try:
        native.native_module()
    except RuntimeError as error:
        pytest.skip(str(error))
    with native.NativeBatch([42]) as live:
        state = live.observe()[0]
    with native.NativeBatch.scenarios(state, [7, 8, 9], workers=2) as scenarios:
        before = scenarios.observe()
        checkpoint = scenarios.checkpoint()
        scenarios.step([plan()] * 3, 12)
        scenarios.replace_scenarios(state, [7, 8, 9])
        assert scenarios.observe() == before
        with pytest.raises(ValueError, match="earlier reset"):
            scenarios.restore(checkpoint)
