from contextlib import closing
from dataclasses import replace

import numpy as np
import pytest
import torch
from minimetro_agent.engine.native import native_module
from minimetro_agent.learning.london_search_pool import search_batch, search_workers
from minimetro_agent.policy.london_attention import frame
from minimetro_agent.policy.london_controls import LondonControlAttention
from minimetro_agent.policy.london_search import SearchConfig, public_search_rng, search_control


@pytest.mark.parametrize("self_play", [True, False])
@torch.inference_mode()
def test_parallel_search_keeps_parent_memory_and_replays_in_submission_order(self_play):
    torch.manual_seed(30)
    model = LondonControlAttention(16, 4, 1, True, self_play=self_play)
    config = SearchConfig(workers=4)
    with closing(native_module().SimBatch([23, 42, 73])) as source:
        cities = source.observe_objects(controls=True)
    cities[1].update(upgrade_offers=["Line", "Carriage"])
    cities[2].update(tick=7310, elapsed_seconds=7310 / 60)

    def request(i):
        history = model.new_history()
        return frame(cities[i], history), history, public_search_rng(457, i)

    params = dict(temperature=0.8, compact=True)
    rng = torch.get_rng_state()
    requests = [request(i) for i in range(len(cities))]
    with search_workers(model, config, len(cities)) as pool:
        assert pool is not None
        results = list(search_batch(model, requests, config, pool, **params))
    for i, result in enumerate(results):
        root, history, stream = request(i)
        expected = search_control(
            model, root, history, stream, replace(config, workers=1), **params
        )
        np.testing.assert_array_equal(result.actions, expected.actions)
        np.testing.assert_array_equal(result.tree.q, expected.tree.q)
        np.testing.assert_array_equal(result.tree.policy, expected.tree.policy)
        np.testing.assert_array_equal(result.tree.visits, expected.tree.visits)
        assert result.tree.selected == expected.tree.selected
        assert result.simulated_ticks == expected.simulated_ticks
        assert result.decisions == expected.decisions
        saved, owner, _ = requests[i]
        assert saved.legal.keys() == root.legal.keys()
        assert saved.rail_features == root.rail_features and saved.rail_features
        assert owner.pending is not None and owner.pending.hidden is not None
        np.testing.assert_array_equal(owner.pending.hidden, history.pending.hidden)
    assert torch.equal(torch.get_rng_state(), rng)


@torch.inference_mode()
def test_reused_workers_read_updated_critic_weights_before_the_next_collection():
    torch.manual_seed(79)
    actor = LondonControlAttention(16, 4, 1, True)
    config = SearchConfig(workers=4, simulations=16)
    with closing(native_module().SimBatch([37, 53])) as batch:
        cities = batch.observe_objects(controls=True)

    def collect(pool):
        requests = []
        for city in cities:
            history = actor.new_history()
            requests.append((frame(city, history), history, public_search_rng(740, 0)))
        return list(search_batch(actor, requests, config, pool, temperature=1, compact=True))

    with search_workers(actor, config, 2) as workers:
        first = collect(workers)
        actor.value[2].bias[0] += 2
        with search_workers(actor, config, 2, reuse=workers) as current:
            assert current is workers
            updated = collect(current)
    for old, result, expected in zip(first, updated, collect(None), strict=True):
        assert not np.array_equal(old.tree.q, result.tree.q)
        np.testing.assert_array_equal(expected.tree.q, result.tree.q)


def test_inference_uses_local_storage_and_refreshes_once_per_generation(monkeypatch):
    from minimetro_agent.learning import london_search_pool as pool

    snapshot = torch.nn.Linear(4, 2).requires_grad_(False).share_memory()
    monkeypatch.setattr(pool, "_snapshot", snapshot)
    monkeypatch.setattr(pool, "_actor", None)
    monkeypatch.setattr(pool, "_generation", -1)
    monkeypatch.setattr(pool, "evaluate_search", lambda model, *_: model.weight)
    first = pool._evaluate(None, None, 1)
    assert not first.is_shared()
    assert torch.equal(first, snapshot.weight)
    snapshot.weight.add_(1)
    assert pool._evaluate(None, None, 1) is first
    assert not torch.equal(first, snapshot.weight)
    refreshed = pool._evaluate(None, None, 2)
    assert refreshed is first
    assert torch.equal(refreshed, snapshot.weight)


def test_stdin_entry_point_keeps_search_in_process(monkeypatch):
    import sys

    main = sys.modules["__main__"]
    monkeypatch.setattr(main, "__spec__", None)
    monkeypatch.setattr(main, "__file__", "<stdin>", raising=False)
    actor = LondonControlAttention(16, 4, 1, True)
    with search_workers(actor, SearchConfig(workers=4), 2) as pool:
        assert pool is None


def test_even_batches_can_fill_four_processes_within_the_worker_budget():
    actor = LondonControlAttention(16, 4, 1, True)
    config = SearchConfig(workers=6)
    with search_workers(actor, config, 8) as pool:
        assert pool.processes == 4
    with search_workers(actor, config, 6) as pool:
        assert pool.processes == 3


def test_streaming_search_bounds_processes_by_workers_cities_and_policy_copies():
    actor = LondonControlAttention(16, 4, 1, True)
    for workers, games, expected in [(6, 8, 6), (6, 3, 3), (4, 8, 4), (32, 64, 6)]:
        with search_workers(actor, SearchConfig(workers=workers), games, streaming=True) as pool:
            assert pool.processes == expected


def test_active_cities_share_workers_without_changing_the_current_search_budget(monkeypatch):
    from concurrent.futures import Future
    from types import SimpleNamespace

    from minimetro_agent.learning import london_search_pool

    def submit(fn, root, config, generation):
        assert generation == 2
        result = Future()
        result.set_result(config)
        return result

    pool = SimpleNamespace(processes=3, executor=SimpleNamespace(submit=submit), generation=2)
    config = SearchConfig(workers=6, simulations=19, seconds=30, scale=2.5)
    monkeypatch.setattr(london_search_pool, "prepare_search", lambda *a, **kw: None)
    for games, workers in ((8, 2), (2, 3)):
        batch = [(None, None, None)] * games
        choices = search_batch(None, batch, config, pool, temperature=1, compact=False)
        assert list(choices) == [replace(config, workers=workers)] * games
