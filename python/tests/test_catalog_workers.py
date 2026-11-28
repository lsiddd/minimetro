"""Parallel catalog preparation preserves frozen-policy rollouts and ownership."""
import threading
from copy import deepcopy

import pytest
import torch
from minimetro_agent.contracts import RULES_VERSION
from minimetro_agent.policy.loading import ModelConfig, NeuralPolicy, build_model
from minimetro_agent.runtime.collection import play_batch
from minimetro_agent.runtime.training import TrainConfig


def visible(seed, tick=0):
    return {"schema_version": 2, "rules_version": RULES_VERSION, "map": "London", "mode": "Normal", "tick": tick,
            "elapsed_seconds": tick / 60, "score": seed, "terminal": bool(tick),
            "revision": tick, "upgrade_offers": [],
            "stations": [{"id": 1, "x": 0, "y": 0, "shape": "Circle", "queue": [], "pressure": 0.0, "interchange": False},
                         {"id": 2, "x": 100, "y": 100, "shape": "Square", "queue": [], "pressure": 0.0, "interchange": False}],
            "lines": [{"index": 0, "stops": [1, 2], "closed": False}], "trains": [],
            "stock": {"locomotives": 2, "carriages": 0, "interchanges": 0, "tunnels": 3, "unlocked_lines": 1}}


class Engine:
    def __init__(self):
        self.closed = False

    def reset(self, seeds):
        self.seeds = seeds
        return [visible(seed) for seed in seeds]

    def step(self, plans, ticks):
        return {"observations": [visible(seed, tick) for seed, tick in zip(self.seeds, ticks)],
                "outcomes": [{"accepted": True} for _ in plans]}

    def close(self):
        self.closed = True


def policies():
    torch.set_num_threads(1)
    torch.manual_seed(71)
    model = build_model(ModelConfig(width=16, graph_layers=1, architecture_version=7)).eval()
    return [NeuralPolicy(model, seed=seed, exploration=.2) for seed in (71, 72, 73, 74)]


def test_parallel_catalogs_preserve_decisions_likelihoods_rng_and_input_order(monkeypatch):
    serial, parallel = policies(), policies()
    _, reference, _ = play_batch(serial, seeds=[1, 2, 3, 4], engine=Engine(), max_ticks=60)
    barrier = threading.Barrier(len(parallel))
    threads = set()
    original = NeuralPolicy.available_candidates

    def candidates(policy, observation):
        before = deepcopy(observation)
        barrier.wait(timeout=3)
        threads.add(threading.get_ident())
        result = original(policy, observation)
        assert observation == before
        return result

    monkeypatch.setattr(NeuralPolicy, "available_candidates", candidates)
    _, observed, engine = play_batch(parallel, seeds=[1, 2, 3, 4], engine=Engine(),
                                     max_ticks=60, catalog_workers=4)
    assert len(threads) == 4 and not engine.closed
    for expected, actual, serial_policy, parallel_policy in zip(reference, observed, serial, parallel):
        a, b = expected[0]["decision"], actual[0]["decision"]
        assert a.plan == b.plan and a.diagnostics == b.diagnostics
        for key in ("catalog", "action_index", "context", "exploration", "log_probability", "value"):
            assert a.training[key] == b.training[key]
        torch.testing.assert_close(a.training["hidden"], b.training["hidden"], rtol=0, atol=0)
        assert serial_policy.rng.bit_generator.state == parallel_policy.rng.bit_generator.state
        assert parallel_policy.candidate_executor is None


@pytest.mark.parametrize("borrowed", [True, False])
def test_catalog_failure_drains_siblings_and_closes_only_owned_engines(monkeypatch, borrowed):
    selected = policies()
    barrier = threading.Barrier(len(selected))
    finished = set()
    engine = Engine()
    original = NeuralPolicy.available_candidates

    def open_engine(seeds, **options):
        initial = engine.reset(seeds)
        engine.observe = lambda: initial
        return engine

    monkeypatch.setattr("minimetro_agent.engine.native.ParallelBatch", open_engine)

    def candidates(policy, observation):
        barrier.wait(timeout=3)
        try:
            if observation["score"] == 1:
                raise RuntimeError("catalog failed")
            return original(policy, observation)
        finally:
            finished.add(observation["score"])

    monkeypatch.setattr(NeuralPolicy, "available_candidates", candidates)
    with pytest.raises(RuntimeError, match="catalog failed"):
        play_batch(selected, seeds=[1, 2, 3, 4], engine=engine if borrowed else None, catalog_workers=4)
    assert finished == {1, 2, 3, 4}
    assert engine.closed == (not borrowed)
    assert all(policy.candidate_executor is None for policy in selected)


def test_catalog_worker_budget_must_be_positive():
    with pytest.raises(ValueError, match="invalid integer"):
        TrainConfig(catalog_workers=0)
    with pytest.raises(ValueError, match="catalog worker"):
        play_batch([object()], seeds=[1], engine=Engine(), catalog_workers=0)


def test_policy_fork_does_not_inherit_a_collector_executor():
    policy = policies()[0]
    policy.candidate_executor = object()
    assert policy.fork().candidate_executor is None
