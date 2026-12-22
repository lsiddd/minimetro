from contextlib import closing

import numpy as np
import pytest
import torch
from minimetro_agent.engine.native import native_module
from minimetro_agent.learning.london_crises import crisis_rollouts, crisis_seeds
from minimetro_agent.policy.london_attention import frame
from minimetro_agent.policy.london_controls import LondonControlAttention
from minimetro_agent.policy.london_search import SearchConfig, Transition, search_control
from test_train_london_crises import settings
from train_london_attention import update


@pytest.mark.parametrize("crisis", [False, True])
def test_search_learns_only_from_complete_self_play_and_rejects_private_crisis_ppo(crisis):
    torch.manual_seed(942)
    actor = LondonControlAttention(16, 4, 1, True)
    config = settings()
    config.search = True
    config.epochs = 2
    history = actor.new_history()
    extras = []
    with closing(native_module().SimBatch([347])) as batch:
        root = frame(batch.observe_objects(controls=True)[0], history)
        if crisis:
            seeds = crisis_seeds(347, 2, 0, 0, config.branches)
            extras.append(
                crisis_rollouts(actor, batch, 0, root, history, config, 6, seeds, compact=True)
            )
        result = search_control(
            actor,
            root,
            history,
            np.random.default_rng(14),
            SearchConfig(simulations=16),
            temperature=config.train_temperature,
        )
    result.transition = Transition(2, 25, 0.0, 0.0, True, True)
    eps = [[(root, result.action, result)]]
    opt = torch.optim.AdamW(actor.parameters(), lr=1e-4)
    if crisis:
        with pytest.raises(ValueError, match="without PPO"):
            update(actor, opt, eps, config, np.random.default_rng(24), extras)
        return
    stats = update(actor, opt, eps, config, np.random.default_rng(24), extras)
    assert stats["search_simulations"] == 16
    assert stats["full_fraction"] == 1 and stats["advance_coverage"] == 1
    assert 0 <= stats["advance_prior"] <= 1 and 0 <= stats["advance_target"] <= 1
    assert stats["search_roots"] == stats["main_samples"] == 1
    assert stats["search_policy_loss"] > 0 and stats["search_value_loss"] > 0
    assert stats["attention_weight_change"] > 0
    assert stats["branch_samples"] == 0
    assert stats["epochs"] == 2 and stats["approx_kl"] == []


def test_self_play_keeps_search_simulations_out_of_the_main_decision_budget(monkeypatch, capsys):
    from types import SimpleNamespace

    import train_london_attention
    from minimetro_agent.learning import london_collection
    from train_london_attention import play

    actor = LondonControlAttention(16, 4, 1, True)
    config = settings()
    config.branches = 0
    config.search = True
    config.search_simulations = 16
    config.search_seconds = 20
    config.policy_rng = 452
    config.interval = 25
    original = london_collection._Collection.steps

    def one_decision(pool, decide):
        assert pool.potentials and not pool.physics
        for active, payload, result, phi, after in original(pool, decide):
            for obs in result["observations"]:
                obs["terminal"] = True
            yield active, payload, result, phi, after
            return

    monkeypatch.setattr(london_collection._Collection, "steps", one_decision)
    clock = iter([0, 25, 61])
    monkeypatch.setattr(
        train_london_attention, "time", SimpleNamespace(monotonic=lambda: next(clock))
    )
    eps, rows = play(actor, [41112, 57910], config, True, compact=True, search_iteration=9)
    assert "simulations=32" in capsys.readouterr().out
    for ep, row in zip(eps, rows, strict=True):
        assert row["decisions"] == len(ep) == 1
        assert row["search"]["simulations"] == 16
        assert 0 < row["search"]["simulated_ticks"] <= 16 * 3 * 200
        _, action, result = ep[0]
        assert action == result.action.tolist()
        assert result.transition.terminal
        assert result.transition.elapsed == row["ticks"]
        assert result.transition.delivered == row["score"]
    opt = torch.optim.AdamW(actor.parameters(), lr=1e-4)
    stats = update(actor, opt, eps, config, np.random.default_rng(8))
    assert stats["main_samples"] == 2 and stats["search_simulations"] == 32


def test_out_of_order_search_preserves_trajectories_and_never_mixes_crisis_ppo(monkeypatch):
    from concurrent.futures import Future
    from contextlib import nullcontext
    from queue import LifoQueue
    from types import SimpleNamespace

    import train_london_attention as train
    from minimetro_agent.learning import london_collection
    from minimetro_agent.policy.london_search import evaluate_search

    torch.manual_seed(931)
    actor = LondonControlAttention(16, 4, 1, True)
    c = settings()
    c.search, c.search_simulations, c.search_seconds = True, 16, 20
    c.policy_rng, c.interval, c.branch_min_score = 452, 25, 0
    c.branches, c.branch_depth = 2, 2
    seeds = [41112, 57910, 41866]
    original = london_collection._Collection._step
    order = []

    def step(pool, group, active, plans, ticks):
        result, keep, phi, physics = original(pool, group, active, plans, ticks)
        order.extend(active)
        for i, obs in zip(active, result["observations"], strict=True):
            if order.count(i) == [2, 3, 1][i]:
                obs["terminal"] = True
                keep.remove(i)
        return result, keep, phi, physics

    monkeypatch.setattr(london_collection._Collection, "_step", step)
    monkeypatch.setattr(
        train, "crisis_week", lambda f, last, score: 6 if last is None else last + 1
    )

    def play():
        groups = []
        episodes, rows = train.play(
            actor, seeds, c, True, groups, compact=True, search_iteration=9, crisis_iteration=9
        )
        return episodes, rows, groups

    rng = torch.get_rng_state()
    expected, records, extras = play()
    order.clear()

    def submit(fn, root, config, generation):
        future = Future()
        future.set_result(evaluate_search(actor, root, config))
        return future

    # Deliver each round in reverse order, including newly submitted decisions.
    monkeypatch.setattr(london_collection, "SimpleQueue", LifoQueue)
    pool = SimpleNamespace(processes=2, executor=SimpleNamespace(submit=submit), generation=1)
    monkeypatch.setattr(train, "search_workers", lambda *a, **kw: nullcontext(pool))
    actual, rows, groups = play()
    assert order == [2, 1, 1, 1, 0, 0]
    assert rows == records
    assert torch.equal(torch.get_rng_state(), rng)
    for left, right in zip(actual, expected, strict=True):
        for (f, a, p), (g, b, q) in zip(left, right, strict=True):
            assert a == b and f.public == g.public
            assert p.transition == q.transition
            np.testing.assert_array_equal(f.memory[-1].hidden, g.memory[-1].hidden)
            np.testing.assert_array_equal(p.tree.policy, q.tree.policy)
            np.testing.assert_array_equal(p.tree.q, q.tree.q)
    assert groups == extras == []


def test_development_pairs_frozen_decoders_and_restores_search(monkeypatch):
    from types import SimpleNamespace

    import train_london_attention as train

    seeds = list(range(850001, 850007))
    config = SimpleNamespace(eval_temperature=0.0)
    model = SimpleNamespace(evaluation_search=SearchConfig())
    original = model.evaluation_search
    calls = []

    def play(net, cities, options, training, *, search_pool, live):
        assert net is model and not training and search_pool == "pool"
        assert cities == seeds
        calls.append((net.evaluation_search, options.eval_temperature))
        return None, [dict(seed=seed, score=len(calls)) for seed in cities]

    monkeypatch.setattr(train, "play", play)
    report = train.development(model, seeds, config, "pool", True)
    assert calls == [(None, 0.0), (None, 0.25), (original, 1.0)]
    assert report["greedy_mean"] == 1 and report["sampled_mean"] == 2
    assert report["mean"] == report["search_mean"] == 3
    assert model.evaluation_search is original and config.eval_temperature == 0
    assert [k for k in range(17) if train.development_due(k, 8, True)] == [0, 1, 3, 5, 10, 15, 16]

    def interrupted(*args, **kwargs):
        raise RuntimeError("interrupted")

    monkeypatch.setattr(train, "play", interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        train.development(model, seeds, config, "pool", True)
    assert model.evaluation_search is original


def test_fast_only_replay_does_not_report_auxiliary_signal_as_policy_gradient():
    from minimetro_agent.policy.london_search import evaluate_search, prepare_search

    actor = LondonControlAttention(16, 4, 1, True, self_play=True)
    config = settings()
    config.search = True
    history = actor.new_history()
    with closing(native_module().SimBatch([347])) as batch:
        f = frame(batch.observe_objects(controls=True)[0], history)
        root = prepare_search(
            actor, f, history, np.random.default_rng(4), True, temperature=1, compact=True
        )
        r = evaluate_search(actor, root, SearchConfig(workers=1))
    r.transition = Transition(2, 25, 0.0, 0.0, True, True)
    r.pressure_target = np.ones(f.ns, np.float32)
    opt = torch.optim.AdamW(actor.parameters(), lr=1e-4)
    from minimetro_agent.learning.london_replay import ReplayWindow

    stats = update(
        actor,
        opt,
        [[(f, r.action, r)]],
        config,
        np.random.default_rng(17),
        replay=ReplayWindow(max_bytes=1),
    )
    assert stats["replay_size"] == stats["replay_bytes"] == 0
    assert stats["attention_weight_change"] > 0 and stats["pressure_loss"] > 0
    assert stats["search_policy_loss"] == stats["policy_samples"] == 0
    assert stats["policy_gradient_qkv"] == []
