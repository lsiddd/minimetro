from contextlib import closing

import numpy as np
import pytest
import torch
from minimetro_agent.engine.native import native_module
from minimetro_agent.learning.london_crises import crisis_rollouts, crisis_seeds
from minimetro_agent.policy.london_attention import frame
from minimetro_agent.policy.london_controls import LondonControlAttention
from minimetro_agent.policy.london_search import SearchConfig, search_control
from test_train_london_crises import settings
from train_london_attention import update


@pytest.mark.parametrize("crisis", [False, True])
def test_search_imitation_and_private_crisis_ppo_use_separate_samples(crisis):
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
    eps = [[(root, result.action, result)]]
    opt = torch.optim.AdamW(actor.parameters(), lr=1e-4)
    stats = update(actor, opt, eps, config, np.random.default_rng(24), extras)
    assert stats["search_simulations"] == 16
    assert stats["search_roots"] == stats["main_samples"] == 1
    assert stats["search_policy_loss"] > 0 and stats["search_value_loss"] > 0
    assert stats["attention_weight_change"] > 0
    assert stats["branch_samples"] == (8 if crisis else 0)
    assert stats["epochs"] == 2
    if crisis:
        assert stats["approx_kl"][0] == pytest.approx(0, abs=1e-6)
        assert stats["branch_pg_share"] == 0.25
    else:
        assert stats["approx_kl"] == []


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
        assert not pool.potentials and not pool.physics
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
        assert row["search"]["simulated_ticks"] == 16 * 20 * 60
        _, action, result = ep[0]
        assert action == result.action.tolist()
    opt = torch.optim.AdamW(actor.parameters(), lr=1e-4)
    stats = update(actor, opt, eps, config, np.random.default_rng(8))
    assert stats["main_samples"] == 2 and stats["search_simulations"] == 32
