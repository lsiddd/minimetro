from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from minimetro_agent.engine.native import native_module
from minimetro_agent.learning.london_crises import crisis_rollouts, crisis_seeds
from minimetro_agent.policy.london_attention import frame
from minimetro_agent.policy.london_controls import LondonControlAttention
from train_london_attention import update


def settings():
    return SimpleNamespace(
        workers=2,
        branches=8,
        branch_depth=9,
        branch_policy_share=0.25,
        train_temperature=0.9,
        shaping=1.0,
        scale=5.0,
        lam=0.95,
        iterations=2,
        epochs=1,
        clip=0.18,
        entropy=0.012,
        mini=16,
    )


@pytest.mark.parametrize("compact", [True, False])
def test_forked_control_tokens_replay_with_independent_histories_and_update_ppo(compact):
    torch.manual_seed(155)
    net = LondonControlAttention(16, 4, 1, legality=True)
    c = settings()
    history = net.new_history()
    with closing(native_module().SimBatch([4_051_351], 1)) as batch:
        obs = batch.observe_objects(controls=True)[0]
        first = frame(obs, history)
        net.remember_prefix(first)
        edit = dict(
            actions=[
                dict(
                    type="set_line", line=0, stops=[s["id"] for s in obs["stations"]], closed=False
                )
            ]
        )
        step = batch.step_active([0], [edit], [25], controls=True, events=True)
        assert step["outcomes"][0]["accepted"]
        history.observe(obs["tick"], edit, True)
        root = frame(step["observations"][0], history)
        rng = torch.get_rng_state()
        future = crisis_seeds(4_051_351, 2, 0, root.public["tick"], c.branches)
        group = crisis_rollouts(net, batch, 0, root, history, c, 6, future, compact=compact)
        assert batch.observe_objects(controls=True) == [root.public]
        assert torch.equal(torch.get_rng_state(), rng)
        assert history.pending is root.memory[-1] and history.pending.hidden is None
        assert len(history.memory) == 1 and history.edits == 1
        assert group.decisions == 8 * c.branch_depth
    assert len(group.roots) == 8 and np.isfinite(group.returns).all()
    for f, _, _ in group.roots:
        assert f.edits_left == 1
        np.testing.assert_array_equal(f.x, root.x)
        assert f.memory[0] is history.memory[0]
        assert f.memory[-1].hidden is not None
    assert len({id(f.memory[-1]) for f, _, _ in group.roots}) == 8
    episode = [(*group.roots[0], group.values[0], np.ones(2), np.zeros(2), 0)]
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
    stats = update(net, opt, [episode], c, np.random.default_rng(42), [group])
    assert stats["main_samples"] == 1 and stats["branch_samples"] == 8
    assert stats["crisis_roots"] == 1 and stats["branch_decisions"] == 72
    assert stats["branch_pg_share"] == 0.25
    assert abs(stats["approx_kl"][0]) < 1e-6
    assert stats["attention_weight_change"] > 0
    assert net.critic.state[0].weight.grad.norm() > 0


def test_collecting_crises_preserves_the_sampled_parent_game(monkeypatch):
    import train_london_attention as train

    c = settings()
    c.interval, c.branch_depth, c.branch_min_score = 25, 3, 0
    torch.manual_seed(4411)
    net = LondonControlAttention(16, 4, 1, legality=True)
    rng = torch.get_rng_state()
    extras = []
    monkeypatch.setattr(train, "crisis_week", lambda f, last, score: 6 if last is None else None)
    episodes, expected = train.play(net, [4_051_345], c, True, extras, compact=True)
    assert not extras
    after = torch.get_rng_state()
    torch.set_rng_state(rng)
    replay, records = train.play(
        net, [4_051_345], c, True, extras, compact=True, crisis_iteration=2
    )
    assert len(extras) == 1 and len(extras[0].roots) == 8
    assert torch.equal(torch.get_rng_state(), after)
    assert records == expected
    assert [x[1] for x in replay[0]] == [x[1] for x in episodes[0]]
