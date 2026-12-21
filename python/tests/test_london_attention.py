import copy

import torch
from minimetro_agent.engine.native import native_module
from minimetro_agent.policy.london_attention import (
    STOCK,
    UPGRADE,
    History,
    LondonAttention,
    frame,
    to_plan,
)


def observation():
    env = native_module().SimBatch([42], 1, "London")
    try:
        return env.observe_objects()[0]
    finally:
        env.close()


def test_public_entity_numbers_and_order_do_not_supply_neural_features():
    torch.manual_seed(4)
    m = LondonAttention(32, 4, 2)
    o = observation()
    a = [STOCK, 1, 0, 2, 0, 0]
    f = frame(o, History())
    other = copy.deepcopy(o)
    other["stations"].reverse()
    for s in other["stations"]:
        s["id"] += 98223
    other["revision"] += 12
    other["score"] = 1423
    g = frame(other, History())
    b = [STOCK, 1, 2, 0, 0, 0]
    _, p, v, _ = m.decide([f], [a])
    _, q, w, _ = m.decide([g], [b])
    torch.testing.assert_close(p, q)
    torch.testing.assert_close(v, w)


def test_actor_loss_reaches_query_key_and_value_projections_in_every_block():
    torch.manual_seed(6)
    m = LondonAttention(32, 4, 2)
    o = observation()
    o["stations"][0]["queue"] = ["Circle", "Circle", "Triangle"]
    f = frame(o, History())
    a = [STOCK, 0, 0, 1, 0, 0]
    _, lp, _, _ = m.decide([f], [a])
    (-lp.sum()).backward()
    for b in m.blocks:
        g = b.attention.in_proj_weight.grad
        assert all(p.isfinite().all() and p.norm() > 0 for p in g.chunk(3))
    plan = to_plan(o, a)
    assert plan["actions"][1]["to"] == o["stations"][0]["id"]
    assert (
        plan["actions"][1]["from"] == o["stations"][1]["id"]
        and plan["actions"][1]["fraction"] == 1.0
    )


def test_weekly_choices_and_padding_preserve_episode_probabilities():
    torch.manual_seed(3)
    m = LondonAttention(32, 4, 1)
    o = observation()
    o["upgrade_offers"] = ["Carriage", "Interchange"]
    f = frame(o, History())
    big = copy.deepcopy(o)
    s = copy.deepcopy(big["stations"][0])
    s["id"] += 1000
    big["stations"].append(s)
    g = frame(big, History())
    a = [UPGRADE, 0, 0, 0, 0, 3]
    _, p, v, _ = m.decide([f], [a])
    _, pp, vv, _ = m.decide([f, g], [a, a])
    torch.testing.assert_close(pp[:1], p)
    torch.testing.assert_close(vv[:1], v)
    assert to_plan(o, a) == {"actions": [{"type": "choose_upgrade", "index": 1}]}


def test_rejection_excludes_only_the_matching_trip_and_expires():
    from minimetro_agent.policy.london_attention import legal_destinations

    o = observation()
    h = History()
    a = [STOCK, 0, 0, 1, 0, 0]
    f = frame(o, h)
    assert legal_destinations(f, *a[:3])[0][1]
    h.observe(o["tick"], to_plan(o, a), False)
    assert not legal_destinations(frame(o, h), *a[:3])[0][1]
    later = dict(o, tick=o["tick"] + 420)
    assert legal_destinations(frame(later, h), *a[:3])[0][1]


def test_deployment_and_training_actor_agree_after_a_real_feedback_sequence(tmp_path):
    from minimetro_agent.policy.loading import CHECKPOINT_SCHEMA, load_policy, model_payload

    torch.manual_seed(17)
    m = LondonAttention(32, 4, 2, True)
    h = History()
    path = tmp_path / "policy.pt"
    torch.save(
        dict(
            schema_version=CHECKPOINT_SCHEMA,
            **model_payload(m),
            train_config={"city": "London", "decision_ticks": 100},
        ),
        path,
    )
    live, _ = load_policy(path)
    collector, _ = load_policy(path)
    b = native_module().SimBatch([42], 1, "London")
    try:
        o = b.observe_objects()[0]
        for _ in range(32):
            a = m.decide([frame(o, h)], greedy=True)[0][0]
            p = to_plan(o, a)
            assert p == live.act(o).plan
            choice = collector.act(o)
            assert choice.plan == p
            r = b.step_active([0], [p], [100])
            n = r["observations"][0]
            ok = r["outcomes"][0]["accepted"]
            h.observe(o["tick"], p, ok)
            live.confirm_previous(n, p, "accepted" if ok else "rejected")
            collector.observe_transition(o, choice, n, r["outcomes"][0], r["executed_ticks"][0])
            assert live.history == collector.history == h
            o = n
    finally:
        b.close()


def test_training_branches_restore_city_history_and_random_stream():
    from types import SimpleNamespace

    from minimetro_agent.learning.london_branches import branch_advantages

    m = LondonAttention(32, 4, 1, True)
    b = native_module().SimBatch([6012345], 1, "London")
    try:
        o = b.observe_objects()
        history = [History()]
        f = [frame(o[0], history[0])]
        state = torch.random.get_rng_state().clone()
        c = SimpleNamespace(
            branches=3, branch_depth=2, interval=100, gamma=0.988, scale=5.0, shaping=1.0
        )
        out = branch_advantages(m, b, [0], o, history, f, c, 314159)
        assert len(out) == 3 and abs(sum(x[3] for x in out)) < 1e-6
        assert b.observe_objects() == o and history == [History()]
        assert torch.equal(torch.random.get_rng_state(), state)
    finally:
        b.close()


def test_public_evaluation_is_independent_of_other_batch_slots_and_restores_train_mode():
    import numpy as np
    from minimetro_agent.policy.london_attention import frozen_decisions

    o = observation()
    big = copy.deepcopy(o)
    other = copy.deepcopy(o["stations"][0])
    other["id"] += 100
    big["stations"].append(other)
    f, g = (frame(a, History()) for a in (o, big))
    for net in (LondonAttention(32, 4, 1), LondonAttention(32, 4, 1, True)):
        net.train()
        shapes = []
        hook = net.input.register_forward_pre_hook(
            lambda mod, args: shapes.append((mod.training, args[0].shape[0]))
        )
        u = np.random.default_rng(14).random((2, 6))
        both = frozen_decisions(net, [g, f], u, 0.3)
        one = frozen_decisions(net, [f], u[1:], 0.3)
        hook.remove()
        assert all(not training and size == 1 for training, size in shapes) and net.training
        for full, single in zip(both, one):
            assert torch.equal(full[1:], single)


def test_calibrated_policy_reuses_its_random_draw_after_discard(tmp_path):
    from minimetro_agent.policy.loading import (
        CHECKPOINT_SCHEMA,
        export_policy,
        load_policy,
        model_payload,
    )

    m = LondonAttention(32, 4, 1)
    src = tmp_path / "in.pt"
    dst = tmp_path / "out.pt"
    torch.save(
        dict(
            schema_version=CHECKPOINT_SCHEMA,
            **model_payload(m),
            train_config={"decision_ticks": 100},
            evaluation_policy={"temperature": 0.3, "rng": 362983},
        ),
        src,
    )
    export_policy(src, dst)
    a, _ = load_policy(src)
    b, _ = load_policy(dst)
    o = observation()
    assert a.temperature == b.temperature == 0.3
    first = a.act(o)
    assert b.act(o).plan == first.plan
    a.confirm_previous(o, first.plan, "discarded")
    assert a.act(o).plan == first.plan
    assert (a.uniforms == b.uniforms).all()
    a.confirm_previous(o, first.plan, "accepted")
    assert (a.uniforms != b.uniforms).any()


def test_uniform_operand_reuses_policy_probabilities_without_changing_temperature_or_entropy():
    import numpy as np
    from minimetro_agent.policy.london_attention import sample_operand, select_operand
    from torch.distributions import Categorical

    torch.manual_seed(917)
    masked = torch.randn(16, 13)
    masked[:3, 1:] = -1e9
    masked[4:10, :5] = -1e9
    uniforms = np.random.default_rng(76).random((16, 6))
    uniforms[4, 2], uniforms[5, 2] = 0.0, np.nextafter(1.0, 0.0)
    dist = Categorical(logits=masked)
    state = torch.get_rng_state()
    for temp in (0.3, 1.0, 2.0):
        choice, logp, entropy = sample_operand(masked, uniforms, 2, temp)
        assert torch.equal(choice, select_operand(dist, False, uniforms, 2, temp))
        assert torch.equal(logp, dist.log_prob(choice))
        assert torch.equal(entropy, dist.entropy())
    assert torch.equal(torch.get_rng_state(), state)
