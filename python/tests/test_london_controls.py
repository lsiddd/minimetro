import copy

import numpy as np
import pytest
import torch
from minimetro_agent.engine.native import native_module
from minimetro_agent.policy.london_attention import (
    History,
    LondonAttention,
    frame,
    frozen_decisions,
)
from minimetro_agent.policy.london_control_actions import Control as C
from minimetro_agent.policy.london_control_actions import control_catalog, control_plan
from minimetro_agent.policy.london_controls import LondonControlAttention
from minimetro_agent.policy.london_editor import LondonEditorAttention


def initial():
    b = native_module().SimBatch([6501241], 1, "London")
    try:
        return b.observe_objects()[0]
    finally:
        b.close()


def action(kind, line=0, src=0, dst=0, train=0, aux=0):
    return [kind, line, src, dst, train, aux]


def contains(table, choice):
    return np.any(np.all(table == choice, axis=1))


def test_independent_controls_are_accepted_and_fleet_actions_keep_the_route():
    native = native_module()
    o = initial()
    o["stock"]["carriages"] = 2
    b = native.SimBatch.scenario_from_objects([o], [1], 1)
    try:
        o = b.observe_objects()[0]

        def step(a):
            nonlocal o
            assert contains(control_catalog(frame(o, History()), True), a)
            proposal = control_plan(o, a)
            assert len(proposal["actions"]) == 1
            r = b.step_active([0], [proposal], [100])
            assert r["outcomes"][0]["accepted"], r["outcomes"][0]
            o = r["observations"][0]
            return proposal["actions"][0]

        ids = [s["id"] for s in o["stations"]]
        assert step(action(C.OPEN, dst=1))["type"] == "set_line"
        assert len(o["trains"]) == 1 and o["stock"]["locomotives"] == 2
        step(action(C.EXTEND, src=1, dst=2))
        route = copy.deepcopy(o["lines"][0])
        assert route["stops"] == ids
        assert step(action(C.ALLOCATE, src=0, dst=1))["type"] == "deploy_train_at"
        assert o["lines"][0] == route and len(o["trains"]) == 2
        recipient, donor = o["trains"]
        assert step(action(C.ATTACH, train=1)) == {
            "type": "attach_carriage_to",
            "train": donor["id"],
        }
        assert [t["carriages"] for t in o["trains"]] == [0, 1]
        assert step(action(C.CARRIAGE, src=1, dst=0, aux=1)) == {
            "type": "move_carriage",
            "train": donor["id"],
            "target": recipient["id"],
            "index": 1,
        }
        # The donor must finish its current service before releasing the carriage.
        for _ in range(12):
            if o["trains"][0]["carriages"]:
                break
            step(action(C.ADVANCE))
        assert [t["carriages"] for t in o["trains"]] == [1, 0]
        step(action(C.ALLOCATE, src=1, dst=2))
        assert o["stock"]["locomotives"] == 0
        assert step(action(C.OPEN, line=1, src=0, dst=1))["type"] == "set_line"
        assert not any(t["line"] == 1 for t in o["trains"]) and o["lines"][1]["stops"] == ids[:2]
        assert step(action(C.RECALL)) == {"type": "recall_train", "line": 0}
        assert o["lines"][0] == route
    finally:
        b.close()


def test_internal_edits_include_the_closing_segment_and_preserve_nonparticipants():
    o = initial()
    ids = [s["id"] for s in o["stations"]]
    o["stations"].append(dict(o["stations"][0], id=41, x=50, y=80))
    o["lines"][0].update(stops=ids, closed=True)
    f = frame(o, History())
    table = control_catalog(f)
    assert not any(table[:, 0] == C.EXTEND)
    assert not any(table[:, 0] == C.CLOSE)
    last = action(C.INSERT, src=2, dst=3)
    assert contains(table, last)
    assert control_plan(o, last)["actions"] == [
        {"type": "set_line", "line": 0, "stops": ids + [41], "closed": True}
    ]
    assert control_plan(o, action(C.INSERT, src=0, dst=3))["actions"][0]["stops"] == [
        ids[0],
        41,
        *ids[1:],
    ]
    opened = control_plan(o, action(C.LOOP))["actions"][0]
    assert opened["stops"] == ids and opened["closed"] is False
    removed = control_plan(o, action(C.REMOVE, src=1))["actions"][0]
    assert removed["stops"] == [ids[0], ids[2]] and removed["closed"] is False
    assert control_plan(o, action(C.CLOSE))["actions"][0]["stops"] == []
    h = History()
    h.observe(0, control_plan(o, last), False)
    assert not contains(control_catalog(frame(o, h)), last)
    assert contains(control_catalog(frame(dict(o, tick=420), h)), last)


def test_action_probabilities_replay_exactly_for_small_city_and_weekly_offers():
    torch.manual_seed(717)
    base = LondonAttention(16, 4, 1)
    model = LondonControlAttention(16, 4, 1)
    model.transfer_parent(base.state_dict())
    o = initial()
    f = frame(o, History())
    for encoder, fields in zip(model.input.encoders, model.input.columns, strict=True):
        assert torch.equal(encoder[0].weight, base.input[0].weight[:, fields])
    assert torch.equal(model.family.weight[int(C.OPEN) - int(C.ADVANCE)], base.family.weight[1])
    assert model.edge_gate.count_nonzero() == 0
    options = control_catalog(f)
    # With no trains, the outcomes consist only of waiting and opening a directed line.
    assert len(options) == 21
    decisions, p, v, ent = model.decide([f] * len(options), np.array(options))
    assert decisions.tolist() == options.tolist()
    torch.testing.assert_close(p.exp().sum(), torch.tensor(1.0))
    (-p[1] + v.mean() - 0.001 * ent.mean()).backward()
    assert model.blocks[0].attention.in_proj_weight.grad.norm() > 0
    offer = copy.deepcopy(o)
    offer["upgrade_offers"] = ["Carriage", "Interchange"]
    weekly = frame(offer, History())
    u = np.random.default_rng(65).random((2, 6))
    for temp in (0, 0.31):
        combined = frozen_decisions(model, [weekly, f], u, temp)
        fast = frozen_decisions(model, [weekly, f], u, temp, actions_only=True)
        assert torch.equal(combined[0], fast[0])
        _, lp, value, _ = model.decide([weekly, f], combined[0])
        torch.testing.assert_close(lp, combined[1], atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(value, combined[2], atol=2e-6, rtol=2e-6)
        assert int(fast[0][0, 0]) == C.UPGRADE
        assert control_plan(offer, fast[0][0])["actions"][0]["type"] == "choose_upgrade"
    with pytest.raises(ValueError, match="unsupported stored operand"):
        model.decide([f], [action(C.ALLOCATE)])


def test_donor_receiver_and_carriage_index_are_distinct_trainable_operands():
    torch.manual_seed(384)
    o = initial()
    o["lines"][0].update(stops=[1, 2], closed=False)
    o["trains"] = [
        dict(
            id=89 + k,
            line=0,
            x=2,
            y=3,
            angle=0,
            carriages=c,
            passengers=[[]] + [["Circle"]] * c,
            shinkansen=False,
        )
        for k, c in enumerate((2, 1, 0))
    ]
    h = History()
    f = frame(o, h)
    model = LondonControlAttention(16, 4, 1)
    model.transfer_parent(LondonEditorAttention(16, 4, 1).state_dict())
    a = action(C.CARRIAGE, src=0, dst=2, aux=2)
    assert control_plan(o, a)["actions"] == [
        {"type": "move_carriage", "train": 89, "target": 91, "index": 2}
    ]
    assert control_plan(o, action(C.ALLOCATE, src=1, dst=0, train=3))["actions"] == [
        {"type": "move_train_to", "train": 91, "line": 0, "from": 1, "to": 2, "fraction": 1.0}
    ]
    for invalid in (
        action(C.CARRIAGE, src=0, dst=0, aux=1),
        action(C.CARRIAGE, src=1, dst=2, aux=2),
    ):
        assert not contains(control_catalog(f), invalid)
    acts, p, _, _ = model.decide([f], [a])
    assert acts[0].tolist() == a
    (-p).backward()
    assert model.carriage_query.weight.grad.norm() > 0
    with torch.no_grad():
        model.family.bias.fill_(-30.0)
        model.family.bias[int(C.CARRIAGE) - int(C.ADVANCE)] = 30.0
    u = np.random.default_rng(91).random((1, 6))
    full = frozen_decisions(model, [f], u, 0.5)[0]
    fast = frozen_decisions(model, [f], u, 0.5, actions_only=True)[0]
    assert torch.equal(fast, full)
    cmd = control_plan(o, fast[0])["actions"][0]
    assert cmd["type"] == "move_carriage" and cmd["train"] != cmd["target"] and cmd["index"] >= 1


def test_mask_matches_engine_for_every_directed_move_and_pending_transfer():
    edges = [(0, 1), (1, 0), (1, 2), (2, 1)]
    b = native_module().SimBatch([6501241] * len(edges), 1, "London")
    try:
        indices = list(range(len(edges)))
        plan = {"actions": [dict(type="set_line", line=0, stops=[1, 2, 3], closed=False)]}
        b.step_active(indices, [plan] * 4, [100] * 4)
        assert "service" not in b.observe_objects()[0]["trains"][0]
        o = b.observe_objects(controls=True)[0]
        t = o["trains"][0]["service"]
        assert t["transferable"] and t["speed"] > 0 and 0 < t["progress"] < 1
        table = control_catalog(frame(o, History()))
        moves = [action(C.ALLOCATE, src=x, dst=y, train=1) for x, y in edges]
        result = b.step_active(indices, [control_plan(o, a) for a in moves], [0] * 4, controls=True)
        legal = [contains(table, a) for a in moves]
        assert any(legal) and not all(legal)
        assert legal == [out["accepted"] for out in result["outcomes"]]
        pending = result["observations"][legal.index(True)]
        assert not pending["trains"][0]["service"]["transferable"]
        remaining = control_catalog(frame(pending, History()))
        assert not any(contains(remaining, m) for m in moves)
    finally:
        b.close()


def test_allocation_chooses_geometry_before_line_then_stock_or_train():
    o = initial()
    for line in o["lines"][:2]:
        line.update(stops=[1, 2, 3], closed=False)
    o["trains"] = [dict(id=31, line=1, x=2, y=1, angle=0, carriages=0, passengers=[[]])]
    f = frame(o, History())
    net = LondonControlAttention(16, 4, 1)
    order = []
    for i, head in enumerate(net.q):
        head.register_forward_hook(lambda *_, i=i: order.append(i))
    options = [action(C.ALLOCATE, src=0, dst=1, train=t) for t in (0, 1)]
    acts, p, _, _ = net.decide([f, f], options)
    assert order == [1, 2, 0, 3]
    assert acts.tolist() == options
    (-p[0]).backward()
    assert net.stock_query.weight.grad.norm() > 0
    assert [control_plan(o, row)["actions"][0]["type"] for row in acts] == [
        "deploy_train_at",
        "move_train_to",
    ]


def test_operational_tokens_preserve_slopes_while_paused_and_encode_the_leg():
    b = native_module().SimBatch([6501241], 1, "London")
    try:
        plan = {"actions": [dict(type="set_line", line=0, stops=[1, 2, 3], closed=True)]}
        o = b.step_active([0], [plan], [100], controls=True)["observations"][0]
        h = LondonControlAttention.new_history()
        f = frame(o, h)
        t = o["trains"][0]["service"]
        assert f.x[-1, 31] == pytest.approx(t["speed"] / 65)
        assert f.x[-1, 44] and f.x[-1, 6] and f.x[-1, 9]
        assert f.x[t["to"], 33] == pytest.approx(t["eta"] / 10)
        assert f.x[1:4, 32].all()
        o["tick"] += 30
        o["stations"][0].update(pressure=0.25, queue=["Circle", "Triangle"])
        changed = frame(o, h)
        assert changed.x[1, 31] == 0.5 and changed.x[1, 43] != changed.x[1, 44]
        np.testing.assert_equal(frame(o, h).x, changed.x)
    finally:
        b.close()


def test_clock_runs_each_edit_for_one_pulse_and_reserves_zero_for_offers():
    from minimetro_agent.policy.london_control_actions import control_ticks

    b = native_module().SimBatch([6501241], 1, "London")
    try:
        o = b.observe_objects(controls=True)[0]
        h = LondonControlAttention.new_history()
        for k, a in enumerate(
            (
                action(C.OPEN, dst=1),
                action(C.EXTEND, src=1, dst=2),
                action(C.LOOP),
                action(C.ALLOCATE, src=0, dst=1),
            )
        ):
            f = frame(o, h)
            assert f.edits_left == 1 and contains(control_catalog(f), a)
            cmd = control_plan(o, a)
            r = b.step_active([0], [cmd], [control_ticks(a)], controls=True, events=True)
            assert r["executed_ticks"] == [25] and r["outcomes"][0]["accepted"]
            h.observe(o["tick"], cmd, True)
            o = r["observations"][0]
        assert o["tick"] == 100
        f = frame(o, h)
        allowed = control_catalog(f)
        assert len(allowed) > 3
        allowed = allowed[allowed[:, 0] == C.ADVANCE]
        assert list(map(control_ticks, allowed)) == [25, 75, 200]
        assert control_ticks(action(C.UPGRADE)) == 0
        f = frame(o, h)
        f.edits_left = 0
        net = LondonControlAttention(16, 4, 1)
        _, lp, _, _ = net.decide([f] * 3, allowed.copy())
        torch.testing.assert_close(lp.exp().sum(), torch.tensor(1.0))
        (-lp[0]).backward()
        assert net.advance_head.weight.grad.norm() > 0
        cmd = control_plan(o, allowed[0])
        r = b.step_active([0], [cmd], [25], controls=True, events=True)
        after = r["observations"][0]
        assert after["tick"] == 125 and frame(after, h).edits_left == 1
        h.observe(after["tick"], control_plan(o, action(C.LOOP)), False)
        assert frame(after, h).edits_left == 0
        weekly = dict(after, upgrade_offers=["Carriage", "Line"])
        assert all(control_catalog(frame(weekly, h))[:, 0] == C.UPGRADE)
    finally:
        b.close()


def test_session_caps_both_edits_and_advances_at_episode_limit():
    from minimetro_agent.engine.native import NativeBatch
    from minimetro_agent.policy.london_session import LondonAttentionSession
    from minimetro_agent.runtime.collection import step_decisions

    model = LondonControlAttention(16, 4, 1)
    p = LondonAttentionSession(model)
    b = NativeBatch([6501241])
    try:
        o = b.observe(controls=True)
        for k in range(5):
            with torch.no_grad():
                model.family.bias.fill_(-40)
                model.family.bias[
                    int(C.OPEN if k == 0 else C.EXTEND if k == 1 else C.ADVANCE) - int(C.ADVANCE)
                ] = 40
            d = p.act(o[0])
            result = step_decisions(b, o, [d], [15], 65)
            n = result["observations"]
            elapsed = result["executed_ticks"][0]
            assert elapsed == 15
            if k == 2:
                assert "service" in n[0]["trains"][0]
            p.observe_transition(o[0], d, n[0], result["outcomes"][0], elapsed)
            o = n
    finally:
        b.close()


def test_fresh_config_uses_controls_and_legacy_spatial_weights_remain_loadable():
    from minimetro_agent.policy.loading import model_config
    from minimetro_agent.policy.london_session import LondonAttentionConfig

    net = LondonAttentionConfig(width=16, heads=4, depth=1).model()
    assert isinstance(net, LondonControlAttention) and net.legality
    old = model_config(dict(architecture_version=15, width=16, heads=4, depth=1)).model()
    assert type(old) is LondonAttention
    net.transfer_parent(old.state_dict())
    again = model_config({"architecture_version": 15, **net.config}).model()
    again.load_state_dict(net.state_dict())
    assert again.config == net.config


def test_control_metrics_separate_trunk_lifetime_from_two_stop_redraws():
    from minimetro_agent.learning.london_metrics import ControlMetrics, control_summary

    stats = ControlMetrics()

    def record(tick, kind="set_line", accepted=True, **fields):
        stats.record(
            dict(tick=tick, upgrade_offers=["Line", "Carriage"]),
            {"actions": [dict(type=kind, line=0, **fields)]},
            accepted,
            dict(tick=tick, terminal=False),
        )

    record(0, stops=[1, 2])
    record(195, stops=[1, 2, 3])
    record(195, "deploy_train_at")
    record(196, "move_train_to", accepted=False)
    record(200, "move_train_to")
    record(210, stops=[1, 2, 3, 4])
    record(230, "choose_upgrade", index=1)
    record(300, stops=[], accepted=False)
    record(3795, stops=[1, 2])
    result = control_summary([dict(controls=stats.report())])
    assert result["move_refusal_rate"] == 0.5
    assert result["weekly_choices"] == {"carriage": 1}
    assert result["median_trunk_seconds"] == 60
    assert result["median_two_stop_edit_seconds"] == 3.25


def test_ring_occupancy_uses_elapsed_game_time_and_continuous_line_identity():
    from minimetro_agent.learning.london_metrics import ControlMetrics, control_summary

    stats = ControlMetrics()

    def advance(start, end, loops, pairs):
        lines = [dict(index=i, closed=True, stops=[1, 2, 3]) for i in loops]
        lines.extend(dict(index=5 + i, closed=False, stops=[2, 3]) for i in range(pairs))
        stats.record(
            dict(tick=start, lines=lines),
            dict(actions=[dict(type="wait")]),
            True,
            dict(tick=end, terminal=end == 600),
        )

    advance(0, 60, [], 1)
    advance(60, 180, [0, 1], 1)
    advance(180, 180, [], 0)
    advance(180, 240, [1], 2)
    advance(240, 300, [0], 3)
    advance(300, 600, [], 0)
    summary = control_summary([dict(controls=stats.report())])
    assert summary["median_longest_ring_seconds"] == 3
    assert summary["ring_time_fraction"] == 0.4
    assert summary["ring_with_one_or_two_pairs_time_fraction"] == 0.3


def test_typed_control_inputs_preserve_padding_and_restore_original_checkpoint_format():
    from minimetro_agent.policy.loading import model_config

    old = LondonControlAttention(16, 4, 1, control_version=1)
    checkpoint = model_config({"architecture_version": 15, **old.config}).model()
    checkpoint.load_state_dict(old.state_dict())
    assert not checkpoint.new_history().graph
    actor = LondonControlAttention(16, 4, 1)
    actor.transfer_parent(old.state_dict())
    assert torch.equal(actor.family.weight, old.family.weight)
    raw = torch.zeros(1, 5, 52)
    raw[0, :4, :4] = torch.eye(4)
    embeddings = actor.input(raw)
    assert embeddings[0, 4].count_nonzero() == 0
    embeddings[0, :4, 0].sum().backward()
    assert all(m[0].bias.grad.norm() > 0 for m in actor.input.encoders)


def test_entity_memory_replays_shuffled_ppo_frames_and_resets_reused_lines():
    torch.manual_seed(724)
    actor = LondonControlAttention(16, 4, 1)
    history = actor.new_history()
    o = initial()
    rows, expected = [], []
    for i in range(12):
        if i == 3:
            o["stations"].reverse()
        f = frame(o, history)
        with torch.no_grad():
            expected.append(actor.encode([f])[0][0])
        rows.append(f)
        history.observe(o["tick"], {"actions": [{"type": "wait"}]}, i != 2)
        o = copy.deepcopy(o)
        if i % 2:
            o["tick"] += 25
    assert rows[3].memory[-1].feedback[0, -4] == 1
    assert len(rows[-1].memory) == 9
    assert not torch.equal(expected[0], expected[1])
    order = (11, 3, 0, 9)
    observed = actor.encode([rows[i] for i in order])[0]
    torch.testing.assert_close(
        observed, torch.stack([expected[i] for i in order]), atol=2e-6, rtol=2e-5
    )
    observed[:, 0, 0].sum().backward()
    assert actor.memory.cell.weight_hh.grad.norm() > 0
    history.observe(o["tick"], {"actions": [{"type": "set_line", "line": 0, "stops": []}]}, True)
    reset = frame(o, history)
    assert (2, 0, 1) in reset.memory[-1].rows and (2, 0, 1) not in reset.memory[-2].rows
    assert len(frame(o, actor.new_history()).memory) == 1


def test_warm_start_preserves_each_old_attention_head_and_both_halves_of_context():
    old = LondonControlAttention(16, 4, 1, control_version=1)
    actor = LondonControlAttention(32, 4, 2)
    actor.transfer_parent(old.state_dict())
    before = old.blocks[0].attention.in_proj_weight.view(3, 4, 4, 16)
    after = actor.blocks[0].attention.in_proj_weight.view(3, 4, 8, 32)
    assert torch.equal(before, after[:, :, :4, :16])
    assert torch.equal(
        old.ctx[0][0].weight.view(16, 2, 16), actor.ctx[0][0].weight.view(32, 2, 32)[:16, :, :16]
    )
    assert torch.equal(actor.value[2].weight[:, :16], old.value[2].weight)


@pytest.mark.parametrize("temperature", [0.3, 1.0, 1.7])
@torch.inference_mode()
def test_action_only_batches_preserve_operand_choices_and_unused_columns(temperature):
    torch.manual_seed(732)
    actor = LondonControlAttention(16, 4, 1, True)
    city = initial()
    weekly = dict(city, upgrade_offers=["Line", "Carriage"])
    waiting = frame(city, actor.new_history())
    waiting.edits_left = 0
    offer = frame(weekly, actor.new_history())
    free = frame(city, actor.new_history())
    for frames in ([offer, waiting, offer], [waiting, free, offer, free], [free, offer, free]):
        uniforms = np.random.default_rng(404).random((len(frames), 6))
        full = actor.decide(frames, uniforms=uniforms, temperature=temperature)[0]
        (fast,) = actor.decide(
            frames, uniforms=uniforms, temperature=temperature, actions_only=True
        )
        assert torch.equal(full, fast)


@pytest.mark.parametrize("lock", ["placement_pending", "passenger_service", "transfer"])
def test_move_mask_keeps_busy_train_in_service_and_stock_available(lock):
    from contextlib import closing

    with closing(native_module().SimBatch([6501241], 1, "London")) as batch:
        o = batch.step_active(
            [0],
            [{"actions": [dict(type="set_line", line=0, stops=[1, 2, 3], closed=False)]}],
            [100],
            controls=True,
        )["observations"][0]
    train = o["trains"][0]["service"]
    train.update(
        transferable=lock != "transfer",
        placement_pending=lock == "placement_pending",
        passenger_service=lock == "passenger_service",
    )
    rows = control_catalog(frame(o, LondonControlAttention.new_history()))
    assert any(r[0] == C.ALLOCATE and not r[4] for r in rows)
    assert not any(r[0] == C.ALLOCATE and r[4] or r[0] == C.RECALL for r in rows)
