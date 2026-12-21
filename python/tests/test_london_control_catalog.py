import numpy as np
import pytest
import torch
from minimetro_agent.engine.native import native_module
from minimetro_agent.learning.london_returns import control_replay_frame
from minimetro_agent.policy.london_attention import History, frame
from minimetro_agent.policy.london_control_actions import Control as C
from minimetro_agent.policy.london_control_actions import control_catalogs, control_plan
from minimetro_agent.policy.london_controls import LondonControlAttention


@pytest.mark.parametrize("geometry", [False, True])
def test_route_table_keeps_command_order_and_filters_refusals_per_city(geometry):
    batch = native_module().SimBatch([6501241], 1, "London")
    try:
        city = batch.observe_objects()[0]
    finally:
        batch.close()
    ids = [s["id"] for s in city["stations"]]
    city["lines"][0]["stops"] = ids[:2]
    city["stock"]["tunnels"] = 10
    expected = [
        *((C.ADVANCE, 0, 0, 0, 0, i) for i in range(3)),
        (C.EXTEND, 0, 0, 2, 0, 0),
        (C.EXTEND, 0, 1, 2, 0, 0),
        (C.INSERT, 0, 0, 2, 0, 0),
        (C.CLOSE, 0, 0, 0, 0, 0),
        (C.ALLOCATE, 0, 0, 1, 0, 0),
        (C.ALLOCATE, 0, 1, 0, 0, 0),
        *(
            (C.OPEN, line, i, j, 0, 0)
            for line in (1, 2)
            for i in range(3)
            for j in range(3)
            if i != j
        ),
    ]
    refused = [expected[4], expected[7], expected[-2]]
    history = History()
    for action in refused:
        history.observe(city["tick"], control_plan(city, action), False)
    clean = frame(city, History())
    blocked = frame(city, history)
    first, table, again = control_catalogs([blocked, clean, blocked], geometry)
    assert first is again and not table.flags.writeable
    np.testing.assert_array_equal(table, expected)
    np.testing.assert_array_equal(first, [a for a in expected if a not in refused])


def test_compact_replay_preserves_masks_and_gradients_across_rollout_batches():
    torch.manual_seed(2319)
    actor = LondonControlAttention(16, 4, 1, legality=True)
    batch = native_module().SimBatch([6501241, 6501242, 6501243], 1, "London")
    try:
        city, fleet, weekly = batch.observe_objects(controls=True)
    finally:
        batch.close()
    weekly["upgrade_offers"] = ["Line", "Carriage"]
    fleet["trains"] = [
        dict(id=100 + j, line=0, x=2, y=3, angle=0, carriages=n, passengers=[[]] * (n + 1))
        for j, n in enumerate((7, 0))
    ]
    city["stations"].extend(dict(city["stations"][0], id=i, x=i * 5, y=120) for i in range(15, 30))
    full, compact, actions = [], [], []
    with torch.inference_mode():
        for obs, kind in [(fleet, C.CARRIAGE), (city, C.OPEN), (weekly, C.UPGRADE)]:
            actor.family.bias.fill_(-20)
            actor.family.bias[kind - C.ADVANCE] = 20
            full.append(frame(obs, actor.new_history()))
            saved = frame(obs, actor.new_history())
            choice, *_ = actor.decide([saved], greedy=True, return_tokens=True, compact=True)
            assert choice[0, 0] == kind
            assert ("london-controls", True) not in saved.legal
            compact.append(control_replay_frame(saved, choice[0].tolist()))
            assert "stations" not in compact[-1].public
            assert ("trains" in compact[-1].public) == (kind == C.CARRIAGE)
            actions.append(choice[0].tolist())
        actor.family.bias.zero_()

    expected = actor.decide(full, actions, return_tokens=True)
    actual = actor.decide(compact, actions, return_tokens=True)
    for left, right in zip(expected, actual, strict=True):
        assert torch.equal(left, right)

    def gradient(outputs):
        _, lp, _, entropy, _ = outputs
        return torch.autograd.grad(lp.sum() - entropy.mean(), actor.family.weight)[0]

    assert torch.equal(gradient(expected), gradient(actual))
    actions[1][0] = C.ADVANCE
    with pytest.raises(ValueError, match="sampled actions"):
        actor.decide(compact, actions, return_tokens=True)


def test_route_masks_share_geometry_but_track_tunnels_stations_and_occupied_rails(monkeypatch):
    from copy import deepcopy

    native = native_module()
    batch = native.SimBatch([883721])
    try:
        city = batch.observe_objects(controls=True)[0]
    finally:
        batch.close()
    city["lines"][0]["stops"] = [s["id"] for s in city["stations"][:2]]
    city["trains"] = [dict(id=72, line=0, x=21, y=39, angle=0, carriages=0, passengers=[[]])]
    counts = []
    original = native.public_line_choices

    def count(requests):
        counts.append(len(requests))
        return original(requests)

    monkeypatch.setattr(native, "public_line_choices", count)
    first, same = control_catalogs([frame(city, History()), frame(deepcopy(city), History())], True)
    np.testing.assert_array_equal(first, same)
    city["score"] += 2
    city["stations"][0]["pressure"] = 0.125
    control_catalogs([frame(city, History())], True)
    assert counts == [1]
    city["trains"][0]["x"] += 1
    control_catalogs([frame(city, History())], True)
    city["stock"]["tunnels"] += 1
    control_catalogs([frame(city, History())], True)
    city["stations"][1]["y"] -= 1
    control_catalogs([frame(city, History())], True)
    city["lines"][0]["stops"].reverse()
    control_catalogs([frame(city, History())], True)
    assert counts == [1] * 5
    city["lines"][0]["stops"].append(city["stations"][2]["id"])
    extended = control_catalogs([frame(city, History())], True)[0]
    city["trains"][0]["x"] += 1
    moved = control_catalogs([frame(city, History())], True)[0]
    np.testing.assert_array_equal(extended, moved)
    assert counts == [1] * 6


def test_forced_vehicle_choices_skip_the_train_head_and_retain_compact_support(monkeypatch):
    actor = LondonControlAttention(16, 4, 1, legality=True)
    batch = native_module().SimBatch([6501241], 1, "London")
    try:
        city = batch.observe_objects(controls=True)[0]
    finally:
        batch.close()
    f = frame(city, actor.new_history())
    monkeypatch.setattr(actor.vehicle, "forward", lambda _: pytest.fail("scored a forced train"))
    actions, logp, _ = actor.gumbel_candidates(f, 16, np.random.default_rng(5), compact=True)
    assert not actions[:, 4].any()
    (replayed,) = actor.decide([f] * len(actions), actions, logp_only=True)
    np.testing.assert_allclose(replayed.detach().numpy(), logp, atol=2e-6)


def test_sampled_route_families_expand_to_exact_ordered_support():
    from copy import deepcopy

    from minimetro_agent.policy.london_control_actions import expand_selected, sampled_catalogs

    batch = native_module().SimBatch([42], 1, "London")
    try:
        city = batch.observe_objects(controls=True)[0]
    finally:
        batch.close()
    city["stations"] = [
        dict(city["stations"][0], id=i + 1, x=x, y=y)
        for i, (x, y) in enumerate(
            [(-250, -140), (-250, 160), (20, 160), (240, 140), (250, -130), (100, -200)]
        )
    ]
    city["lines"][0].update(stops=[1, 2, 3, 4])
    city["lines"][1].update(stops=[2, 3])
    for tunnels in (0, 3, 0):
        city["stock"]["tunnels"] = tunnels
        frames = [frame(deepcopy(city), History()) for _ in range(2)]
        catalogs, pending = sampled_catalogs(frames)
        full = control_catalogs(frames, True)
        assert len(pending) == 2
        kinds = set(full[0][:, 0])
        assert set(catalogs[0][:, 0]) == kinds
        for kind in kinds:
            selected = [C(kind), C.ADVANCE]
            choices, advance = expand_selected(catalogs, pending, selected)
            expected = full[0][full[0][:, 0] == kind]
            assert set(choices[:, 2]) == set(expected[:, 2])
            for source in set(choices[:, 2]):
                table, again = expand_selected(catalogs, pending, selected, [int(source), 0])
                np.testing.assert_array_equal(table, expected[expected[:, 2] == source])
                np.testing.assert_array_equal(advance, again)


@torch.inference_mode()
def test_sampled_allocation_decodes_beyond_first_available_leg():
    from minimetro_agent.policy.london_control_actions import sampled_catalogs

    batch = native_module().SimBatch([42], 1, "London")
    try:
        city = batch.observe_objects(controls=True)[0]
    finally:
        batch.close()
    ids = [s["id"] for s in city["stations"]]
    city["lines"][0]["stops"] = ids[:2]
    city["lines"][1]["stops"] = ids[1:]
    actor = LondonControlAttention(16, 4, 1, legality=True).eval()
    for parameter in actor.parameters():
        parameter.zero_()
    actor.family.bias.fill_(-40)
    actor.family.bias[C.ALLOCATE - C.ADVANCE] = 40
    full, sampled = (frame(city, actor.new_history()) for _ in range(2))
    control_catalogs([full], True)
    catalogs, _ = sampled_catalogs([sampled])
    assert np.count_nonzero(catalogs[0][:, 0] == C.ALLOCATE) == 1
    uniforms = np.full((1, 6), 0.999999)
    (expected,) = actor.decide([full], uniforms=uniforms, actions_only=True)
    (actual,) = actor.decide([sampled], uniforms=uniforms, actions_only=True)
    assert expected[0, :3].tolist() == [C.ALLOCATE, 1, 2]
    assert torch.equal(actual, expected)
