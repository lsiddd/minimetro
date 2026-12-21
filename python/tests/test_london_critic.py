import numpy as np
import torch
from minimetro_agent.engine.native import native_module
from minimetro_agent.policy.london_attention import frame
from minimetro_agent.policy.london_controls import LondonControlAttention
from minimetro_agent.policy.london_critic import PHYSICS_WIDTH


def test_training_entities_preserve_the_public_observation_and_follow_slot_order():
    batch = native_module().SimBatch([6501241, 6501242], 2, "London")
    try:
        public = batch.observe_objects(controls=True)
        rows = batch.training_entities()
        assert len(rows) == 2 and rows[0] != rows[1]
        assert public == batch.observe_objects(controls=True)
        for city, cells in zip(public, rows, strict=True):
            stations = np.asarray(cells)
            assert stations.shape[1] == 48 and np.isfinite(stations).all()
            assert stations[:, 0].sum() >= len(city["stations"])
            assert np.all(stations[:, 1] == 0)
        ids = [s["id"] for s in public[1]["stations"]]
        edit = {"actions": [dict(type="set_line", line=0, stops=ids[:2], closed=False)]}
        batch.step_active([1], [edit], [1], controls=True, events=True)
        first, second = batch.training_entities()
        assert first == rows[0]
        assert any(row[1] and row[24] for row in second)
        packed = batch.training_entities(packed=True)
        for data, expected in zip(packed, (first, second), strict=True):
            assert isinstance(data, bytes)
            view = np.frombuffer(data, np.float32).reshape(-1, PHYSICS_WIDTH)
            np.testing.assert_array_equal(view, np.asarray(expected, np.float32))
    finally:
        batch.close()


def test_critic_is_asymmetric_with_no_gradient_or_observation_path_to_policy():
    torch.manual_seed(720)
    actor = LondonControlAttention(16, 4, 1)
    batch = native_module().SimBatch([6501241], 1, "London")
    try:
        o = batch.observe_objects(controls=True)[0]
        physical = np.asarray(batch.training_entities()[0], np.float32)
    finally:
        batch.close()
    f = frame(o, actor.new_history())
    chosen, lp, baseline, _ = actor.decide([f], greedy=True, critic_state=[physical])
    physical[:, 31] = 1
    _, lp2, changed, _ = actor.decide([f], chosen, critic_state=[physical])
    assert torch.equal(lp, lp2) and not torch.equal(baseline, changed)
    changed.square().mean().backward()
    assert actor.critic.physical[0].weight.grad.norm() > 0
    assert all(
        p.grad is None
        for name, p in actor.named_parameters()
        if not name.startswith(("critic.", "value."))
    )
    actor.zero_grad(set_to_none=True)
    lp.sum().backward()
    assert all(p.grad is None for p in actor.critic.parameters())


def test_prefix_values_cannot_see_later_operands_and_active_log_probs_reconstruct_the_action():
    from minimetro_agent.policy.london_control_actions import Control

    torch.manual_seed(18)
    actor = LondonControlAttention(16, 4, 1)
    batch = native_module().SimBatch([6501241], 1, "London")
    try:
        f = frame(batch.observe_objects(controls=True)[0], actor.new_history())
    finally:
        batch.close()
    actions = [
        [Control.OPEN, 0, 0, 1, 0, 0],
        [Control.OPEN, 1, 0, 1, 0, 0],
        [Control.ADVANCE, 0, 0, 0, 0, 1],
    ]
    _, lp, prefixes, entropy, active = actor.decide([f] * 3, actions, return_tokens=True)
    _, joint, values, _ = actor.decide([f] * 3, actions)
    assert prefixes.shape == (3, 6, 2, 101)
    torch.testing.assert_close(joint, lp.sum(1))
    torch.testing.assert_close(values, prefixes[:, 0])
    torch.testing.assert_close(prefixes[0, :4], prefixes[1, :4])
    assert not torch.equal(prefixes[0, 4], prefixes[1, 4])
    assert active.tolist() == [[True, True, True, True, False, False]] * 2 + [
        [True, False, False, False, False, True]
    ]
    assert lp[~active].count_nonzero() == 0
    assert entropy[~active].count_nonzero() == 0
    assert (entropy <= 1.00001).all()


def test_control_rollout_matches_categorical_statistics_and_rng():
    torch.manual_seed(785)
    actor = LondonControlAttention(16, 4, 1)
    batch = native_module().SimBatch([6501241, 6501242], 1, "London")
    try:
        city, weekly = batch.observe_objects(controls=True)
    finally:
        batch.close()
    weekly["upgrade_offers"] = ["Line", "Carriage"]
    frames = [frame(o, actor.new_history()) for o in (city, weekly)]
    state = torch.get_rng_state()
    expected = actor.decide(frames, return_tokens=True, behavior_temperature=0.6)
    after = torch.get_rng_state()
    torch.set_rng_state(state)
    with torch.no_grad():
        actual = actor.decide(frames, return_tokens=True, behavior_temperature=0.6)
    assert torch.equal(after, torch.get_rng_state())
    for a, b in zip(actual, expected, strict=True):
        assert torch.equal(a, b)
