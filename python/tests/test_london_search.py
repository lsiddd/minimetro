from contextlib import closing

import numpy as np
import pytest
import torch
from minimetro_agent.contracts import plan
from minimetro_agent.engine.native import native_module
from minimetro_agent.policy.london_attention import frame
from minimetro_agent.policy.london_control_actions import control_catalog
from minimetro_agent.policy.london_controls import LondonControlAttention
from minimetro_agent.policy.london_search import SearchConfig, search_control


def test_public_search_is_reproducible_without_the_parent_or_its_random_stream():
    torch.manual_seed(202)
    actor = LondonControlAttention(16, 4, 1, True).eval()
    with closing(native_module().SimBatch([2])) as batch:
        public = batch.observe_objects(controls=True)[0]
    rng = torch.get_rng_state()
    results = []
    for workers in (1, 4):
        h = actor.new_history()
        f = frame(dict(public, seed=workers, hidden=[workers]), h)
        result = search_control(
            actor, f, h, np.random.default_rng(78), SearchConfig(workers=workers)
        )
        assert not h.memory and h.pending is f.memory[-1] and h.pending.hidden is not None
        assert h.previous_action is None and h.edits == 0
        assert 0 < result.simulated_ticks <= 32 * 5 * 60
        assert result.decisions <= 32 * 3
        assert result.tree.visits.sum() == 32 and len(result.actions) == 16
        assert tuple(result.action) in set(map(tuple, control_catalog(f, True)))
        np.testing.assert_allclose(result.tree.value, result.tree.policy @ result.tree.q)
        results.append(result)
    a, b = results
    np.testing.assert_array_equal(a.action, b.action)
    np.testing.assert_array_equal(a.tree.q, b.tree.q)
    assert torch.equal(torch.get_rng_state(), rng)


def test_public_search_services_weekly_offers_during_the_rollout():
    actor = LondonControlAttention(16, 4, 1, True)
    with closing(native_module().SimBatch([1])) as batch:
        public = batch.observe_objects(controls=True)[0]
    public.update(tick=8399, elapsed_seconds=8399 / 60)
    h = actor.new_history()
    result = search_control(
        actor, frame(public, h), h, np.random.default_rng(11), SearchConfig(simulations=16)
    )
    assert 16 * 25 <= result.simulated_ticks <= 16 * 201
    assert result.decisions == 16 * 3


@pytest.mark.parametrize(
    "settings",
    [
        dict(simulations=15),
        dict(simulations=33),
        dict(seconds=0),
        dict(depth=0),
        dict(seconds=41),
        dict(workers=0),
        dict(scale=0),
        dict(shaping=float("nan")),
    ],
)
def test_search_limits(settings):
    with pytest.raises(ValueError):
        SearchConfig(**settings)


def test_interior_nodes_require_matching_public_traffic_and_command_feedback():
    from minimetro_agent.policy.london_search import _Edge

    edge = _Edge()
    snapshot = {"revision": 7, "stations": [{"queue": ["Circle"]}]}
    node = edge.child(False, snapshot)
    assert edge.child(False, {"revision": 7, "stations": [{"queue": ["Circle"]}]}) is node
    assert edge.child(True, snapshot) is not node
    assert edge.child(False, {"revision": 7, "stations": [{"queue": []}]}) is not node


def test_revisiting_public_features_preserves_local_memory_and_sensor_history():
    from minimetro_agent.policy.london_control_state import ControlHistory
    from minimetro_agent.policy.london_search import _Edge

    with closing(native_module().SimBatch([47])) as batch:
        public = batch.observe_objects(controls=True)[0]
    left, right = ControlHistory(), ControlHistory()
    for value, history in enumerate((left, right)):
        initial = frame(public, history)
        history.pending.hidden = np.full((len(initial.x), 16), value, np.float32)
        history.observe(0, {"actions": [{"type": "wait"}]}, True)
    later = dict(public, tick=25)
    expected = right.fork()
    reference = frame(later, expected)
    node = _Edge().child(False, later)
    first = node.read(later, left)
    left.pending.hidden = np.ones_like(first.memory[-2].hidden)
    left.current.clear()
    second = node.read(later, right)
    assert second.x is first.x
    np.testing.assert_array_equal(second.x, reference.x)
    assert right.current == expected.current and right.previous == expected.previous
    assert right.current_tick == 25 and right.previous_tick == 0
    assert second.memory[-1] is right.pending and right.pending.hidden is None
    assert second.memory[-2].hidden.all() and not first.memory[-2].hidden.any()


def test_one_visit_per_candidate_evaluates_only_the_leaf_critic():
    actor = LondonControlAttention(16, 4, 1, True)
    with closing(native_module().SimBatch([47])) as batch:
        public = batch.observe_objects(controls=True)[0]
    history = actor.new_history()
    sizes = []
    handle = actor.critic.register_forward_hook(lambda _, args, output: sizes.append(len(output)))
    try:
        search_control(
            actor,
            frame(public, history),
            history,
            np.random.default_rng(61),
            SearchConfig(simulations=16),
        )
    finally:
        handle.remove()
    assert sizes == [1, 16]


@pytest.mark.parametrize("competing", [False, True])
def test_interior_priors_are_needed_only_when_proposals_compete(monkeypatch, competing):
    from minimetro_agent.policy.london_control_actions import Control
    from minimetro_agent.policy.london_search import SearchRoot, evaluate_search

    actor = LondonControlAttention(16, 4, 1, True)
    with closing(native_module().SimBatch([47])) as batch:
        public = batch.observe_objects(controls=True)[0]
    root = SearchRoot(
        public,
        actor.new_history(),
        np.array([[Control.OPEN, 0, 0, 1, 0, 0]]),
        np.zeros(1),
        np.zeros(1),
        np.random.default_rng(6),
        1.0,
    )

    def propose(frames, **kwargs):
        assert kwargs["actions_only"]
        actions = torch.zeros(len(frames), 6, dtype=torch.long)
        actions[:, 0] = Control.ADVANCE
        if competing and frames[0].public["tick"] == 25:
            actions[-1, 5] = 1
        return (actions,)

    monkeypatch.setattr(actor, "decide", propose)
    sizes = []
    actor.critic.register_forward_hook(lambda _, args, output: sizes.append(len(output)))
    evaluate_search(actor, root, SearchConfig(simulations=16, workers=1))
    assert sizes == ([16, 16] if competing else [16])


def test_search_step_returns_shaping_for_all_slots_including_inactive_partitions():
    with closing(native_module().SimBatch([7, 19, 31, 53], 3)) as batch:
        for active in ([0, 1, 2, 3], [3], [0, 2], []):
            waits = [plan() for _ in active]
            result = batch.step_active(
                active, waits, [90] * len(active), controls=True, events=True, potentials=True
            )
            assert result["indices"] == active
            assert result["potentials"] == batch.training_potentials()
        assert "potentials" not in batch.step_active([1], [plan()], [0])


@torch.inference_mode()
def test_search_keeps_the_encoded_root_and_leaves_the_full_window_for_ppo():
    from copy import deepcopy
    from dataclasses import replace

    from minimetro_agent.policy.london_search import evaluate_search, prepare_search

    torch.manual_seed(702)
    actor = LondonControlAttention(16, 4, 1, True)
    history = actor.new_history()
    with closing(native_module().SimBatch([43])) as batch:
        for _ in range(8):
            obs = batch.observe_objects(controls=True)[0]
            actor.remember_prefix(frame(obs, history))
            history.observe(obs["tick"], plan(), True)
            batch.step_active([0], [plan()], [25])
        current = frame(batch.observe_objects(controls=True)[0], history)
    root = prepare_search(
        actor, current, history, np.random.default_rng(88), temperature=1.0, compact=True
    )
    assert len(history.memory) == 8 and len(current.memory) == 9
    assert not root.history.memory and root.history.pending is history.pending
    assert history.pending.hidden is not None
    assert current.rail_features is not None
    config = SearchConfig(workers=1)
    expected = evaluate_search(actor, replace(deepcopy(root), history=history), config)
    actual = evaluate_search(actor, root, config)
    np.testing.assert_array_equal(actual.tree.q, expected.tree.q)
    np.testing.assert_array_equal(actual.tree.policy, expected.tree.policy)
    assert actual.simulated_ticks == expected.simulated_ticks
    assert len(history.memory) == 8


def test_halving_pairs_futures_per_repetition_and_refreshes_each_round():
    from minimetro_agent.policy.london_search import matched_seeds

    rng = np.random.default_rng(412)
    a = matched_seeds([3, 2, 1, 0], rng)
    b = matched_seeds([3, 1, 3, 1], rng)
    assert len(set(a)) == 1
    assert b[0] == b[1] and b[2] == b[3]
    assert len(set(a + b)) == 3
    assert len(set(matched_seeds([9] * 16, rng))) == 16
