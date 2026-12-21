from types import SimpleNamespace

import numpy as np
import torch
from minimetro_agent.policy.london_attention import D
from minimetro_agent.policy.london_graph import EntityInputs
from minimetro_agent.policy.london_memory import CONTEXT, WINDOW, EntityMemory, EntityStep


def test_typed_projection_preserves_order_padding_and_gradients():
    torch.manual_seed(178)
    project = EntityInputs(16)
    kinds = [3, 1, 2, 2, 0, None, 1, None]
    x = torch.randn(2, 4, D)
    x[..., :4] = 0
    for i, kind in enumerate(kinds):
        if kind is not None:
            x.view(-1, D)[i, kind] = 1
    x.requires_grad_()
    expected = torch.stack(
        [
            project.encoders[kind](row[list(project.columns[kind])])
            if kind is not None
            else x.new_zeros(16)
            for kind, row in zip(kinds, x.flatten(0, 1))
        ]
    ).view(2, 4, 16)
    result = project(x)
    torch.testing.assert_close(result, expected)
    weights = torch.randn_like(result)
    inputs = (x, *project.parameters())
    torch.testing.assert_close(
        torch.autograd.grad(result, inputs, weights),
        torch.autograd.grad(expected, inputs, weights),
    )
    assert not project(torch.zeros_like(x)).any()


def test_packed_replay_matches_separate_cities_with_reordered_and_reused_entities():
    torch.manual_seed(307)
    rng = np.random.default_rng(307)
    memory, project = EntityMemory(16), EntityInputs(16)

    def city(n, steps):
        history = []
        for t in range(steps):
            keys = [(0, 0), (2, 0, t // 5), *((1, i) for i in range(n))]
            if t == 4:
                keys.reverse()
            x = rng.standard_normal((len(keys), D), dtype=np.float32)
            x[:, :4] = np.eye(4)[[key[0] for key in keys]]
            feedback = rng.standard_normal((len(keys), CONTEXT), dtype=np.float32)
            hidden = rng.standard_normal((len(keys), 16), dtype=np.float32)
            history.append(EntityStep({k: i for i, k in enumerate(keys)}, x, feedback, hidden))
        return SimpleNamespace(memory=tuple(history), x=history[-1].raw)

    frames = [city(2, 1), city(6, WINDOW + 1), city(3, WINDOW)]
    raw = torch.nn.utils.rnn.pad_sequence([torch.from_numpy(f.x) for f in frames], batch_first=True)
    raw.requires_grad_()
    expected = torch.nn.utils.rnn.pad_sequence(
        [memory([f], raw[i : i + 1, : len(f.x)], project)[0] for i, f in enumerate(frames)],
        batch_first=True,
    )
    result = memory(frames, raw, project)
    torch.testing.assert_close(result, expected)
    weights = torch.randn_like(result)
    inputs = (raw, *memory.parameters(), *project.parameters())
    torch.testing.assert_close(
        torch.autograd.grad(result, inputs, weights, allow_unused=True),
        torch.autograd.grad(expected, inputs, weights, allow_unused=True),
    )


def test_entity_feedback_targets_stable_ids_across_reordered_and_reused_slots():
    from minimetro_agent.policy.london_memory import entity_step

    obs = dict(
        stations=[{"id": 7}, {"id": 9}],
        trains=[{"id": 7}, {"id": 11}],
        lines=[{"index": 0}],
        tick=25,
    )
    f = SimpleNamespace(public=obs, x=np.zeros((6, D)))
    first = entity_step(f, {}, None)
    command = dict(type="move_train_to", line=0, train=11, to=7, **{"from": 9})
    moved = entity_step(f, {}, (25, command, True), first)
    assert moved.rows is first.rows
    assert moved.feedback[:, -2].tolist() == [0, 1, 1, 1, 0, 1]
    assert moved.feedback[:, -1].tolist() == [0, 1, 0, 0, 0, 0]
    obs["trains"].reverse()
    command = dict(type="move_carriage", train=11, target=7, index=1)
    reordered = entity_step(f, {}, (0, command, False), moved)
    assert reordered.rows[3, 7] == 5
    assert reordered.feedback[:, -2].tolist() == [0, 0, 0, 0, 1, 1]
    assert reordered.feedback[:, -1].tolist() == [0, 0, 0, 0, 0, 1]
    new_line = entity_step(f, {0: 1}, None, reordered)
    assert (2, 0, 1) in new_line.rows and (2, 0, 0) not in new_line.rows


def test_control_forks_share_encoded_steps_and_isolate_mutable_episode_state():
    from minimetro_agent.policy.london_control_state import ControlHistory

    parent = ControlHistory()
    parent.observe(2, {"actions": [dict(type="set_line", line=0, stops=[7, 8])]}, True)
    parent.pending = EntityStep({}, np.zeros((1, D)), np.zeros((1, CONTEXT)))
    child = parent.fork()
    child.pending.raw[0, 0] = 1
    child.pending.feedback[0, 0] = 1
    child.previous_action[1]["stops"].append(9)
    child.current[7] = 0.8
    child.previous[7] = 0.4
    child.observe(3, {"actions": [dict(type="set_line", line=0, stops=[])]}, True)
    child.observe(4, {"actions": [dict(type="move_train_to", train=1, to=7)]}, True)
    child.observe(5, {"actions": [dict(type="wait")]}, False)
    assert not parent.pending.raw.any() and not parent.pending.feedback.any()
    assert parent.previous_action[1]["stops"] == [7, 8]
    assert not (parent.current or parent.previous or parent.generations or parent.blocked)
    assert not parent.train and not parent.pickup and parent.line == {0: 2}
    assert len(parent.orders) == 1 and parent.memory == ()
    parent.pending.hidden = np.zeros((1, 16))
    encoded = parent.fork()
    assert encoded.pending is parent.pending
    encoded.observe(6, {"actions": [dict(type="wait")]}, True)
    assert encoded.memory[-1] is parent.pending
    assert encoded.fork().memory is encoded.memory
