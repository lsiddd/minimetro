from types import SimpleNamespace

import torch
from minimetro_agent.policy.london_attention import MOVE, STOCK
from minimetro_agent.policy.london_move_acceptance import (
    SNAPSHOT,
    LondonMoveAcceptanceAttention,
    MoveHistory,
)


def observation():
    return {
        "score": 9,
        "tick": 65,
        "stock": {"locomotives": 1, "tunnels": 2},
        "stations": [dict(id=i, x=i * 200, y=0, queue=[], pressure=0) for i in range(3)],
        "trains": [
            dict(id=i, x=i * 200, y=0, angle=0, line=0, passengers=[[]], carriages=0)
            for i in range(2)
        ],
        "lines": [dict(id=0, stops=[0, 1], closed=False)],
    }


def test_history_remains_as_it_was_before_order():
    h = MoveHistory()
    o = observation()
    initial = h.capture(o)
    move = {"actions": [{"type": "move_train_to", "from": 1, "to": 0, "train": 1, "line": 0}]}
    h.observe(o["tick"], move, False)
    o["tick"] += 65
    current = h.capture(o)
    assert current[0][1] == ((65, False, 0, 0, 1),)
    assert current[1][1]["tick"] == 65 and initial == ({}, {})
    h.observe(o["tick"], move, True)
    assert current[0][1] == ((65, False, 0, 0, 1),)


def test_soft_prior_changes_odds_only_for_composed_move_and_has_policy_gradient():
    o = observation()
    h = MoveHistory()
    f = SimpleNamespace(public=o, nt=2, move_context=h.capture(o), legal={})
    model = LondonMoveAcceptanceAttention(8, 2, 1)
    with torch.no_grad():
        model.move_weight[SNAPSHOT.index("distance_to_pickup")] = -3
    tz = torch.zeros((1, 2, 8))

    def correction(kind, dest):
        return model.move_prior(
            [f],
            torch.tensor([kind]),
            torch.tensor([0]),
            torch.tensor([0]),
            torch.tensor([dest]),
            tz,
            torch.tensor([True]),
        )[0]

    assert torch.equal(correction(STOCK, 2), torch.zeros(2))
    assert torch.equal(correction(MOVE, 1), torch.zeros(2))
    value = correction(MOVE, 2)
    assert torch.isfinite(value).all() and value[0] > value[1]
    value.log_softmax(dim=-1)[0].backward()
    assert model.move_strength.grad.abs().item() > 0
    with torch.no_grad():
        model.move_strength.zero_()
    assert torch.equal(correction(MOVE, 2), torch.zeros(2))
