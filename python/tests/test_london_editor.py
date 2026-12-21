import copy

import numpy as np
import torch
from minimetro_agent.engine.native import native_module
from minimetro_agent.policy.london_attention import (
    History,
    LondonAttention,
    frame,
    frozen_decisions,
    to_plan,
)
from minimetro_agent.policy.london_editor import LondonEditorAttention
from minimetro_agent.policy.london_route_edits import (
    INSERT_STOP,
    MOVE_ON_ROUTE,
    REMOVE_STOP,
    STOCK_ON_ROUTE,
    SWITCH_LOOP,
)
from minimetro_agent.policy.london_session import LondonAttentionConfig


def test_editor_preserves_active_tracks_during_fleet_actions_and_changes_one_stop():
    b = native_module().SimBatch([6501241], 1, "London")
    try:
        o = b.observe_objects()[0]
        ids = [s["id"] for s in o["stations"]]
        a = {"actions": [{"type": "set_line", "line": 0, "stops": ids, "closed": False}]}
        r = b.step_active([0], [a], [100])
        assert r["outcomes"][0]["accepted"]
        o = r["observations"][0]
        assert o["trains"] and o["stock"]["locomotives"]
        stock = to_plan(o, [STOCK_ON_ROUTE, 0, 1, 0, 0, 0])
        assert stock == {
            "actions": [
                {
                    "type": "deploy_train_at",
                    "line": 0,
                    "from": ids[0],
                    "to": ids[1],
                    "fraction": 1.0,
                }
            ]
        }
        r = b.step_active([0], [stock], [100])
        assert r["outcomes"][0]["accepted"] and r["observations"][0]["lines"][0]["stops"] == ids
        move = to_plan(o, [MOVE_ON_ROUTE, 0, 1, 0, 0, 0])
        assert len(move["actions"]) == 1 and move["actions"][0]["type"] == "move_train_to"
        o = copy.deepcopy(o)
        o["stations"].append(dict(o["stations"][-1], id=290, x=0.0, y=0.0))
        assert to_plan(o, [INSERT_STOP, 0, 0, 3, 0, 0])["actions"][0]["stops"] == [
            ids[0],
            290,
            ids[1],
            ids[2],
        ]
        assert to_plan(o, [SWITCH_LOOP, 0, 0, 0, 0, 0])["actions"][0] == dict(
            type="set_line", line=0, stops=ids, closed=True
        )
        assert to_plan(o, [REMOVE_STOP, 0, 1, 0, 0, 0])["actions"][0]["stops"] == [ids[0], ids[2]]
        torch.manual_seed(602)
        parent = LondonAttention(32, 4, 1)
        arch = LondonAttentionConfig(width=32, heads=4, depth=1, links=True, edits=True)
        model = arch.model()
        assert isinstance(model, LondonEditorAttention)
        model.transfer_parent(parent.state_dict())
        assert torch.equal(model.family.weight[:8], parent.family.weight)
        f = frame(o, History())
        for kind in range(8, 13):
            with torch.no_grad():
                model.family.bias.fill_(-30)
                model.family.bias[kind] = 30
            u = np.random.default_rng(kind).random((1, 6))
            z = frozen_decisions(model, [f], u, 0.3)[0]
            zz = frozen_decisions(model, [f], u, 0.3, actions_only=True)[0]
            assert torch.equal(z, zz) and int(z[0, 0]) == kind
            plan = to_plan(o, z[0])
            assert len(plan["actions"]) == 1
            if kind in (MOVE_ON_ROUTE, STOCK_ON_ROUTE):
                act = plan["actions"][0]
                assert abs(ids.index(act["from"]) - ids.index(act["to"])) == 1
            _, lp, _, _ = model.decide([f], z)
            assert torch.isfinite(lp).all()
    finally:
        b.close()
