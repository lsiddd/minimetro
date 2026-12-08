import copy

import numpy as np
import torch
from minimetro_agent.engine.native import native_module
from minimetro_agent.policy.london_attention import (
    STOCK,
    UPGRADE,
    History,
    LondonAttention,
    frame,
    frozen_decisions,
    to_plan,
)


def test_fast_action_tensors_match_reference_for_all_eight_command_families():
    b = native_module().SimBatch([6508175], 1, "London")
    try:
        h = History()
        original = b.observe_objects()[0]
        p = to_plan(original, [STOCK, 0, 0, 1, 0, 0])
        r = b.step_active([0], [p], [100])
        assert r["outcomes"][0]["accepted"]
        h.observe(original["tick"], p, True)
        o = r["observations"][0]
        assert len(o["trains"]) >= 1
    finally:
        b.close()
    o["stock"].update(carriages=1, interchanges=1)
    torch.manual_seed(490)
    for masked in (False, True):
        net = LondonAttention(32, 4, 1, masked)
        for kind in range(8):
            visible = copy.deepcopy(o)
            if kind == UPGRADE:
                visible["upgrade_offers"] = ["Tunnels", "Carriage"]
            f = frame(visible, h)
            with torch.no_grad():
                net.family.weight.zero_()
                net.family.bias.fill_(-20)
                net.family.bias[kind] = 20
            for t in (0, 0.3):
                u = np.random.default_rng(kind + 890).random((1, 6))
                expected = frozen_decisions(net, [f], u, t)[0]
                observed = frozen_decisions(net, [f], u, t, actions_only=True)[0]
                assert expected[0, 0].item() == kind and torch.equal(expected, observed)
