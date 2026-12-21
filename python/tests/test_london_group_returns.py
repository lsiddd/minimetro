import numpy as np
import pytest
from minimetro_agent.engine.native import native_module
from minimetro_agent.learning.london_group_returns import leave_one_out_returns, training_seeds


def test_complete_training_groups_share_only_city_not_actions_or_other_cities():
    s = training_seeds(np.random.default_rng(717), 6, 3)
    assert len(s) == 6 and s[0] == s[1] == s[2] and s[3] == s[4] == s[5] and s[0] != s[3]
    b = native_module().SimBatch(s[:2], 1, "London")
    try:
        o = b.observe_objects()
        assert o[0] == o[1]
        ids = [t["id"] for t in o[0]["stations"]]
        plans = [
            dict(actions=[dict(type="wait")]),
            dict(actions=[dict(type="set_line", line=0, stops=ids[:2], closed=False)]),
        ]
        r = b.step_active([0, 1], plans, [100, 100])
        assert (
            all(t["accepted"] for t in r["outcomes"])
            and r["observations"][0]["lines"] != r["observations"][1]["lines"]
        )
    finally:
        b.close()
    rows = [
        dict(seed=a, terminal=True, start_tick=0, score=k)
        for a, k in zip(s, [20, 80, 140, 1040, 1100, 1160])
    ]
    np.testing.assert_allclose(leave_one_out_returns(rows, 3), [-90, 0, 90, -90, 0, 90])
    rows[0]["seed"] = 850001
    with pytest.raises(ValueError):
        leave_one_out_returns(rows, 3)
