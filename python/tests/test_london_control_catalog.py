import numpy as np
import pytest
from minimetro_agent.engine.native import native_module
from minimetro_agent.policy.london_attention import History, frame
from minimetro_agent.policy.london_control_actions import Control as C
from minimetro_agent.policy.london_control_actions import control_catalogs, control_plan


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
