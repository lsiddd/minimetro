"""Route masks see the public display and preserve the policy's proposal order."""

import pytest
from minimetro_agent.contracts import plan
from minimetro_agent.engine.native import NativeBatch, native_module


@pytest.mark.parametrize("fast", [False, True])
def test_ranked_preview_can_skip_an_invalid_edit_without_reordering_or_mutation(fast):
    with NativeBatch([42]) as game:
        observation = game.observe()[0]
        a, b = [s["id"] for s in observation["stations"][:2]]

        def edit(stops):
            return plan([{"type": "set_line", "line": 0, "stops": stops, "closed": False}])

        proposals = [edit([a, b, a]), edit([a, b]), plan()]
        preview = native_module().public_route_choices
        assert preview(observation, proposals, fast=fast) == [1, 2]
        assert preview(observation, proposals, fast=fast, occupied=True) == [1, 2]
        assert preview(observation, proposals, limit=1, fast=fast) == [1]
        assert preview(observation, proposals, limit=0, fast=fast) == []
        assert game.observe()[0] == observation
        assert game.step([proposals[1]], 0)["outcomes"][0]["accepted"]
        with pytest.raises(ValueError, match="only actions"):
            preview(observation, [{"actions": [], "seed": 1}], fast=fast)
