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


def test_compact_line_preview_matches_complete_commands_in_original_order():
    from itertools import permutations

    with NativeBatch([6501241]) as game:
        o = game.observe()[0]
        ids = [s["id"] for s in o["stations"]]
        o = game.step([plan([dict(type="set_line", line=0, stops=ids[:2], closed=False)])], 100)[
            "observations"
        ][0]
        changes = [
            (line, list(stops), closed)
            for line in (0, 1, 2)
            for n in (2, 3)
            for stops in permutations(ids, n)
            for closed in (False, True)
        ]
        changes.extend([(0, [], False), (1, [ids[0]] * 2, False), changes[0]])
        plans = [plan([dict(type="set_line", line=i, stops=s, closed=c)]) for i, s, c in changes]
        native = native_module()
        expected = native.public_route_choices(o, plans, fast=False, occupied=True)
        batches = [changes, changes[:3], []]
        masks = native.public_line_choices([(o, batch) for batch in batches])
        for batch, mask in zip(batches, masks, strict=True):
            assert len(mask) == len(batch)
            assert [i for i, allowed in enumerate(mask) if allowed] == [
                i for i in expected if i < len(batch)
            ]


@pytest.mark.parametrize("copies", [1, 513])
def test_cached_mask_tracks_tunnel_occupancy_budget_and_proposal_order(copies):
    with NativeBatch([42]) as game:
        o = game.observe()[0]
    o["map"] = "Procedural"
    o["stock"]["tunnels"] = 0
    for i, (station, xy) in enumerate(
        zip(o["stations"], [(-200, -300), (-200, 300), (200, -300)]), 1
    ):
        station.update(id=i, x=xy[0], y=xy[1])
    o["lines"][0]["stops"] = [1, 2]
    o["trains"] = [dict(id=20, line=0, x=-200, y=0, angle=0, carriages=0, passengers=[[]])]
    changes = [(0, [2, 3], False), (0, [2, 1], False)]

    def validate(city, proposals):
        mask = native_module().public_line_choices([(city, proposals * copies)])[0]
        assert mask == mask[:2] * copies
        return mask[:2]

    assert validate(o, changes) == [False, True]
    assert validate(o, changes[::-1]) == [True, False]
    o["stock"]["tunnels"] = 1
    assert validate(o, changes) == [True, True]
    o["stock"]["tunnels"] = 0
    o["trains"][0]["x"] = 350
    assert validate(o, changes) == [True, True]
    o["trains"][0]["x"] = -200
    assert validate(o, changes) == [False, True]
