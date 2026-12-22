from contextlib import closing

import pytest
from minimetro_agent.contracts import plan
from minimetro_agent.engine.native import native_module


def initial(seed=42):
    with closing(native_module().SimBatch([seed], 1, "London")) as batch:
        return batch.observe_objects(controls=True)[0]


def test_independent_public_worlds_need_no_live_simulator_or_hidden_inputs():
    root = initial()
    seeds = [23, 23, 64, 97]
    contaminated = dict(root, seed=999, checkpoint=987, random=[1, 2, 3])
    contaminated["stations"] = [dict(s, hidden_births=[17]) for s in root["stations"]]
    forks = native_module().fork_public_belief
    with closing(forks(root, seeds, 4)) as worlds, closing(forks(contaminated, seeds)) as repeat:
        assert worlds.observe_objects(controls=True) == [root] * 4
        args = (list(range(4)), [plan()] * 4, [4200] * 4)
        step = worlds.step_active(*args, controls=True)
        assert step == repeat.step_active(*args, controls=True)
        a, b, c, d = step["observations"]
        assert a == b
        assert len({o["revision"] for o in (a, c, d)}) > 1


def test_public_beliefs_reject_invalid_batch_and_incompatible_rules():
    root = initial()
    forks = native_module().fork_public_belief
    for seeds, workers in (([], 1), ([1] * 257, 1), ([1], 0), ([1], 257)):
        with pytest.raises(RuntimeError):
            forks(root, seeds, workers)
    with pytest.raises(RuntimeError, match="rules"):
        forks(dict(root, rules_version=0), [1])


def test_reused_search_owners_discard_worlds_and_checkpoint_tokens():
    native = native_module()
    with closing(native.fork_public_belief(initial(), [7, 8, 9, 10], 2)) as old:
        tokens = old.checkpoint()
        old.step_active([1, 3], [plan(), plan()], [360, 1200], controls=True)

    root, seeds = initial(91), [11, 9, 11]
    with (
        closing(native.fork_public_belief(root, seeds, 2)) as reused,
        closing(native.SimBatch.scenario_from_objects([root], seeds, 2)) as fresh,
    ):
        old.close()
        with pytest.raises(RuntimeError, match="closed"):
            old.observe_objects()
        with pytest.raises(RuntimeError, match="unknown checkpoint"):
            reused.restore_objects(tokens[:3])
        assert reused.observe_objects(controls=True) == fresh.observe_objects(controls=True)
        args = ([0, 1, 2], [plan()] * 3, [900] * 3)
        assert reused.step_active(*args, controls=True) == fresh.step_active(*args, controls=True)


def test_rounded_clock_before_week_boundary_does_not_skip_the_upgrade():
    forks = native_module().fork_public_belief
    root = dict(initial(), tick=8399, elapsed_seconds=140.0, score=78)
    with closing(forks(root, [104])) as worlds:
        step = worlds.step_active([0], [plan()], [25], controls=True, events=True)
        next_obs = step["observations"][0]
        assert step["executed_ticks"] == [1]
        assert next_obs["tick"] == 8400 and next_obs["score"] == 78
        assert len(next_obs["upgrade_offers"]) == 2
    with closing(forks(next_obs, [34])) as worlds:
        assert (
            worlds.observe_objects(controls=True)[0]["upgrade_offers"] == next_obs["upgrade_offers"]
        )
        upgrade = plan([dict(type="choose_upgrade", index=0)])
        assert worlds.step_active([0], [upgrade], [0])["outcomes"][0]["accepted"]
    with closing(forks(dict(root, terminal=True), [104])) as worlds:
        result = worlds.step_active([0], [plan()], [25], controls=True)
        assert result["executed_ticks"] == [0] and result["observations"][0]["terminal"]


def step(batch, command, ticks):
    result = batch.step_active([0], [plan([command])], [ticks], controls=True)
    assert result["outcomes"][0]["accepted"]
    return result["observations"][0]


def assert_public_rail(root):
    with closing(native_module().fork_public_belief(root, [979, 42], 2)) as batch:
        for obs in batch.observe_objects(controls=True):
            assert obs["stock"] == root["stock"] and obs["lines"] == root["lines"]
            assert obs["stations"] == root["stations"]
            for vehicle, source in zip(obs["trains"], root["trains"], strict=True):
                assert vehicle["id"] == source["id"]
                actual = vehicle["service"]
                # Rail lengths inferred from rounded station positions can differ by a pixel.
                for key, expected in source["service"].items():
                    if key == "eta":
                        assert actual[key] == pytest.approx(expected, abs=0.05)
                    elif key == "progress":
                        assert actual[key] == pytest.approx(expected)
                    else:
                        assert actual[key] == expected


def test_beliefs_keep_visible_leg_speed_exclusions_and_retired_rails():
    with closing(native_module().SimBatch([6501241], 1, "London")) as batch:
        line = dict(type="set_line", line=0, closed=False)
        active = step(batch, dict(line, stops=[1, 2, 3]), 90)
        assert active["trains"][0]["service"]["speed"] > 0
        assert_public_rail(active)
        retired = step(batch, dict(line, stops=[1, 3]), 0)
        assert retired["trains"][0]["service"]["retired_track"]
        assert_public_rail(retired)
        closed = step(batch, dict(line, stops=[]), 0)
        assert not closed["trains"][0]["service"]["active"]
        assert_public_rail(closed)


def test_pending_deployment_keeps_its_public_departure_pulse():
    with closing(native_module().SimBatch([6501241], 1, "London")) as batch:
        step(batch, dict(type="set_line", line=0, closed=False, stops=[1, 2, 3]), 19)
        deploy = {"type": "deploy_train_at", "line": 0, "from": 2, "to": 3, "fraction": 0.5}
        root = step(batch, deploy, 0)
        assert root["trains"][-1]["service"]["placement_pending"]
        assert_public_rail(root)
        with closing(native_module().fork_public_belief(root, [22])) as hypothesis:
            for ticks, pending in [(6, True), (1, False)]:
                observed = step(hypothesis, dict(type="wait"), ticks)
                assert observed["trains"][-1]["service"]["placement_pending"] is pending


def test_trains_on_a_closed_route_do_not_fill_the_reused_line():
    with closing(native_module().SimBatch([6501241], 1, "London")) as batch:
        line = dict(type="set_line", line=0, closed=False)
        step(batch, dict(line, stops=[1, 2, 3]), 90)
        step(batch, dict(line, stops=[]), 0)
        root = step(batch, dict(line, stops=[1, 2, 3]), 0)
    train = root["trains"][0]
    assert not train["service"]["active"] and train["service"]["retired_track"]
    root["trains"] = [dict(train, id=10 + i) for i in range(4)]
    assert root["lines"][0]["room"]
    assert_public_rail(root)
    root["lines"][0]["room"] = False
    assert_public_rail(root)


def test_unseen_transfer_destinations_are_sampled_without_discarding_the_train():
    with closing(native_module().SimBatch([6501241], 1, "London")) as batch:
        step(batch, dict(type="set_line", line=0, closed=False, stops=[1, 2, 3]), 90)
        move = {"type": "move_train_to", "train": 4, "line": 0, "to": 2, "from": 3, "fraction": 0.5}
        root = step(batch, move, 0)
    assert not root["trains"][0]["service"]["transferable"]
    assert_public_rail(root)
    with closing(native_module().fork_public_belief(root, list(range(8)), 2)) as worlds:
        result = worlds.step_active(list(range(8)), [plan()] * 8, [450] * 8, controls=True)
        for obs in result["observations"]:
            assert [t["id"] for t in obs["trains"]] == [4]
            assert obs["trains"][0]["service"]["transferable"]


def test_matched_public_futures_reproduce_service_pressure_and_shaping_across_workers():
    with closing(native_module().SimBatch([6501241], 1, "London")) as city:
        step(city, dict(type="set_line", line=0, closed=False, stops=[1, 2, 3]), 19)
        deploy = {"type": "deploy_train_at", "line": 0, "from": 2, "to": 3, "fraction": 0.5}
        root = step(city, deploy, 0)
        assert root["trains"][-1]["service"]["placement_pending"]
        source_phi = city.training_potentials()[0]
        seeds = [56, 71, 56, 71]
        with (
            closing(native_module().fork_public_belief(root, seeds, 2)) as worlds,
            closing(city.fork_training(0, seeds[:2], 1)) as reference,
        ):
            assert worlds.training_potentials() == [source_phi] * 4
            for ticks in [6, 1, 25, 75, 200, 400]:
                actual = step(city, dict(type="wait"), ticks)
                result = worlds.step_active(
                    [0, 1, 2, 3],
                    [plan()] * 4,
                    [ticks] * 4,
                    controls=True,
                    events=False,
                    potentials=True,
                )
                exact = reference.step_active(
                    [0, 1], [plan()] * 2, [ticks] * 2, controls=True, potentials=True
                )
                for field in ("rewards", "executed_ticks", "potentials"):
                    assert result[field][:2] == exact[field]
                for obs, ref in zip(result["observations"][:2], exact["observations"], strict=True):
                    assert [(s["id"], s["queue"], s["pressure"]) for s in obs["stations"]] == [
                        (s["id"], s["queue"], s["pressure"]) for s in ref["stations"]
                    ]
                for field in (
                    "observations",
                    "rewards",
                    "executed_ticks",
                    "potentials",
                    "outcomes",
                ):
                    assert result[field][:2] == result[field][2:]
                for o in result["observations"]:
                    assert o["tick"] == actual["tick"]
                    assert (
                        o["trains"][-1]["service"]["placement_pending"]
                        == actual["trains"][-1]["service"]["placement_pending"]
                    )


def test_public_fork_keeps_active_service_locked_until_the_passenger_pulse():
    with closing(native_module().SimBatch([6501241])) as city:
        root = step(city, dict(type="set_line", line=0, stops=[1, 2, 3], closed=False), 500)
        actual = step(city, dict(type="wait"), 25)
        potential = city.training_potentials()
    assert root["trains"][0]["service"]["passenger_service"]
    with closing(native_module().fork_public_belief(root, [42], 1)) as public:
        service = public.observe_objects(controls=True)[0]["trains"][0]["service"]
        assert service["passenger_service"]
        after = step(public, dict(type="wait"), 25)
        assert not after["trains"][0]["service"]["passenger_service"]
        assert (
            root["stations"][2]["queue"]
            and after["stations"][2]["queue"] == actual["stations"][2]["queue"] == []
        )
        assert public.training_potentials() == potential


def test_clipped_queue_preserves_pressure_trend_over_the_full_search_horizon():
    f = native_module()
    with closing(f.SimBatch([6501241])) as parent:
        root = step(parent, dict(type="wait"), 4800)
        crowded = root["stations"][2]
        assert crowded["pressure"] > 0 and len(crowded["queue"]) < 6
        seeds = [56, 71]
        with (
            closing(parent.fork_training(0, seeds, 2)) as exact,
            closing(f.fork_public_belief(root, seeds, 1)) as public,
        ):
            for o in public.observe_objects(controls=True):
                assert o["stations"][2]["queue"] == crowded["queue"]
            for ticks in [25, 75, 200]:
                actual, forecast = [
                    b.step_active([0, 1], [plan()] * 2, [ticks] * 2, controls=True, potentials=True)
                    for b in (exact, public)
                ]
                for i in range(2):
                    expected = actual["observations"][i]["stations"][2]["pressure"]
                    pressure = forecast["observations"][i]["stations"][2]["pressure"]
                    assert pressure == pytest.approx(expected, abs=1 / 64)
                    assert forecast["potentials"][i] == pytest.approx(
                        actual["potentials"][i], abs=2 / 64
                    )
