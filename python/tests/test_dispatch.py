import pytest
import torch
from minimetro_agent.contracts import plan
from minimetro_agent.engine.native import NativeBatch, native_module
from minimetro_agent.learning.dispatch import DispatchLearner, DispatchTrainConfig
from minimetro_agent.policy.dispatch import DispatchConfig, DispatchModel, DispatchPolicy


def test_refusal_and_discard_use_the_same_feedback_in_collection_and_on_socket():
    model = DispatchModel(DispatchConfig())
    model.weights[0] = 1
    collected, live = DispatchPolicy(model), DispatchPolicy(model)
    with NativeBatch([42]) as engine:
        start = engine.observe()[0]
    for policy in (collected, live):
        policy.reset_for_interval(180)
    first = collected.act(start)
    assert live.act(start).plan == first.plan
    assert first.plan["actions"][-1]["type"] == "deploy_train_at"
    live.confirm_previous(start, plan(), "discarded")
    assert live.act(start).plan == first.plan
    after = {**start, "tick": 180}
    collected.observe_transition(start, first, after, {"accepted": False}, 180)
    live.confirm_previous(after, first.plan, "rejected")
    alternative = collected.act(after).plan
    assert alternative != first.plan
    assert live.act(after).plan == alternative
    live.reset_for_interval(180)
    assert live.act(start).plan == first.plan


def test_dispatch_ranks_passenger_score_relative_to_each_training_map():
    model = DispatchModel(DispatchConfig())
    learner = DispatchLearner(model, DispatchTrainConfig(population_size=4))
    # The third candidate wins a smaller, more difficult map. Multiplying
    # scores on the easier map preserves the weighting of the two contests.
    scenarios = torch.tensor([[2.0, 10.0, 30.0, 4.0], [400.0, 800.0, 420.0, 600.0]])
    ranking = learner.candidate_ranking(scenarios)
    scaled = scenarios.clone()
    scaled[1] *= 10
    torch.testing.assert_close(learner.candidate_ranking(scaled), ranking)
    assert torch.count_nonzero(model.weights) == 0


def test_congestion_features_trade_visible_pressure_against_waiting():
    model = DispatchModel(DispatchConfig(architecture_version=12, occupied_tunnels=True))
    assert model.weights.shape == (48,)
    with NativeBatch([42]) as engine:
        observation = engine.observe()[0]
    observation["stock"]["interchanges"] = 1
    danger = observation["stations"][-1]
    danger["pressure"] = 0.98
    assert DispatchPolicy(model).act(observation).plan == plan()
    # The coefficient of intervention urgency changes the chosen station
    # without changing simulation rules or the price of an interchange.
    model.weights[40] = 1
    assert DispatchPolicy(model).act(observation).plan == plan(
        [{"type": "install_interchange", "station": danger["id"]}]
    )


def test_zero_congestion_coefficients_preserve_the_existing_dispatcher():
    original = DispatchModel(DispatchConfig(occupied_tunnels=True))
    extended = DispatchModel(DispatchConfig(architecture_version=12, occupied_tunnels=True))
    original.weights.copy_(torch.linspace(-0.5, 1.5, 33))
    extended.weights[:33].copy_(original.weights)
    sessions = [DispatchPolicy(original), DispatchPolicy(extended)]
    for session in sessions:
        session.reset_for_interval(60)
    with NativeBatch([714]) as engine:
        observation = engine.observe()[0]
        for _ in range(32):
            decisions = [s.act(observation) for s in sessions]
            assert decisions[0].plan == decisions[1].plan
            result = engine.step([decisions[0].plan], 60)
            following = result["observations"][0]
            for session, decision in zip(sessions, decisions, strict=True):
                session.observe_transition(
                    observation,
                    decision,
                    following,
                    result["outcomes"][0],
                    result["executed_ticks"][0],
                )
            observation = following


def test_adaptive_clock_advances_only_when_the_previous_attempt_reaches_the_game():
    model = DispatchModel(DispatchConfig(architecture_version=13, occupied_tunnels=True))
    model.weights[0] = 1
    policy = DispatchPolicy(model)
    policy.reset_for_interval(20)
    with NativeBatch([42]) as engine:
        start = engine.observe()[0]
    first = policy.act(start)
    policy.confirm_previous(start, plan(), "discarded")
    retry = {**start, "tick": 20}
    repeated = policy.act(retry)
    assert repeated.plan == first.plan != plan()
    policy.confirm_previous({**start, "tick": 40}, repeated.plan, "accepted")
    for tick in (40, 60):
        observation = {**start, "tick": tick}
        waiting = policy.act(observation)
        assert waiting.plan == plan()
        policy.confirm_previous({**start, "tick": tick + 20}, waiting.plan, "accepted")
    assert policy.act({**start, "tick": 80}).plan != plan()


def test_adaptive_dispatch_can_send_a_train_and_relieve_a_station_in_the_same_order():
    model = DispatchModel(DispatchConfig(architecture_version=13, occupied_tunnels=True))
    model.weights[0] = 1
    model.weights[60] = 1
    policy = DispatchPolicy(model)
    policy.reset_for_interval(20)
    with NativeBatch([42]) as engine:
        observation = engine.observe()[0]
    observation["stock"]["interchanges"] = 1
    station = observation["stations"][-1]
    station["pressure"] = 0.98
    actions = policy.act(observation).plan["actions"]
    assert len(actions) == 3
    assert actions[1]["type"] == "deploy_train_at"
    assert actions[2] == {"type": "install_interchange", "station": station["id"]}


def test_native_dispatch_rejects_nonfinite_parameters_and_malformed_fleet():
    with pytest.raises(ValueError, match="33 finite weights"):
        native_module().DispatchSession([float("nan")] * 33, 60)
    with NativeBatch([42]) as engine:
        observation = engine.observe()[0]
    observation["lines"][0]["index"] = 7
    with pytest.raises(ValueError, match="line indices"):
        native_module().DispatchSession([0.0] * 33, 60).choose(observation)


def test_dispatch_learns_separate_positions_for_stock_and_an_existing_train():
    model = DispatchModel(DispatchConfig(architecture_version=14, occupied_tunnels=True))
    model.weights[0] = 1
    model.weights[20] = 2
    model.weights[-2:] = torch.tensor([0.2, -0.23], dtype=torch.float64)
    with NativeBatch([42], city="London") as game:
        observation = game.observe()[0]
        stock_plan = DispatchPolicy(model).act(observation).plan
        placement = stock_plan["actions"][-1]
        assert placement["type"] == "deploy_train_at"
        assert placement["fraction"] == 1.0
        step = game.step([stock_plan], 20)
        assert step["outcomes"][0]["accepted"]
        model.weights[20] = -2
        model.weights[15] = 5  # Prefer assigning the train to an unused line.
        transfer_plan = DispatchPolicy(model).act(step["observations"][0]).plan
        transfer = transfer_plan["actions"][-1]
        assert transfer["type"] == "move_train_to"
        assert transfer["line"] != placement["line"]
        assert transfer["fraction"] == pytest.approx(0.74)
        assert game.step([transfer_plan], 20)["outcomes"][0]["accepted"]


def test_dispatch_can_retain_a_tunnel_under_a_train_when_replacing_a_two_stop_line():
    with NativeBatch([42]) as game:
        view = game.observe()[0]
    view["map"] = "Procedural"
    stations = view["stations"][:3]
    a, b, c = [s["id"] for s in stations]
    for s, (x, y, shape) in zip(
        stations,
        [(-200.0, -300.0, "Circle"), (-200.0, 300.0, "Square"), (200.0, -300.0, "Triangle")],
    ):
        s.update(x=x, y=y, shape=shape, queue=[], queue_visible_count=0)
    stations[1].update(queue=["Triangle"] * 6, queue_visible_count=6)
    view.update(stations=stations, lines=[{"index": 0, "stops": [a, b], "closed": False}])
    view["stock"].update(unlocked_lines=1, tunnels=0, locomotives=0)
    view["trains"] = [
        {
            "id": 100,
            "line": 0,
            "x": -200.0,
            "y": 0.0,
            "angle": 0.0,
            "carriages": 0,
            "passengers": [[]],
        }
    ]

    def candidate(config):
        model = DispatchModel(config)
        model.weights[1] = 1.0
        return DispatchPolicy(model).act(view).plan["actions"]

    assert candidate(DispatchConfig())[0] == {
        "type": "set_line",
        "line": 0,
        "stops": [b, c],
        "closed": False,
    }
    assert candidate(DispatchConfig(occupied_tunnels=True)) == [{"type": "wait"}]
