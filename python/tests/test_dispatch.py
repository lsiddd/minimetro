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


def test_native_dispatch_rejects_nonfinite_parameters_and_malformed_fleet():
    with pytest.raises(ValueError, match="33 finite weights"):
        native_module().DispatchSession([float("nan")] * 33, 60)
    with NativeBatch([42]) as engine:
        observation = engine.observe()[0]
    observation["lines"][0]["index"] = 7
    with pytest.raises(ValueError, match="line indices"):
        native_module().DispatchSession([0.0] * 33, 60).choose(observation)
