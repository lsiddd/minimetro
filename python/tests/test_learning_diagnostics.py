"""Health logging must preserve the learning update and RNG exactly."""
from copy import deepcopy
import math
from types import SimpleNamespace

import pytest
import torch

from minimetro_agent.contracts import Decision, plan
from minimetro_agent.counterfactual import CounterfactualTeacher, PredictionCalibration, TeacherBudget
from minimetro_agent.diagnostics import explained_variance, hierarchical_entropy, representation_health
from minimetro_agent.model import ModelConfig, NeuralPolicy, build_model
from minimetro_agent.ppo import fit_batch
from minimetro_agent.training import TrainConfig


def test_explained_variance_and_entropy_chain_rule():
    assert explained_variance([2., 4., 6.], [1., 3., 5.]) == pytest.approx(1.)
    assert explained_variance([0., 0.], [1., 1.]) is None
    actions = [{"type": "plan", "family": kind, "actions": [{"type": "set_line", "line": line}]}
               for kind, line in [("extend", 0), ("extend", 0), ("extend", 1), ("wait", 0)]]
    probabilities = torch.tensor([.125, .125, .25, .5], requires_grad=True)
    result = hierarchical_entropy(probabilities, actions)
    assert result["family_entropy"] == pytest.approx(math.log(2))
    assert result["object_conditional_entropy"] == pytest.approx(.5 * math.log(2))
    assert result["plan_conditional_entropy"] == pytest.approx(.25 * math.log(2))
    assert probabilities.grad is None


def test_representation_diagnostics_distinguish_collapse_without_rng_or_gradients():
    values = torch.tensor([[0., 1., 0.], [0., 2., 0.], [0., 3., 0.]], requires_grad=True)
    rng = torch.get_rng_state().clone()
    result = representation_health(values)
    assert result["pooled_dormant_fraction"] == pytest.approx(2 / 3)
    assert result["representation_effective_rank"] == pytest.approx(1.)
    assert representation_health(torch.ones(3, 3))["representation_effective_rank"] == 0.
    assert values.grad is None and torch.equal(rng, torch.get_rng_state())


@pytest.mark.parametrize("architecture", [3, 4])
def test_logging_preserves_exact_optimizer_result_and_rng(architecture):
    torch.set_num_threads(1)
    torch.manual_seed(31)
    model = build_model(ModelConfig(width=8, graph_layers=0, architecture_version=architecture))
    policy = NeuralPolicy(model, seed=12)
    traces = []
    for index in range(4):
        observation = {"tick": 60 * index, "score": index,
                       "stations": [{"id": 1, "x": -100., "y": 0., "shape": "Circle", "queue": []},
                                    {"id": 2, "x": 100., "y": 0., "shape": "Square", "queue": []}],
                       "lines": [{"index": 0, "stops": [], "closed": False}], "trains": [],
                       "stock": {"unlocked_lines": 1, "locomotives": 1, "tunnels": 3}}
        policy.hold_until = observation["tick"]
        decision = policy.act(observation)
        traces.append({"observation": observation, "decision": decision,
                       "next_observation": {**observation, "tick": observation["tick"] + 60,
                                            "score": index + 1, "terminal": index == 3},
                       "executed_ticks": 60, "reward": 1., "teacher": None})
    reference = deepcopy(model)
    config = TrainConfig(ppo_epochs=2, sequence_length=2, minibatch_size=4, teacher_coefficient=0.)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0001)
    previous_optimizer = torch.optim.AdamW(reference.parameters(), lr=.0001)
    state = torch.get_rng_state().clone()
    actual = fit_batch(model, optimizer, [traces], [{"terminal": True}], config)
    final_rng = torch.get_rng_state().clone()
    torch.set_rng_state(state)
    expected = fit_batch(reference, previous_optimizer, [traces], [{"terminal": True}], config, diagnostics=False)
    assert torch.equal(torch.get_rng_state(), final_rng)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, reference.state_dict()[name], rtol=0, atol=0)
    torch.testing.assert_close(optimizer.state_dict(), previous_optimizer.state_dict(), rtol=0, atol=0)
    for key, value in expected.items():
        assert actual[key] == value
    assert actual["gradient_norm_mean"] >= 0 and actual["parameter_norm"] > 0
    assert actual["representation_width"] == 8
    assert sum(actual[name] for name in ("family_entropy", "object_conditional_entropy", "plan_conditional_entropy")) >= 0


def test_teacher_discard_counters_preserve_budget_and_never_run_unfunded_work():
    def forbidden(*args, **kwargs):
        raise AssertionError("unfunded comparison ran work")
    decision = Decision(plan(), training={"catalog": [{"type": "wait"}, {"type": "deploy_train", "line": 0}],
                                         "action_index": 0, "hidden": torch.zeros(1, 2)})
    budget = TeacherBudget(239)
    teacher = CounterfactualTeacher(forbidden, calibration=PredictionCalibration(), budget=budget,
                                    seed=1, particles=2, horizons=(60,), pool=forbidden)
    assert teacher.compare({}, decision) is None
    snapshot = budget.diagnostics()
    events = snapshot["sources"]["collection"]["events"]
    assert events["attempts"] == events["skipped_budget_before_inference"] == 1
    assert snapshot["executed_ticks"] == 0 and snapshot["remaining_ticks"] == 239
    snapshot["sources"].clear()
    assert budget.counters


def test_teacher_invalid_reference_is_a_separate_zero_cost_reason():
    def network(*args, **kwargs):
        return torch.zeros(2), torch.zeros(1), torch.zeros(1, 2)
    decision = Decision(plan(), training={"catalog": [{"type": "wait"}, {"type": "deploy_train", "line": 0}],
                                         "action_index": 0, "hidden": torch.zeros(1, 2)})
    def commit(plans, ticks):
        assert ticks == 0
        return {"observations": [{} for _ in plans], "outcomes": [{"accepted": False} for _ in plans]}
    budget = TeacherBudget(1000)
    teacher = CounterfactualTeacher(network, calibration=PredictionCalibration(), budget=budget, seed=1,
                                    particles=2, candidates=2, horizons=(60,), source="reanalysis",
                                    pool=lambda *args: SimpleNamespace(step=commit))
    assert teacher.compare({}, decision) is None
    events = budget.diagnostics()["sources"]["reanalysis"]["horizons"]["60"]
    assert events["skipped_invalid_reference"] == 1
    assert budget.spent == 0 and budget.remaining == 1000
