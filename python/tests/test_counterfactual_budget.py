"""Counterfactual work must stop before an unusable comparison is simulated."""
from types import SimpleNamespace

import torch

from minimetro_agent.contracts import Decision
from minimetro_agent.counterfactual import CounterfactualTeacher, PredictionCalibration, TeacherBudget


def decision():
    return Decision({"actions": [{"type": "wait"}]}, training={
        "catalog": [{"type": "wait"}, {"type": "deploy_train", "line": 0}],
        "action_index": 0, "hidden": torch.zeros(1, 2),
    })


def test_unaffordable_comparison_skips_model_and_scenarios():
    def forbidden(*args, **kwargs):
        raise AssertionError("an exhausted teacher must not perform inference or create scenarios")

    budget = TeacherBudget(239)
    teacher = CounterfactualTeacher(forbidden, calibration=PredictionCalibration(), budget=budget,
                                    seed=1, particles=2, horizons=(60,), pool=forbidden)
    assert teacher.compare({}, decision()) is None
    assert (budget.remaining, budget.spent) == (239, 0)


def test_invalid_reference_refunds_budget_without_advancing_alternatives():
    calls = []

    def commit(plans, ticks):
        calls.append(ticks)
        assert ticks == 0, "unusable paired comparisons must never advance simulation"
        return {"observations": [{} for _ in plans],
                "outcomes": [{"accepted": index != 0} for index in range(len(plans))]}

    def network(*args, **kwargs):
        return torch.zeros(2), torch.zeros(1), torch.zeros(1, 2)

    budget = TeacherBudget(1000)
    teacher = CounterfactualTeacher(network, calibration=PredictionCalibration(), budget=budget,
                                    seed=1, particles=2, candidates=2, horizons=(60,),
                                    pool=lambda *args: SimpleNamespace(step=commit))
    assert teacher.compare({}, decision()) is None
    assert calls == [0]
    assert (budget.remaining, budget.spent) == (1000, 0)
    assert teacher.pending == []
