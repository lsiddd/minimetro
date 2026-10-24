from __future__ import annotations

import copy
import json
from pathlib import Path
import socket
import struct
import time

import pytest

from minimetro_agent.actions import catalog, preview
from minimetro_agent.belief import PublicBelief
from minimetro_agent.contracts import Decision, plan, public_observation
from minimetro_agent.evaluation import paired_comparison
from minimetro_agent.planner import PlannerConfig, SampledPlanner
from minimetro_agent.service import MAX_FRAME_BYTES, receive_frame, send_frame


@pytest.fixture
def observation():
    return {"schema_version": 1, "tick": 0, "elapsed_seconds": 0.0, "score": 0,
            "terminal": False, "revision": 0, "upgrade_offers": [], "map": "London", "mode": "Normal",
            "stations": [{"id": 1, "x": 0.0, "y": 0.0, "shape": "Circle", "queue": [],
                          "pressure": 0.0, "interchange": False},
                         {"id": 2, "x": 100.0, "y": 0.0, "shape": "Square", "queue": ["Circle"],
                          "pressure": 0.0, "interchange": False}],
            "lines": [{"index": 0, "stops": [], "closed": False}], "trains": [],
            "stock": {"locomotives": 2, "carriages": 1, "tunnels": 2,
                      "interchanges": 1, "unlocked_lines": 1}}


def test_private_fields_do_not_enter_public_contract(observation):
    observation["seed"] = 4242
    observation["random"] = {"next": 123}
    observation["pending"] = ["future station"]
    observation["stations"][0]["demand_phase"] = 0.75
    observation["stock"]["future_reward"] = "Line"
    clean = public_observation(observation)
    assert "seed" not in clean and "pending" not in clean and "random" not in clean
    assert "demand_phase" not in clean["stations"][0]
    assert "future_reward" not in clean["stock"]
    clean["stations"][0]["x"] = 42
    assert observation["stations"][0]["x"] == 0


def test_grammar_can_build_and_operate_a_line(observation):
    first = next(value for value in catalog(observation) if value["type"] == "set_line")
    following = preview(observation, first)
    assert any(value["type"] == "deploy_train" for value in catalog(following))
    assert observation["lines"][0]["stops"] == []


def test_carriage_indices_match_engine_one_based_contract(observation):
    observation["trains"] = [{"id": 10, "line": 0, "carriages": 2}, {"id": 11, "line": 0, "carriages": 0}]
    actions = [value for value in catalog(observation) if value["type"] == "move_carriage"]
    assert {value["index"] for value in actions} == {1, 2}


def test_upgrade_catalog_cannot_ignore_modal(observation):
    observation["upgrade_offers"] = ["Carriage", "Line"]
    assert catalog(observation) == [{"type": "choose_upgrade", "index": 0},
                                    {"type": "choose_upgrade", "index": 1}]


def test_bootstrap_does_not_claim_success_from_two_games():
    first = [{"seed": seed, "score": 1, "truncated": False} for seed in range(2)]
    second = [{"seed": seed, "score": 5, "truncated": False} for seed in range(2)]
    report = paired_comparison(first, second, bootstrap_samples=100)
    assert report["conclusion"] == "inconclusive"
    assert report["reason"] == "fewer_than_10_paired_seeds"


def test_paired_bootstrap_detects_consistent_gain_and_censoring():
    first = [{"seed": seed, "score": seed, "truncated": False} for seed in range(10)]
    second = [{"seed": seed, "score": seed + 4, "truncated": False} for seed in range(10)]
    report = paired_comparison(first, second, bootstrap_samples=100)
    assert report["conclusion"] == "improved" and report["ci95"] == [4, 4]
    second[0]["truncated"] = True
    assert paired_comparison(first, second, bootstrap_samples=100)["conclusion"] == "inconclusive"


def test_framed_protocol_roundtrip_and_length_limit():
    first, second = socket.socketpair()
    try:
        send_frame(first, {"protocol_version": 1, "plan": plan()})
        assert receive_frame(second)["plan"] == plan()
        first.sendall(struct.pack("!I", MAX_FRAME_BYTES + 1))
        with pytest.raises(ValueError, match="frame length"):
            receive_frame(second)
    finally:
        first.close()
        second.close()


class FixedPolicy:
    name = "fixture"

    def reset(self):
        pass

    def act(self, observation, *, deterministic=False):
        return Decision(plan([{"type": "choose_upgrade", "index": 0}])
                        if observation.get("upgrade_offers") else plan())


class UpgradeBatch:
    """Test engine that stops at a different upgrade boundary in each row."""
    def __init__(self, observations, seeds):
        self.states = copy.deepcopy(observations if isinstance(observations, list)
                                    else [observations for _ in seeds])
        self.boundaries = [3 + index for index in range(len(seeds))]
        self.offered = [False] * len(seeds)

    def step(self, plans, n_ticks):
        ticks = n_ticks if isinstance(n_ticks, list) else [n_ticks] * len(self.states)
        executed = []
        for index, (state, proposal, requested) in enumerate(zip(self.states, plans, ticks)):
            if any(action["type"] == "choose_upgrade" for action in proposal["actions"]):
                state["upgrade_offers"] = []
            count = 0
            if not state.get("upgrade_offers"):
                count = requested
                if not self.offered[index] and state["tick"] + count >= self.boundaries[index]:
                    count = self.boundaries[index] - state["tick"]
                    state["upgrade_offers"] = ["Line", "Carriage"]
                    self.offered[index] = True
                state["tick"] += count
            executed.append(count)
        return {"observations": copy.deepcopy(self.states), "executed_ticks": executed,
                "outcomes": [{"accepted": True} for _ in self.states]}


def test_rollouts_reach_equal_actual_horizon_across_upgrade_boundaries(observation):
    planner = SampledPlanner(FixedPolicy(), factory=UpgradeBatch,
                             config=PlannerConfig(horizon_ticks=11, chunk_ticks=4,
                                                  decision_ticks=5, require_calibration=False))
    _, horizon, ticks, count, complete = planner._rollouts(
        observation, [plan(), plan()], [0, 1], [10, 20], None)
    assert complete and horizon == 11 and ticks == 44 and count == 4


def test_expired_deadline_keeps_reference_and_never_accepts_partial_rollout(observation):
    planner = SampledPlanner(FixedPolicy(), factory=UpgradeBatch, budget_ms=0,
                             config=PlannerConfig(require_calibration=False))
    result = planner.act(observation, update_belief=False)
    assert result.plan == plan()
    assert result.diagnostics["fallback"] == "deadline"
    _, horizon, _, _, complete = planner._rollouts(observation, [plan()], [0], [1], time.perf_counter() - 1)
    assert horizon == 0 and not complete


def test_known_unaffordable_horizon_returns_policy_without_constructing_scenarios(observation):
    def forbidden_factory(*arguments):
        raise AssertionError("an unaffordable search must not create simulation Apps")

    planner = SampledPlanner(FixedPolicy(), factory=forbidden_factory, budget_ms=200,
                             config=PlannerConfig(require_calibration=False))
    planner._tick_cost_ewma = 0.01
    result = planner.act(observation, update_belief=False)
    assert result.plan == plan()
    assert result.diagnostics["fallback"] == "planning_budget_insufficient"


def test_invalid_candidate_does_not_shorten_other_candidates_horizon(observation):
    class InvalidFirstBatch(UpgradeBatch):
        def step(self, plans, n_ticks):
            result = super().step(plans, n_ticks)
            result["outcomes"][0] = {"accepted": False}
            return result

    planner = SampledPlanner(FixedPolicy(), factory=InvalidFirstBatch,
                             config=PlannerConfig(horizon_ticks=11, chunk_ticks=4,
                                                  decision_ticks=5, require_calibration=False))
    values, horizon, ticks, count, complete = planner._rollouts(
        observation, [plan(), plan()], [0, 1], [10], None)
    assert complete and horizon == 11 and ticks == 11 and count == 2
    assert values[0][10] is None and values[1][10] is not None


def test_scenarios_are_distinct_for_paired_uncertainty():
    belief = PublicBelief(seed=8)
    assert len(set(belief.scenario_seeds(4))) == 4


def test_belief_reports_prediction_error_before_reweighting_to_the_target(observation):
    class Forecast:
        def __init__(self, observation, seeds):
            self.observation = copy.deepcopy(observation)

        def step(self, plans, ticks):
            predictions = [copy.deepcopy(self.observation), copy.deepcopy(self.observation)]
            predictions[0]["stations"][0]["queue"] = ["Circle"]
            predictions[1]["stations"][0]["queue"] = ["Circle"] * 21
            return {"observations": predictions}

    belief = PublicBelief(particles=2, factory=Forecast)
    belief.update(observation)
    following = copy.deepcopy(observation)
    following["tick"] = 1
    belief.update(following, plan())
    # Station errors averaged over two stations: 0.5 and 10.5, with prior
    # weights 0.5/0.5. Selecting the best particle would hide the actual error.
    assert belief.diagnostics["queue_mae"] == pytest.approx(5.5)


def test_partial_high_return_is_never_selected(observation):
    class IncompletePlanner(SampledPlanner):
        def candidate_plans(self, *arguments):
            return [plan(), plan(), plan([{"type": "set_line", "line": 0,
                                          "stops": [1, 2], "closed": False}])]

        def _rollouts(self, observation, candidates, ids, seeds, deadline):
            return {index: {seeds[0]: 1000 if index == 2 else 0} for index in ids}, 1, 3, 3, False

    planner = IncompletePlanner(FixedPolicy(), config=PlannerConfig(require_calibration=False))
    result = planner.act(observation, update_belief=False)
    assert result.plan == plan()
    assert not result.diagnostics["improved_reference"]


def test_random_value_head_is_disabled_by_default():
    assert not PlannerConfig().use_value


def test_model_recurrence_and_mc_update_use_complete_returns(observation):
    import torch
    from minimetro_agent.model import NeuralPolicy, ObjectPolicyValue
    from minimetro_agent.training import fit_episode
    torch.set_num_threads(1)
    torch.manual_seed(5)
    model = ObjectPolicyValue()
    policy = NeuralPolicy(model, seed=2)
    decision = policy.act(observation)
    assert not torch.equal(policy.hidden, model.initial_state())
    before = {key: value.detach().clone() for key, value in model.state_dict().items()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    trace = [{"observation": observation, "decision": decision, "reward": 5.0, "teacher": None}]
    result = fit_episode(model, optimizer, trace, terminal=False)
    assert result["optimizer_steps"] == 0
    assert all(torch.equal(value, before[key]) for key, value in model.state_dict().items())
    result = fit_episode(model, optimizer, trace, terminal=True)
    assert result["value_samples"] == 1 and result["optimizer_steps"] == 1
    assert any(not torch.equal(value, before[key]) for key, value in model.state_dict().items())


def test_actual_native_engine_when_binding_is_installed():
    from minimetro_agent.native import NativeBatch, native_module
    try:
        native_module()
    except RuntimeError:
        pytest.skip("native Rust binding is not built")
    batch = NativeBatch([42, 43])
    before = batch.observe()
    result = batch.step([plan(), plan()], [12, 24])
    assert result["executed_ticks"] == [12, 24]
    assert [value["tick"] - old["tick"] for value, old in zip(result["observations"], before)] == [12, 24]
    public = result["observations"][0]
    scenarios = NativeBatch.scenarios(public, [10, 11])
    assert len(scenarios.observe()) == 2
    assert "seed" not in public
