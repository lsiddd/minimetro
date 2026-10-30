"""Deferred learned-model/native checks: do not run during isolated training.

Prepared for the next explicit CPU release. No learning updates are performed.
"""
from copy import deepcopy

import pytest
import torch

from minimetro_agent.contracts import public_observation
from minimetro_agent.episodes import record_feedback, step_decisions
from minimetro_agent.model import ModelConfig, NeuralPolicy, build_model
from minimetro_agent.native import NativeBatch
from minimetro_agent.one_option import OneOptionConfig, OneOptionPlanner

from test_one_option_planner_pure import FakeBelief, forbidden, observation


def model():
    torch.set_num_threads(1)
    torch.manual_seed(71)
    return build_model(ModelConfig(width=8, graph_layers=1, architecture_version=4,
                                   shaping_coefficient=0.)).eval()


@pytest.mark.parametrize("deterministic", [False, True])
def test_real_model_reference_only_preserves_actions_memory_rng_and_frozen_likelihood(monkeypatch, deterministic):
    network = model()
    first, second = NeuralPolicy(network, seed=13), NeuralPolicy(network, seed=13)
    wrapped = OneOptionPlanner(second, config=OneOptionConfig(candidates=1), factory=forbidden)
    monkeypatch.setattr(wrapped, "_ensure_belief", forbidden)
    with NativeBatch([42]) as engine:
        current = engine.observe()[0]
        for _ in range(8):
            a, b = first.act(current, deterministic=deterministic), wrapped.act(current, deterministic=deterministic)
            assert a.plan == b.plan and a.diagnostics == b.diagnostics
            assert a.training["catalog"] == b.training["catalog"]
            assert a.training["log_probability"] == b.training["log_probability"]
            assert a.training["value"] == b.training["value"]
            assert first.rng.bit_generator.state == second.rng.bit_generator.state
            assert torch.equal(first.hidden, second.hidden)
            result = step_decisions(engine, [current], [a], [240], 60)
            following, outcome = result["observations"][0], result["outcomes"][0]
            elapsed = result["executed_ticks"][0]
            record_feedback(first, current, a, following, outcome, elapsed)
            record_feedback(wrapped, current, b, following, outcome, elapsed)
            assert first.context == second.context and first.rejected_plans == second.rejected_plans
            current = following


def test_batched_value_only_leaf_matches_the_actual_policy_value_and_does_not_advance_state():
    network = model()
    network.return_scale.fill_(37.)
    policies = [NeuralPolicy(network, seed=index) for index in range(3)]
    observations = [observation(index * 60) for index in range(3)]
    memories = [policy.hidden.clone() for policy in policies]
    rngs = [deepcopy(policy.rng.bit_generator.state) for policy in policies]
    wrapped = OneOptionPlanner(policies[0], config=OneOptionConfig(candidates=1))
    expected = [policy.value(obs) for policy, obs in zip(policies, observations)]
    actual = wrapped._leaf_values(observations, policies)
    assert actual == pytest.approx(expected, abs=2e-6, rel=2e-6)
    assert all(torch.equal(policy.hidden, hidden) for policy, hidden in zip(policies, memories))
    assert all(policy.rng.bit_generator.state == rng for policy, rng in zip(policies, rngs))


def test_actual_public_scenarios_stop_at_option_boundaries_and_keep_the_live_model_frozen():
    network = model()
    initial_weights = {name: value.clone() for name, value in network.state_dict().items()}
    policy = NeuralPolicy(network, seed=7)
    wrapped = OneOptionPlanner(policy, belief=FakeBelief(),
                               calibration={"validated": True, "deterministic": False, "gamma": 1.})
    try:
        with NativeBatch([42]) as engine:
            before = engine.observe()[0]
            decision = wrapped.act(before)
            assert decision.diagnostics["option_boundaries_complete"]
            assert decision.diagnostics["simulated_ticks"] == sum(decision.diagnostics["option_executed_ticks"])
            assert not decision.training
            assert decision.diagnostics["duration"] in (1, 2, 4)
            result = step_decisions(engine, [before], [decision], [240], 60)
            after = public_observation(result["observations"][0])
            record_feedback(wrapped, before, decision, after, result["outcomes"][0], result["executed_ticks"][0])
            assert policy.last_proposal == decision.plan
        assert all(torch.equal(value, initial_weights[name]) for name, value in network.state_dict().items())
    finally:
        wrapped.close()
