"""Behavioral contracts for the policy, replay and public teacher."""
from copy import deepcopy

import pytest
import torch
from minimetro_agent.contracts import Decision, plan
from minimetro_agent.features.plans import as_plan, commands, family, object_key, plan_catalog
from minimetro_agent.learning.ppo import advantage_targets, transition_reward
from minimetro_agent.learning.recurrent import sequence_scores
from minimetro_agent.policy.loading import (
    ModelConfig,
    NeuralPolicy,
    build_model,
)
from minimetro_agent.runtime.collection import play_episode, step_decisions
from minimetro_agent.runtime.training import TrainConfig
from reference_catalog import public_valid


def observation(tick=0):
    return {"tick": tick, "score": 0, "elapsed_seconds": tick / 60, "terminal": False,
            "stations": [{"id": 1, "x": -100, "y": -100, "shape": "Circle", "queue": []},
                         {"id": 2, "x": 100, "y": 100, "shape": "Square", "queue": ["Circle"]},
                         {"id": 3, "x": 200, "y": 100, "shape": "Triangle", "queue": []},
                         {"id": 4, "x": 300, "y": -100, "shape": "Circle", "queue": []}],
            "lines": [{"index": 0, "stops": [1, 2, 3], "closed": True},
                      {"index": 1, "stops": [3, 4], "closed": False}],
            "trains": [{"id": 7, "line": 0, "carriages": 0}],
            "stock": {"locomotives": 1, "carriages": 1, "unlocked_lines": 2, "tunnels": 3}}


def model():
    torch.set_num_threads(1)
    torch.manual_seed(71)
    return build_model(ModelConfig(width=16, graph_layers=2, architecture_version=7))


def test_plan_grammar_can_release_resources_and_reconfigure_atomically():
    visible = observation()
    catalog = plan_catalog(visible, limit=256)
    assert all(public_valid(visible, commands(item)) for item in catalog)
    assert any(family(item) == "clear" and not commands(item)[0]["stops"] for item in catalog)
    assert any(family(item) == "route_fleet" and len(commands(item)) == 2 for item in catalog)
    assert any(family(item) == "transfer_stop" for item in catalog)
    assert {item["duration"] for item in catalog if family(item) == "wait"} == {1, 2, 4}
    assert all(not action.get("closed") or len(action.get("stops", [])) >= 3
               for item in catalog for action in commands(item) if action["type"] == "set_line")
    assert catalog == plan_catalog(visible, limit=256)


def test_joint_distribution_is_normalized_and_balanced_over_objects():
    network = model()
    visible = observation()
    catalog = network.candidates(visible)
    prior = network.exploration_prior(catalog)
    groups = {}
    for index, item in enumerate(catalog):
        groups.setdefault(family(item), {}).setdefault(object_key(item), []).append(index)
    for objects in groups.values():
        for indices in objects.values():
            assert float(prior[indices].sum()) == pytest.approx(1 / len(groups) / len(objects))
    logits, _, _ = network(visible, catalog)
    assert float(logits.detach().exp().sum()) == pytest.approx(1.0, abs=1e-6)
    logits.logsumexp(0).backward()
    assert all(torch.isfinite(parameter.grad).all() for parameter in network.parameters() if parameter.grad is not None)


def test_likelihoods_replay_with_action_outcome_context():
    network = model()
    policy = NeuralPolicy(network, seed=13, exploration=.05)
    trace = []
    for index in range(5):
        before, after = observation(index * 60), observation((index + 1) * 60)
        policy.hold_until = -1
        decision = policy.act(before)
        after["score"] = index + 1
        policy.observe_transition(before, decision, after, {"accepted": index % 2 == 0}, 60)
        trace.append({"observation": before, "next_observation": after, "decision": decision,
                      "reward": 1, "executed_ticks": 60, "teacher": None})
    logits, values = sequence_scores(network, [{"trace": trace, "start": 2, "items": trace[2:]}])
    for score, value, item in zip(logits, values, trace[2:]):
        frozen = item["decision"].training
        mixture = .95 * score.softmax(0) + .05 * network.exploration_prior(frozen["catalog"])
        assert float(mixture[frozen["action_index"]].detach().log()) == pytest.approx(frozen["log_probability"], abs=2e-6)
        assert float(value.detach()) == pytest.approx(frozen["value"], abs=2e-6)


def test_refused_plans_are_masked_until_public_state_changes_or_cooldown_expires(monkeypatch):
    network = model()
    visible = observation()
    choices = [{"type": "plan", "actions": [{"type": "wait"}], "family": "wait", "duration": 1},
               {"type": "plan", "actions": [{"type": "set_line", "line": 0, "stops": [1, 2]}],
                "family": "remove", "duration": 1}]
    monkeypatch.setattr(network, "candidates", lambda _: choices)
    policy = NeuralPolicy(network)
    following = {**visible, "tick": 60}
    refused = Decision(as_plan(choices[1]))
    policy.observe_transition(visible, refused, following, {"accepted": False}, 60)
    assert policy.available_candidates(following) == choices[:1]
    jittered = deepcopy(following)
    jittered["stations"][0]["x"] += .25
    jittered["stations"][1]["y"] -= .25
    assert policy.available_candidates(jittered) == choices[:1]
    fork = policy.fork()
    fork.reset()
    assert fork.available_candidates(following) == choices
    assert policy.available_candidates(following) == choices[:1]
    changed = deepcopy(following)
    changed["stock"]["tunnels"] += 1
    assert policy.available_candidates(changed) == choices
    policy.observe_transition(visible, refused, following, {"accepted": False}, 60)
    assert policy.available_candidates({**visible, "tick": 240}) == choices
    # Inference records the filtered distribution, so PPO need not recreate
    # a hidden mutable cache to reproduce the behavior probability.
    policy.observe_transition(visible, refused, following, {"accepted": False}, 60)
    decision = policy.act(following)
    assert decision.training["catalog"] == choices[:1]
    assert decision.training["log_probability"] == pytest.approx(0.)


def test_duration_aware_gae_has_consistent_terminal_and_bootstrap_targets():
    advantages, returns = advantage_targets([1, 2], [0, 0], terminal=False, bootstrap_value=4,
                                            gamma=.5, gae_lambda=1, durations=[2, 1])
    assert returns == [2, 4] and advantages == returns
    with pytest.raises(ValueError, match="durations"):
        advantage_targets([1], [0], terminal=True, bootstrap_value=0, durations=[float("nan")])


def test_option_applies_commands_once_and_interrupts_on_public_station_spawn():
    class Engine:
        def __init__(self):
            self.state = observation()
            self.calls = []

        def step(self, plans, ticks):
            self.calls.append(plans[0])
            self.state = deepcopy(self.state)
            self.state["tick"] += ticks[0]
            self.state["score"] += 2
            if self.state["tick"] == 120:
                self.state["stations"].append({"id": 9, "shape": "Square", "queue": []})
            return {"observations": [self.state], "outcomes": [{"accepted": True}]}
    engine = Engine()
    command = plan({"type": "deploy_train", "line": 0})
    result = step_decisions(engine, [engine.state], [Decision(command, {"duration": 4})], [240], 60)
    assert engine.calls == [command, plan()]
    assert result["executed_ticks"] == [120]
    assert result["reward_segments"] == [[{"offset_ticks": 0, "reward": 2}, {"offset_ticks": 60, "reward": 2}]]
    assert transition_reward({"reward_segments": result["reward_segments"][0]}, TrainConfig()) == 4


def test_refused_option_ends_while_other_slots_keep_their_holds():
    class Engine:
        ticks = [0, 0]

        def step(self, plans, ticks):
            self.ticks = [before + duration for before, duration in zip(self.ticks, ticks)]
            states = [{**observation(), "tick": tick} for tick in self.ticks]
            return {"observations": states, "outcomes": [{"accepted": False}, {"accepted": True}]}

    option = Decision(plan({"type": "deploy_train", "line": 0}), {"duration": 4})
    result = step_decisions(Engine(), [observation(), observation()], [option, option], [240, 240], 60)
    assert result["executed_ticks"] == [60, 240]
    assert [len(segments) for segments in result["reward_segments"]] == [1, 4]




def test_value_gate_uses_the_actual_continuation_mode_and_discount():
    from minimetro_agent.runtime.planner import continuation_value_valid
    calibration = {"validated": True, "deterministic": True}
    assert not continuation_value_valid(calibration)
    calibration["stochastic"] = {"validated": True, "deterministic": False, "gamma": .99}
    assert not continuation_value_valid(calibration)
    assert continuation_value_valid(calibration, allow_discount=True)
    calibration["stochastic"]["gamma"] = 1.
    assert continuation_value_valid(calibration)




def test_rebuilds_prefix_after_weights_change():
    network = model()
    _, trace = play_episode(NeuralPolicy(network, seed=5), seed=42, max_ticks=360)
    with torch.no_grad():
        network.context_project[0].bias.add_(.2)
    chunks = [{"trace": trace, "start": len(trace) - 1, "items": trace[-1:]}]
    scores, _ = sequence_scores(network, chunks)
    hidden = network.initial_state()
    with torch.no_grad():
        for item in trace:
            training = item["decision"].training
            expected, _, hidden = network(item["observation"], training["catalog"], hidden,
                                          contexts=[training["context"]])
    torch.testing.assert_close(scores[0], expected)


def test_public_secret_fields_do_not_enter_features():
    network = model()
    visible = observation()
    secret = deepcopy(visible)
    secret.update(seed=999, rng=[23, 42], hidden_phase=.7)
    secret["stations"][0]["passenger_age"] = 500
    catalog = network.candidates(visible)
    a = network(visible, catalog)
    b = network(secret, catalog)
    for first, second in zip(a, b):
        torch.testing.assert_close(first, second)




















def test_online_search_refuses_policy_with_unsupported_state_reconstruction():
    from minimetro_agent.runtime.planner import SampledPlanner
    model = build_model(ModelConfig(width=8, graph_layers=0))
    with pytest.raises(ValueError, match="not supported"):
        SampledPlanner(NeuralPolicy(model))
