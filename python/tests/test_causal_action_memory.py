"""V5 remembers past public actions with roles, never the action being sampled."""
from copy import deepcopy

import pytest
import torch

from minimetro_agent.contracts import Decision, plan, public_observation
from minimetro_agent.episodes import record_feedback
from minimetro_agent.model import ModelConfig, NeuralPolicy, build_model
from minimetro_agent.ppo import current_prefix_memories, recurrent_workspace, sequence_scores

from test_public_information_gaps import pending_transfer_witness  # noqa: F401


@pytest.fixture
def network():
    torch.set_num_threads(1)
    torch.manual_seed(71)
    return build_model(ModelConfig(width=16, graph_layers=1, architecture_version=5,
                                   shaping_coefficient=0.0)).eval()


def scene(tick=0):
    return {"tick": tick, "elapsed_seconds": tick / 60, "score": tick / 60, "terminal": False,
            "stations": [
                {"id": 1, "x": -120., "y": -80., "shape": "Circle", "queue": ["Square"],
                 "pressure": .1, "interchange": False},
                {"id": 2, "x": 80., "y": 30., "shape": "Square", "queue": [],
                 "pressure": 0., "interchange": False},
                {"id": 3, "x": 160., "y": 70., "shape": "Triangle", "queue": ["Circle"],
                 "pressure": .2, "interchange": False}],
            "lines": [{"index": 0, "stops": [1, 2, 3], "closed": False},
                      {"index": 1, "stops": [1, 3], "closed": False}],
            "trains": [{"id": 11, "line": 0, "x": -100., "y": -50., "angle": 0.,
                        "carriages": 1, "passengers": []},
                       {"id": 22, "line": 0, "x": 140., "y": 60., "angle": 0.,
                        "carriages": 1, "passengers": []}],
            "stock": {"locomotives": 1, "carriages": 1, "tunnels": 3,
                      "interchanges": 1, "unlocked_lines": 2}}


def candidate(actions, family, duration=1):
    return {"type": "plan", "actions": actions, "family": family,
            "duration": duration, "grammar_version": 1}


def choices():
    return [candidate([{"type": "wait"}], "wait"),
            candidate([{"type": "move_train", "train": 11, "line": 1}], "move_train"),
            candidate([{"type": "move_carriage", "train": 11, "target": 22}], "move_carriage"),
            candidate([{"type": "install_interchange", "station": 2}], "install_interchange")]


def public_history(before, previous):
    return {"schema_version": 2, "transition": [0.0] * 32,
            "previous_observation": public_observation(before), "previous_candidate": deepcopy(previous)}


def relabel_observation(observation, station_ids, train_ids):
    result = deepcopy(observation)
    for station in result["stations"]:
        station["id"] = station_ids[station["id"]]
    for line in result["lines"]:
        line["stops"] = [station_ids[identity] for identity in line["stops"]]
    for train in result["trains"]:
        train["id"] = train_ids[train["id"]]
    return result


def relabel_candidate(value, station_ids, train_ids):
    result = deepcopy(value)
    for action in result["actions"]:
        for name in ("train", "target"):
            if name in action:
                action[name] = train_ids[action[name]]
        if "station" in action:
            action["station"] = station_ids[action["station"]]
        if "stops" in action:
            action["stops"] = [station_ids[identity] for identity in action["stops"]]
    return result


def collected_trace(network, monkeypatch, count=5):
    policy = NeuralPolicy(network, seed=13, exploration=.17, retain_inputs=True)
    monkeypatch.setattr(policy, "available_candidates", lambda observation: choices())
    observations = [scene(index * 60) for index in range(count + 1)]
    trace = []
    for index in range(count):
        before, following = observations[index:index + 2]
        decision = policy.act(before)
        outcome = {"accepted": index % 2 == 0}
        record_feedback(policy, before, decision, following, outcome, 60)
        trace.append({"observation": before, "next_observation": following, "decision": decision,
                      "reward": 1.0, "executed_ticks": 60, "teacher": None})
    return trace


def unroll_prefix(network, trace, end):
    hidden = network.initial_state()
    with torch.no_grad():
        for row in trace[:end]:
            training = row["decision"].training
            _, _, hidden = network(row["observation"], training["catalog"], hidden,
                                    contexts=[training["context"]])
    return hidden


def test_public_transfer_witness_is_disambiguated_by_causal_memory(network, pending_transfer_witness):
    witness = pending_transfer_witness
    assert witness["after_a"]["observations"] == witness["after_b"]["observations"]
    assert witness["future_a"]["observations"] != witness["future_b"]["observations"]
    contexts = []
    for name in ("a", "b"):
        policy = NeuralPolicy(network)
        previous = candidate(witness[name]["actions"], "move_train")
        decision = Decision(plan(previous["actions"]), training={"catalog": [previous], "action_index": 0})
        branch = witness["after_" + name]
        policy.observe_transition(witness["before"], decision, branch["observations"][0], branch["outcomes"][0], 60)
        contexts.append(policy.context)
    assert contexts[0]["transition"] == contexts[1]["transition"]
    assert contexts[0]["previous_candidate"] != contexts[1]["previous_candidate"]
    current = witness["after_a"]["observations"][0]
    with torch.no_grad():
        pooled = network.encode_batch([current, current], contexts=contexts)[2]
    assert not torch.allclose(pooled[0], pooled[1], atol=1e-7, rtol=1e-7)


def test_reversed_train_roles_have_distinct_v5_embeddings_while_v4_stays_unchanged(network):
    observation = scene()
    forward = candidate([{"type": "move_carriage", "train": 11, "target": 22}], "move_carriage")
    backward = candidate([{"type": "move_carriage", "train": 22, "target": 11}], "move_carriage")
    with torch.no_grad():
        encoded = network.encode_batch([observation])
        embeddings = network.plan_embeddings([observation], [[forward, backward]], encoded)[0]
    assert not torch.allclose(embeddings[0], embeddings[1], atol=1e-7, rtol=1e-7)
    torch.manual_seed(71)
    v4 = build_model(ModelConfig(width=16, graph_layers=1, architecture_version=4)).eval()
    assert not any("operand_project" in name or "previous_action_project" in name for name in v4.state_dict())
    with torch.no_grad():
        old = v4.plan_embeddings([observation], [[forward, backward]], v4.encode_batch([observation]))[0]
    torch.testing.assert_close(old[0], old[1], atol=1e-7, rtol=1e-7)


def test_train_and_station_relabeling_preserves_history_and_current_action_scores(network):
    before, current = scene(), scene(60)
    previous = candidate([{"type": "move_carriage", "train": 11, "target": 22},
                          {"type": "install_interchange", "station": 1}], "move_carriage")
    current_choices = choices() + [candidate([{"type": "set_line", "line": 1,
                                               "stops": [3, 1, 2], "closed": False}], "reorder")]
    history = public_history(before, previous)
    stations, trains = {1: 903, 2: 17, 3: 202}, {11: 730, 22: 19}
    renamed = relabel_observation(current, stations, trains)
    renamed_history = public_history(relabel_observation(before, stations, trains),
                                     relabel_candidate(previous, stations, trains))
    renamed_choices = [relabel_candidate(value, stations, trains) for value in current_choices]
    with torch.no_grad():
        first = network(current, current_choices, contexts=[history])
        second = network(renamed, renamed_choices, contexts=[renamed_history])
    for actual, expected in zip(second, first):
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)


def test_sampling_different_current_actions_cannot_change_the_same_root_memory(network, monkeypatch):
    before, current = scene(), scene(60)
    previous = choices()[2]
    history = public_history(before, previous)
    catalog = choices()[:2]
    policies = [NeuralPolicy(network, seed=seed, exploration=1.0) for seed in (1, 2)]
    for policy in policies:
        policy.context = deepcopy(history)
        monkeypatch.setattr(policy, "available_candidates", lambda observation: catalog)
    decisions = NeuralPolicy.act_batch(policies, [current, current])
    assert decisions[0].plan != decisions[1].plan
    torch.testing.assert_close(policies[0].hidden, policies[1].hidden, atol=1e-7, rtol=1e-7)
    assert decisions[0].training["value"] == pytest.approx(decisions[1].training["value"], abs=1e-7)
    for policy, decision in zip(policies, decisions):
        assert policy.context == decision.training["context"] == history
        assert decision.training["context"]["previous_candidate"] == previous


def test_feedback_owns_immutable_public_history_and_complete_previous_plan(network):
    before, following = scene(), scene(60)
    previous = candidate([{"type": "move_train", "train": 11, "line": 1},
                          {"type": "install_interchange", "station": 2}], "route_fleet", duration=4)
    policy = NeuralPolicy(network)
    decision = Decision(plan(previous["actions"]), training={"catalog": [previous], "action_index": 0})
    policy.observe_transition(before, decision, following, {"accepted": True}, 60)
    frozen = deepcopy(policy.context)
    assert frozen["previous_candidate"] == previous and frozen["previous_candidate"]["duration"] == 4
    before["stations"][0]["queue"].append("Triangle")
    previous["actions"][0]["train"] = 999
    assert policy.context == frozen
    fork = policy.fork()
    fork.context["previous_candidate"]["actions"][0]["train"] = 888
    assert policy.context == frozen
    policy.reset()
    assert policy.context == [0.0] * 32 and policy.last_candidate is None


@pytest.mark.parametrize("start", [0, 2])
def test_frozen_collection_likelihood_matches_ppo_with_causal_context(network, monkeypatch, start):
    trace = collected_trace(network, monkeypatch)
    chunks = [{"trace": trace, "start": start, "items": trace[start:]}]
    with network.cached_features():
        logits, values = sequence_scores(network, chunks, burn_in=0)
    for scores, value, row in zip(logits, values, trace[start:]):
        frozen = row["decision"].training
        epsilon = frozen["exploration"]
        mixture = (1 - epsilon) * scores.softmax(0) + epsilon * network.exploration_prior(frozen["catalog"])
        assert float(mixture[frozen["action_index"]].log().detach()) == pytest.approx(
            frozen["log_probability"], abs=2e-6)
        assert float(value.detach()) == pytest.approx(frozen["value"], abs=2e-6)
    for index, row in enumerate(trace[1:], start=1):
        history = row["decision"].training["context"]
        prior = trace[index - 1]["decision"].training
        assert history["previous_observation"] == public_observation(trace[index - 1]["observation"])
        assert history["previous_candidate"] == prior["catalog"][prior["action_index"]]


def test_prefix_memory_rebuilds_after_weight_mutation_inside_the_same_cache_scope(network, monkeypatch):
    trace = collected_trace(network, monkeypatch)
    end = 4
    with network.cached_features(), recurrent_workspace(network):
        before = current_prefix_memories(network, [(trace, end)])[0].clone()
        torch.testing.assert_close(before, unroll_prefix(network, trace, end), atol=2e-6, rtol=2e-6)
        with torch.no_grad():
            network.previous_action_project[0].weight.add_(.15)
        after = current_prefix_memories(network, [(trace, end)])[0]
        assert not torch.allclose(before, after, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(after, unroll_prefix(network, trace, end), atol=2e-6, rtol=2e-6)
        # Collected hidden states are stale under the changed parameters and
        # must not be accepted as current recurrent prefixes.
        for row in trace:
            row["decision"].training["hidden"].fill_(999.0)
        refreshed = current_prefix_memories(network, [(trace, end)])[0]
        torch.testing.assert_close(refreshed, after)
