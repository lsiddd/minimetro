"""Plan-conditioned Q values, frozen Peng/Watkins returns and selected-only SGD."""
from copy import deepcopy
from types import SimpleNamespace
import math

import pytest
import torch

from minimetro_agent.contracts import plan
from minimetro_agent.episodes import option_safe_prefixes, play_episode, record_feedback
from minimetro_agent.model import ModelConfig, NeuralPolicy, build_model, load_policy, model_payload, policy_for_model
from minimetro_agent.pqn import (EpsilonClock, QPolicy, fit_q_batch, frozen_targets, inverse_value_transform,
                                 q_lambda_targets, value_transform)
from minimetro_agent.ppo import sequence_scores


def network():
    torch.set_num_threads(1)
    torch.manual_seed(31)
    return build_model(ModelConfig(architecture_version=6, width=8, graph_layers=1, shaping_coefficient=0.)).eval()


def scene(tick=0):
    return {"tick": tick, "score": 0., "elapsed_seconds": tick / 60,
            "stations": [{"id": 1, "x": 0., "y": 0., "shape": "Circle", "queue": [], "pressure": 0.},
                         {"id": 2, "x": 100., "y": 0., "shape": "Square", "queue": [], "pressure": 0.}],
            "lines": [{"index": 0, "stops": [1, 2], "closed": False},
                      {"index": 1, "stops": [2, 1], "closed": False}],
            "trains": [{"id": 17, "line": 0, "x": 20., "y": 0., "angle": 0., "carriages": 0}],
            "stock": {"unlocked_lines": 2, "locomotives": 0}}


def choices():
    return [{"type": "plan", "actions": [{"type": "wait"}], "family": "wait", "duration": duration,
             "grammar_version": 1} for duration in (1, 4)] + [
        {"type": "plan", "actions": [{"type": "move_train", "train": 17, "line": 1}],
         "family": "move_train", "duration": 1, "grammar_version": 1}]


def trace_fixture(model, monkeypatch, count=5):
    monkeypatch.setattr(model, "candidates", lambda observation: choices())
    policy, trace = QPolicy(model, seed=13, exploration=.2), []
    for index in range(count):
        before, following = scene(index * 240), scene((index + 1) * 240)
        decision = policy.act(before)
        record_feedback(policy, before, decision, following, {"accepted": True}, 240)
        trace.append({"observation": before, "next_observation": following, "decision": decision,
                      "reward": float(index == count - 1), "executed_ticks": 240, "teacher": None})
    return trace


def learner_config(**overrides):
    return SimpleNamespace(**{**dict(gamma=1., shaping_coefficient=0., decision_ticks=60, q_lambda=.95,
                                    q_trace="peng", q_epochs=1, sequence_length=4, minibatch_size=8, burn_in=0),
                              **overrides})


def test_value_transform_round_trip_monotonicity_and_zero_gradient_are_finite():
    values = torch.tensor([-1e6, -1000., -1., 0., 1., 1000., 1e6], dtype=torch.float64, requires_grad=True)
    transformed = value_transform(values)
    assert (transformed[1:] > transformed[:-1]).all()
    decoded = inverse_value_transform(transformed)
    torch.testing.assert_close(decoded, values, atol=1e-8, rtol=1e-12)
    decoded.sum().backward()
    torch.testing.assert_close(values.grad, torch.ones_like(values), atol=1e-12, rtol=1e-12)


def test_frozen_peng_targets_match_equation19_and_watkins_is_an_explicit_ablation():
    arguments = dict(rewards=[1., 2., 3.], maxima=[10., 20., 30.], terminal=True, bootstrap_value=999.)
    assert q_lambda_targets(**arguments, q_lambda=0.) == [21., 32., 3.]
    assert q_lambda_targets(**arguments, q_lambda=1.) == [6., 5., 3.]
    assert q_lambda_targets(**arguments, q_lambda=.5) == [20.25, 18.5, 3.]
    assert q_lambda_targets(**arguments, q_lambda=1., q_trace="watkins",
                            greedy_actions=[True, False, True]) == [21., 5., 3.]


def test_q_targets_respect_elapsed_duration_terminal_and_safe_boundary():
    assert q_lambda_targets([1., 2.], [3., 4.], terminal=True, bootstrap_value=999.,
                            gamma=.5, q_lambda=.25, durations=[2., .5]) == [1.96875, 2.]
    assert q_lambda_targets([1., 2.], [3., 4.], terminal=False, bootstrap_value=7., q_lambda=1.) == [10., 9.]
    # Explicit lambda=0 means one-step targets even for a zero-tick public command.
    assert q_lambda_targets([1., 2.], [3., 4.], terminal=True, bootstrap_value=None,
                            q_lambda=0., durations=[0., 1.]) == [5., 2.]


@pytest.mark.parametrize("overrides", [{"bootstrap_value": None}, {"bootstrap_value": float("nan")},
                                       {"durations": [-1.]}, {"gamma": 1.1}, {"q_trace": "unknown"}])
def test_invalid_q_target_inputs_are_rejected(overrides):
    arguments = dict(rewards=[1.], maxima=[3.], terminal=False, bootstrap_value=7.)
    arguments.update(overrides)
    with pytest.raises(ValueError):
        q_lambda_targets(**arguments)


def test_q_model_emits_raw_scalar_returns_and_final_feature_layernorm():
    model = network()
    assert isinstance(model.q_head[-2], torch.nn.LayerNorm)
    assert not hasattr(model, "family_head") and not hasattr(model, "value_head")
    with torch.no_grad():
        model.q_head[-1].weight.zero_()
        model.q_head[-1].bias.fill_(2.)
        values, maximum, _ = model(scene(), choices())
    expected = inverse_value_transform(torch.tensor(2.)).item()
    torch.testing.assert_close(values, torch.full_like(values, expected))
    assert expected > 1 and float(values.sum()) > 1
    assert float(maximum) == pytest.approx(expected)
    assert float(values.logsumexp(0)) != pytest.approx(0.)


def test_raw_q_values_are_invariant_to_candidate_catalog_permutation():
    model, actions = network(), choices()
    permutation = [2, 0, 1]
    with torch.no_grad():
        first = model(scene(), actions)
        second = model(scene(), [actions[index] for index in permutation])
    torch.testing.assert_close(second[0], first[0][permutation], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(second[1:], first[1:], atol=1e-6, rtol=1e-6)


def test_shared_epsilon_clock_counts_actual_decisions_and_holds_do_not_advance_it(monkeypatch):
    model = network()
    monkeypatch.setattr(model, "candidates", lambda observation: choices()[1:2])
    clock = EpsilonClock(1., .1, 3)
    policy = QPolicy(model, exploration_clock=clock)
    first = policy.act(scene())
    assert first.training["epsilon_decision"] == 0 and first.training["exploration"] == 1.
    policy.confirm_previous(scene(60), plan())
    assert policy.act(scene(60)).diagnostics["holding"] and clock.decisions == 1
    other = QPolicy(model, exploration_clock=clock)
    second = other.act(scene())
    assert second.training["epsilon_decision"] == 1 and second.training["exploration"] == pytest.approx(.7)
    fork = other.fork()
    assert isinstance(fork, QPolicy) and fork.exploration_clock is not clock
    assert fork.exploration_clock.next() == pytest.approx(.4) and clock.decisions == 2


def test_value_uses_actual_available_catalog_after_rejection_without_sampling(monkeypatch):
    model, actions = network(), choices()
    monkeypatch.setattr(model, "candidates", lambda observation: actions)

    def score(observations, catalogs, hidden=None, **kwargs):
        values = [torch.tensor([99. if row["family"] == "move_train" else 1. for row in catalog]) for catalog in catalogs]
        return values, torch.stack([row.max() for row in values]), model.initial_state(len(observations))

    monkeypatch.setattr(model, "forward_batch", score)
    clock, policy = EpsilonClock(1., .1, 100), QPolicy(model, seed=7)
    policy.exploration_clock = clock
    policy.remember_rejection(scene(), model.candidate_plan(actions[-1]))
    previous_rng, previous_hidden = deepcopy(policy.rng.bit_generator.state), policy.hidden.clone()
    assert policy.value(scene()) == 1.
    assert all(row["family"] == "wait" for row in policy.last_bootstrap["catalog"])
    assert policy.rng.bit_generator.state == previous_rng and clock.decisions == 0
    torch.testing.assert_close(policy.hidden, previous_hidden, atol=0, rtol=0)
    decision = policy.act(scene())
    assert decision.training["value"] == 1. and len(decision.training["catalog"]) == 2


def test_epsilon_behavior_records_the_actual_grammar_mixture(monkeypatch):
    model, actions = network(), choices()
    monkeypatch.setattr(model, "candidates", lambda observation: actions)

    def score(observations, catalogs, hidden=None, **kwargs):
        values = [torch.tensor([-2., 1., 5.]) for _ in catalogs]
        return values, torch.tensor([5.] * len(catalogs)), model.initial_state(len(catalogs))

    monkeypatch.setattr(model, "forward_batch", score)
    for seed in range(20):
        policy = QPolicy(model, seed=seed, exploration=.2)
        row = policy.act(scene()).training
        probability = [.05, .05, .9][row["action_index"]]
        assert row["log_probability"] == pytest.approx(math.log(probability), abs=1e-7)
        assert row["q_greedy_index"] == 2 and row["value"] == 5.


def test_selected_only_sgd_matches_full_catalog_chosen_q_and_gradients(monkeypatch):
    model = network()
    trace = trace_fixture(model, monkeypatch)
    reference = deepcopy(model)
    chunks = [{"trace": trace, "start": 0, "items": trace}]
    full, _ = sequence_scores(model, chunks, 0)
    chosen, _ = sequence_scores(reference, chunks, 0, selected_only=True)
    full_values = torch.stack([row[item["decision"].training["action_index"]] for row, item in zip(full, trace)])
    selected_values = torch.stack([row[0] for row in chosen])
    torch.testing.assert_close(selected_values, full_values, atol=2e-6, rtol=2e-6)
    value_transform(full_values).square().mean().backward()
    value_transform(selected_values).square().mean().backward()
    for (name, parameter), (_, expected) in zip(reference.named_parameters(), model.named_parameters()):
        assert (parameter.grad is None) == (expected.grad is None), name
        if parameter.grad is not None:
            torch.testing.assert_close(parameter.grad, expected.grad, atol=3e-6, rtol=3e-5, msg=name)


def test_bootstrap_catalog_evidence_is_frozen_and_bound_to_the_safe_root():
    model = network()
    metric, trace = play_episode(QPolicy(model, seed=7, exploration=.2), seed=42, max_ticks=600)
    traces, metrics, _ = option_safe_prefixes([trace], [metric], cap=600, decision_ticks=60, model=model)
    assert traces[0] and metrics[0]["bootstrap_evidence"]["catalog"]
    first = frozen_targets(traces[0], metrics[0], learner_config())
    with torch.no_grad():
        model.q_head[-1].bias.add_(10.)
    assert frozen_targets(traces[0], metrics[0], learner_config()) == first
    broken = deepcopy(metrics[0])
    broken["bootstrap_evidence"]["observation"]["tick"] += 1
    with pytest.raises(ValueError, match="different public root"):
        frozen_targets(traces[0], broken, learner_config())
    broken = deepcopy(metrics[0])
    broken["bootstrap_evidence"]["q_values"][0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        frozen_targets(traces[0], broken, learner_config())


def test_next_maximum_cannot_be_attached_to_an_unrelated_public_root(monkeypatch):
    model = network()
    trace = trace_fixture(model, monkeypatch)
    trace[1]["observation"]["score"] += 1
    with pytest.raises(ValueError, match="next public root"):
        frozen_targets(trace, {"terminal": True}, learner_config())


def test_fit_uses_only_selected_candidate_and_never_changes_frozen_targets(monkeypatch):
    model = network()
    trace = trace_fixture(model, monkeypatch)
    frozen = deepcopy([(row["decision"].training["q_values"], row["decision"].training["value"]) for row in trace])
    calls = []
    original = model.score_batch

    def selected(observations, catalogs, encoded, hidden):
        calls.extend(map(len, catalogs))
        return original(observations, catalogs, encoded, hidden)

    monkeypatch.setattr(model, "score_batch", selected)
    update = fit_q_batch(model, torch.optim.AdamW(model.parameters(), lr=.001), [trace], [{"terminal": True}], learner_config())
    assert update["optimizer_steps"] > 0 and update["teacher_samples"] == 0
    assert calls and set(calls) == {1}
    assert frozen == [(row["decision"].training["q_values"], row["decision"].training["value"]) for row in trace]


def test_model_loading_dispatches_q_policy_and_base_actor_refuses_q_models(tmp_path):
    model = network()
    with pytest.raises(ValueError, match="requires QPolicy"):
        NeuralPolicy(model)
    assert isinstance(policy_for_model(model), QPolicy)
    path = tmp_path / "q.pt"
    torch.save({"schema_version": 1, **model_payload(model)}, path)
    policy, _ = load_policy(path, seed=7)
    assert isinstance(policy, QPolicy)
    with torch.no_grad():
        original = model(scene(), choices())
        loaded = policy.model(scene(), choices())
    torch.testing.assert_close(loaded, original, atol=0, rtol=0)
