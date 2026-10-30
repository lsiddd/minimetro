"""Behavioral contracts for the v4 policy, replay and public teacher."""
from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch

from minimetro_agent.contracts import Decision, plan
from minimetro_agent.counterfactual import CounterfactualTeacher, PredictionCalibration, TeacherBudget
from minimetro_agent.episodes import play_episode, step_decisions
from minimetro_agent.hybrid import fit_hybrid, quantile_loss, replay_memory
from minimetro_agent.model import ModelConfig, NeuralPolicy, build_model, load_policy, model_payload
from minimetro_agent.native import NativeBatch
from minimetro_agent.plans import as_plan, commands, family, object_key, plan_catalog, public_valid
from minimetro_agent.ppo import advantage_targets, sequence_scores, teacher_loss, transition_reward, update_return_scale
from minimetro_agent.replay import DiverseReplay
from minimetro_agent.training import TrainConfig, train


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
    return build_model(ModelConfig(width=16, graph_layers=2, architecture_version=4))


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


def test_v4_likelihoods_replay_with_action_outcome_context():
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
    logits, values = sequence_scores(network, [{"trace": trace, "start": 2, "items": trace[2:]}], 2)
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
    assert transition_reward({"reward_segments": result["reward_segments"][0]}, TrainConfig(gamma=.5)) == 3


def test_calibration_penalizes_wrong_dynamics_despite_correct_score():
    calibration = PredictionCalibration()
    for _ in range(16):
        calibration.record(60, 0, 0, 0, predicted_states=[[0.] * 32] * 4, observed_state=[1.] * 32)
    assert calibration.confidence(60) < .001
    restored = PredictionCalibration()
    restored.load_state_dict(calibration.state_dict())
    assert restored.confidence(60) == calibration.confidence(60)


def test_value_gate_uses_the_actual_continuation_mode_and_discount():
    from minimetro_agent.planner import continuation_value_valid
    calibration = {"validated": True, "deterministic": True}
    assert not continuation_value_valid(calibration)
    calibration["stochastic"] = {"validated": True, "deterministic": False, "gamma": .99}
    assert not continuation_value_valid(calibration)
    assert continuation_value_valid(calibration, allow_discount=True)
    calibration["stochastic"]["gamma"] = 1.
    assert continuation_value_valid(calibration)


def test_soft_teacher_moves_probability_toward_supported_plan():
    network = model()
    policy = NeuralPolicy(network, seed=8)
    visible = observation()
    decision = policy.act(visible)
    catalog = decision.training["catalog"]
    target = [0.] * len(catalog)
    target[-1] = 1.
    item = {"observation": visible, "decision": decision,
            "teacher": {"kind": "comparison", "weight": 1., "catalog": catalog, "probabilities": target}}
    optimizer = torch.optim.SGD(network.parameters(), lr=.01)
    before = network(visible, catalog, contexts=[[0.] * 32])[0][-1].detach()
    loss, count = teacher_loss(network, [item])
    loss.backward()
    optimizer.step()
    after = network(visible, catalog, contexts=[[0.] * 32])[0][-1].detach()
    assert count == 1 and after > before
    item["teacher"]["weight"] = 0.
    assert teacher_loss(network, [item]) == (None, 0)


def test_v4_rebuilds_prefix_after_weights_change():
    network = model()
    _, trace = play_episode(NeuralPolicy(network, seed=5), seed=42, max_ticks=360)
    with torch.no_grad():
        network.context_project[0].bias.add_(.2)
    chunks = [{"trace": trace, "start": len(trace) - 1, "items": trace[-1:]}]
    scores, _ = sequence_scores(network, chunks, 0)
    hidden = network.initial_state()
    with torch.no_grad():
        for item in trace:
            training = item["decision"].training
            expected, _, hidden = network(item["observation"], training["catalog"], hidden,
                                          contexts=[training["context"]])
    torch.testing.assert_close(scores[0], expected)


def test_public_secret_fields_do_not_enter_v4_features():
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


def test_v4_checkpoint_and_all_return_heads_preserve_units(tmp_path):
    network = model()
    visible = observation()
    catalog = network.candidates(visible)
    hidden = network.initial_state()
    before = network.auxiliary([visible], [catalog[0]], hidden)
    optimizer = torch.optim.AdamW(network.parameters())
    update_return_scale(network, optimizer, [500, 1000])
    after = network.auxiliary([visible], [catalog[0]], hidden)
    for name in ("value_quantiles", "q_quantiles"):
        torch.testing.assert_close(before[name], after[name], rtol=1e-5, atol=1e-5)
    path = tmp_path / "model.pt"
    torch.save({"schema_version": 1, **model_payload(network)}, path)
    loaded, _ = load_policy(path, seed=8)
    assert loaded.model.config.architecture_version == 4
    assert NeuralPolicy(network, seed=8).act(visible).plan == loaded.act(visible).plan
    for name, tensor in network.state_dict().items():
        torch.testing.assert_close(tensor, loaded.model.state_dict()[name])


def test_quantile_regression_updates_toward_observed_returns():
    prediction = torch.zeros(2, 16, requires_grad=True)
    loss = quantile_loss(prediction, torch.tensor([[2., 4.], [3., 6.]]))
    loss.backward()
    assert torch.isfinite(loss) and (prediction.grad < 0).all()


def test_replay_roundtrip_retains_sampling_rng_and_rebuilds_memory(tmp_path):
    network = model()
    policy = NeuralPolicy(network, seed=5)
    metric, trace = play_episode(policy, seed=42, max_ticks=180)
    replay = DiverseReplay(tmp_path, capacity=4, seed=51)
    replay.add(trace, metric, policy_version=0)
    state = deepcopy(replay.state_dict())
    expected = replay.sample(5)
    restored = DiverseReplay(tmp_path, capacity=4)
    restored.load_state_dict(state)
    actual = restored.sample(5)
    assert [(row[0]["episode"], row[1]) for row in actual] == [(row[0]["episode"], row[1]) for row in expected]
    episode, _ = actual[0]
    memory = replay_memory(network, episode, len(episode["rows"]))
    direct = network.initial_state()
    with torch.no_grad():
        for row in episode["rows"]:
            encoded = network.encode_batch([row["observation"]], contexts=[row["context"]])
            direct = network.memory(encoded[2], direct)
    torch.testing.assert_close(memory, direct)


def test_replay_revised_episode_does_not_replace_old_checkpoint_content(tmp_path):
    network = model()
    metric, trace = play_episode(NeuralPolicy(network, seed=5), seed=42, max_ticks=120)
    replay = DiverseReplay(tmp_path, capacity=4)
    replay.add(trace, metric, policy_version=0)
    checkpoint = deepcopy(replay.state_dict())
    original = replay.sample(1)[0][0]
    revised = [dict(item) for item in trace]
    revised[0]["reward"] += 5
    replay.add(revised, metric, policy_version=1)
    assert len(replay.entries) == 1 and replay.entries[0]["file"] != checkpoint["entries"][0]["file"]
    restored = DiverseReplay(tmp_path, capacity=4)
    restored.load_state_dict(checkpoint)
    assert restored.sample(1)[0][0] == original


def test_historical_import_does_not_invent_terminal_observations(tmp_path):
    source = tmp_path / "old"
    (source / "episodes").mkdir(parents=True)
    (source / "manifest.json").write_text(json.dumps({"environment": {"source_sha256": "historical"}}))
    records = [{"type": "decision", "observation": observation(tick), "plan": plan(),
                "outcomes": {"accepted": True}} for tick in (0, 60, 120)]
    records.append({"type": "result", "terminal": True, "score": 99})
    (source / "episodes" / "000000.jsonl").write_text("\n".join(json.dumps(row) for row in records))
    replay = DiverseReplay(tmp_path / "replay", capacity=4)
    assert replay.import_run(source) == 1
    episode, _ = replay.sample(1)[0]
    assert len(episode["rows"]) == 2 and not episode["terminal"]
    assert episode["final_observation"]["tick"] == 120
    assert episode["rows"][0]["behavior_log_probability"] is None


def test_teacher_is_paired_budgeted_and_gates_uncalibrated_policy_targets():
    network = model()
    calibration = PredictionCalibration()
    budget = TeacherBudget(4000)
    with NativeBatch([42]) as engine:
        visible = engine.observe()[0]
        decision = NeuralPolicy(network, seed=12).act(visible)
        teacher = CounterfactualTeacher(network, calibration=calibration, budget=budget, seed=7,
                                        candidates=4, particles=2, horizons=(60,), workers=2)
        try:
            label = teacher.compare(visible, decision)
        finally:
            teacher.close()
    assert label is not None
    assert label["weight"] == 0 and label["prediction_confidence"] == 0
    assert sum(label["probabilities"]) == pytest.approx(1)
    assert all(len(values) == 2 for values in label["returns"].values())
    assert label["advantages"][str(label["reference"])] == pytest.approx(0)
    assert 0 < budget.spent <= 4000 and budget.spent == label["simulated_ticks"]
    for _ in range(16):
        calibration.record(60, 5, 5, 1)
    assert calibration.confidence(60) == 1 and calibration.confidence(1800) == 0


def test_v4_training_resume_preserves_replay_and_teacher_state(tmp_path):
    config = TrainConfig(algorithm="hybrid", episodes=2, workers=2, simulation_workers=2,
                         # H must admit complete four-interval options; H=120
                         # now correctly yields no eligible recurrent PPO data.
                         width=16, graph_layers=1, max_ticks=600, validation_every=0,
                         ppo_epochs=1, auxiliary_updates=1, auxiliary_batch_size=2,
                         sequence_length=4, minibatch_size=8)
    destination = train(config, directory=tmp_path / "run")
    checkpoint = torch.load(destination / "checkpoint.pt", weights_only=True)
    assert checkpoint["completed_episodes"] == 2
    assert len(checkpoint["replay_state"]["entries"]) == 2
    from dataclasses import replace
    train(replace(config, episodes=4), resume=destination)
    restored = torch.load(destination / "checkpoint.pt", weights_only=True)
    assert restored["completed_episodes"] == 4
    assert len(restored["replay_state"]["entries"]) == 4
    assert "prediction_calibration" in restored


def test_auxiliary_kl_guard_restores_weights_and_adam_moments(tmp_path):
    from dataclasses import replace
    network = model()
    baseline = deepcopy(network)
    metric, trace = play_episode(NeuralPolicy(network, seed=5), seed=42, max_ticks=180)
    replay = DiverseReplay(tmp_path, capacity=4, seed=51)
    replay.add(trace, metric, policy_version=0)
    config = TrainConfig(algorithm="hybrid", ppo_epochs=1, learning_rate=.2, target_kl=1e-12,
                         auxiliary_updates=1, auxiliary_batch_size=2)
    optimizer = torch.optim.AdamW(network.parameters(), lr=config.learning_rate)
    reference_optimizer = torch.optim.AdamW(baseline.parameters(), lr=config.learning_rate)
    torch.manual_seed(19)
    fit_hybrid(baseline, reference_optimizer, [trace], [metric], replace(config, auxiliary_updates=0), replay)
    torch.manual_seed(19)
    result = fit_hybrid(network, optimizer, [trace], [metric], config, replay)
    assert result["auxiliary_rejected_updates"] == 1 and result["auxiliary_steps"] == 0
    torch.testing.assert_close(network.state_dict(), baseline.state_dict())
    torch.testing.assert_close(optimizer.state_dict(), reference_optimizer.state_dict())


def test_reanalysis_targets_train_with_current_replay_memory(tmp_path):
    network = model()
    metric, trace = play_episode(NeuralPolicy(network, seed=5), seed=42, max_ticks=180)
    replay = DiverseReplay(tmp_path, capacity=4, seed=51)
    replay.add(trace, metric, policy_version=0)
    episode, _ = replay.sample(1)[0]
    root = episode["rows"][0]
    policy = NeuralPolicy(network, seed=12)
    policy.context = root["context"]
    decision = policy.act(root["observation"])
    teacher = CounterfactualTeacher(network, calibration=PredictionCalibration(), budget=TeacherBudget(4000),
                                    seed=7, candidates=4, particles=2, horizons=(60,), workers=2)
    try:
        label = teacher.compare(root["observation"], decision)
    finally:
        teacher.close()
    assert label is not None
    extra = {"observation": root["observation"], "decision": decision, "teacher": label,
             "replay_episode": episode, "replay_index": 0}
    optimizer = torch.optim.AdamW(network.parameters(), lr=.0001)
    result = fit_hybrid(network, optimizer, [trace], [metric],
                        TrainConfig(algorithm="hybrid", ppo_epochs=1, auxiliary_updates=1, auxiliary_batch_size=2),
                        replay, extra_teachers=[extra])
    assert result["comparison_roots"] == 1 and result["auxiliary_steps"] == 1


def test_online_planner_preserves_complete_v4_proposals():
    from minimetro_agent.planner import SampledPlanner, PlannerConfig
    network = model()
    policy = NeuralPolicy(network, seed=18)
    visible = observation()
    reference = policy.act(visible)
    planner = SampledPlanner(policy, config=PlannerConfig(candidates=32, require_calibration=False))
    try:
        proposals = planner.candidate_plans(visible, reference.plan, reference.training["hidden"])
    finally:
        planner.close()
    allowed = [as_plan(candidate) for candidate in network.candidates(visible)]
    assert all(proposal in allowed for proposal in proposals)
    assert any(len(proposal["actions"]) > 1 for proposal in proposals)
