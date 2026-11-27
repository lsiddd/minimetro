"""Public action history survives feedback, replay and complete resume."""
import math
import socket
import subprocess
import sys
import time
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from minimetro_agent.contracts import plan
from minimetro_agent.engine.native import NativeBatch
from minimetro_agent.policy.distribution import select_hierarchical
from minimetro_agent.policy.loading import ModelConfig, NeuralPolicy, build_model, model_payload
from minimetro_agent.runtime.collection import record_feedback
from minimetro_agent.runtime.service import receive_frame, send_frame
from minimetro_agent.runtime.training import TrainConfig, train


def network(version=7):
    torch.set_num_threads(1)
    torch.manual_seed(19)
    return build_model(ModelConfig(width=8, graph_layers=1, architecture_version=version)).eval()


def observation(tick=0):
    return {"tick": tick, "elapsed_seconds": tick / 60, "score": 0,
            "stations": [{"id": 1, "x": 0., "y": 0., "shape": "Circle", "queue": [], "pressure": 0.},
                         {"id": 2, "x": 100., "y": 0., "shape": "Square", "queue": [], "pressure": 0.}],
            "lines": [{"index": 0, "stops": [1, 2], "closed": False},
                      {"index": 1, "stops": [2, 1], "closed": False}],
            "trains": [{"id": 17, "line": 0, "x": 20., "y": 0., "angle": 0., "carriages": 0}],
            "stock": {"unlocked_lines": 2, "locomotives": 0}}


def candidate(actions=None, duration=1):
    return {"type": "plan", "actions": actions or [{"type": "wait"}],
            "family": "move_train" if actions else "wait", "duration": duration, "grammar_version": 1}


def test_live_confirmation_matches_native_feedback_for_the_same_public_action(monkeypatch):
    model = network()
    move = candidate([{"type": "move_train", "train": 17, "line": 1}])
    monkeypatch.setattr(model, "candidates", lambda obs: [move])
    native = NeuralPolicy(model, seed=3)
    before, after = observation(), observation(60)
    decision = native.act(before)
    live = native.fork()
    record_feedback(native, before, decision, after, {"accepted": True}, 60)
    live.confirm_previous(after, decision.plan)
    assert native.context == live.context
    a, b = native.act(after), live.act(after)
    assert a.plan == b.plan and a.training["context"] == b.training["context"]
    assert a.training["log_probability"] == pytest.approx(b.training["log_probability"])
    torch.testing.assert_close(native.hidden, live.hidden, rtol=0, atol=0)


def test_held_sensor_frames_keep_one_action_and_full_elapsed_duration(monkeypatch):
    model = network()
    monkeypatch.setattr(model, "candidates", lambda obs: [candidate(duration=4)])
    policy = NeuralPolicy(model)
    policy.act(observation())
    hidden = policy.hidden.clone()
    for tick in (60, 120, 180):
        policy.confirm_previous(observation(tick), plan())
        held = policy.act(observation(tick))
        assert held.diagnostics["holding"]
        assert policy.context["previous_candidate"]["duration"] == 4
        assert policy.context["transition"][12] == tick / 240
        torch.testing.assert_close(policy.hidden, hidden, rtol=0, atol=0)


def test_unapplied_live_proposal_is_recorded_and_releases_its_hold(monkeypatch):
    model = network()
    move = candidate([{"type": "move_train", "train": 17, "line": 1}], duration=4)
    monkeypatch.setattr(model, "candidates", lambda obs: [move])
    policy = NeuralPolicy(model)
    policy.act(observation())
    policy.confirm_previous(observation(30), plan())
    assert policy.context["previous_candidate"] == move
    assert policy.context["transition"][9:12] == [0.0, 1.0, 1.0]
    assert policy.hold_until == 30
    assert not policy.act(observation(30)).diagnostics.get("holding")


def test_long_interval_rejection_mask_matches_live_and_native_feedback(monkeypatch):
    model = network()
    move = candidate([{"type": "move_train", "train": 17, "line": 1}])
    wait = candidate()
    monkeypatch.setattr(model, "candidates", lambda _: [move])
    native = NeuralPolicy(model)
    native.reset_for_interval(300)
    before, after = observation(0), observation(300)
    decision = native.act(before)
    live = native.fork()
    monkeypatch.setattr(model, "candidates", lambda _: [move, wait])

    record_feedback(native, before, decision, after, {"accepted": False}, 300)
    live.confirm_previous(after, plan())
    assert native.context == live.context
    assert native.available_candidates(after) == live.available_candidates(after) == [wait]
    assert live.available_candidates(observation(600)) == [wait]
    assert live.available_candidates(observation(1200)) == [move, wait]


@pytest.mark.parametrize("outcome", ["rejected", "discarded"])
def test_live_sensor_feedback_distinguishes_untried_and_refused_plans(monkeypatch, outcome):
    model = network()
    move = candidate([{"type": "move_train", "train": 17, "line": 1}], duration=4)
    wait = candidate()
    monkeypatch.setattr(model, "candidates", lambda _: [move])
    policy = NeuralPolicy(model)
    policy.reset_for_interval(300)
    policy.act(observation())
    monkeypatch.setattr(model, "candidates", lambda _: [move, wait])
    frame = observation(6)
    policy.confirm_previous(frame, plan(), outcome)
    if outcome == "discarded":
        assert policy.context["transition"][9:12] == [0, 0, 0]
        assert not policy.holding(frame)
        assert policy.available_candidates(frame) == [move, wait]
    else:
        assert policy.context["transition"][9:12] == [0, 1, 1]
        assert policy.holding(frame)
        assert not policy.holding(observation(300))
        assert policy.available_candidates(observation(300)) == [wait]


def test_full_checkpoint_resume_matches_uninterrupted_updates(tmp_path):
    config = TrainConfig(

                         episodes=4, workers=2, simulation_workers=1, catalog_workers=1, threads=1,
                         width=8, graph_layers=0, max_ticks=600, validation_every=0,
                         ppo_epochs=1, sequence_length=4, minibatch_size=8, seed=37)
    uninterrupted = train(config, directory=tmp_path / "full")
    interrupted = train(replace(config, episodes=2), directory=tmp_path / "split")
    train(config, resume=interrupted)
    first = torch.load(uninterrupted / "checkpoint.pt", weights_only=True)
    second = torch.load(interrupted / "checkpoint.pt", weights_only=True)
    assert first["learning_ledger"] == second["learning_ledger"]
    assert first["numpy_rng"] == second["numpy_rng"] and first["python_rng"] == second["python_rng"]
    assert torch.equal(first["torch_rng"], second["torch_rng"])
    for name in first["model_state"]:
        torch.testing.assert_close(first["model_state"][name], second["model_state"][name], rtol=0, atol=0)
    for parameter, state in first["optimizer_state"]["state"].items():
        for name, expected in state.items():
            actual = second["optimizer_state"]["state"][parameter][name]
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("epsilon", [0.0, .37, 1.0])
def test_lazy_sampler_matches_full_joint_law_with_prior_action(epsilon):
    from test_lazy_inference import grouped_indices, inputs

    model = network()
    before, actions = inputs()
    current = {**before, "tick": 60, "elapsed_seconds": 1.0}
    context = {"schema_version": 2, "transition": [0.] * 32,
               "previous_observation": before, "previous_candidate": actions[1]}
    with torch.no_grad():
        logits, values, hidden = model.forward_batch([current], [actions], contexts=[context])
        mixture = (1 - epsilon) * logits[0].softmax(0) + epsilon * model.exploration_prior(actions)
        intervals, threshold = [], 0.0
        for objects in grouped_indices(actions).values():
            for group in objects.values():
                for index in group:
                    intervals.append((index, threshold + float(mixture[index]) / 2))
                    threshold += float(mixture[index])
        selected, logs, actual_values, actual_hidden = select_hierarchical(
            model, [current] * len(intervals), [actions] * len(intervals),
            model.initial_state(len(intervals)), contexts=[context] * len(intervals),
            explorations=[epsilon] * len(intervals), uniforms=[value for _, value in intervals],
            deterministic=False)
    assert selected == [index for index, _ in intervals]
    for index, log in zip(selected, logs):
        assert log == pytest.approx(math.log(float(mixture[index])), abs=2e-6)
    torch.testing.assert_close(actual_values, values.repeat(len(intervals)), atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(actual_hidden, hidden.repeat(len(intervals), 1), atol=2e-6, rtol=2e-6)


def test_history_reuses_shifted_graphs_in_a_sequence(monkeypatch):
    model = network()
    observations = [observation(index * 60) for index in range(4)]
    contexts = [[0.] * 32] + [{"schema_version": 2, "transition": [0.] * 32,
        "previous_observation": deepcopy(observations[index - 1]), "previous_candidate": candidate()}
        for index in range(1, 4)]
    sizes = []
    original = model._encode_observations

    def encode(values):
        sizes.append(len(values))
        return original(values)

    monkeypatch.setattr(model, "_encode_observations", encode)
    model.encode_batch(observations, contexts=contexts)
    assert sizes == [4]  # Four current graphs, not seven current+previous copies.


def test_socket_service_handles_confirmed_public_history(tmp_path, monkeypatch):
    model = network()
    checkpoint = tmp_path / "initial.pt"
    torch.save({"schema_version": 2, **model_payload(model)}, checkpoint)
    # Both processes inherit this directory. A relative address fits sockaddr_un
    # even when pytest's temporary directory has a long absolute path.
    monkeypatch.chdir(tmp_path)
    path = Path("agent.sock")
    process = subprocess.Popen([sys.executable, "-m", "minimetro_agent", "serve", "--agent", "policy",
                                "--checkpoint", str(checkpoint), "--socket", str(path)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 20
        while not path.exists():
            if process.poll() is not None:
                raise AssertionError(process.stderr.read())
            if time.monotonic() >= deadline:
                raise AssertionError("policy service did not become ready")
            time.sleep(.01)
        with NativeBatch([42]) as engine, socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as stream:
            stream.settimeout(20)
            stream.connect(str(path))
            current, previous = engine.observe()[0], plan()
            for request_id in (1, 2):
                send_frame(stream, {"protocol_version": 1, "session_epoch": 1, "request_id": request_id,
                                    "observation_tick": current["tick"], "structural_revision": current["revision"],
                                    "observation": current, "previous_plan": previous, "history": [], "budget_ms": 200})
                response = receive_frame(stream)
                assert "error" not in response["diagnostics"]
                result = engine.step([response["plan"]], 60)
                previous = response["plan"] if result["outcomes"][0]["accepted"] else plan()
                current = result["observations"][0]
    finally:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        if process.stderr:
            process.stderr.close()
