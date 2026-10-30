"""Operational Q integration checks; tiny updates are not strength experiments."""
from copy import deepcopy
from dataclasses import replace
import json
import socket
import subprocess
import sys
import time

import pytest
import torch

from minimetro_agent import evaluation, runs
from minimetro_agent.contracts import plan
from minimetro_agent.counterfactual import CounterfactualTeacher, PredictionCalibration, TeacherBudget
from minimetro_agent.model import load_policy, model_payload
from minimetro_agent.native import NativeBatch
from minimetro_agent.planner import SampledPlanner
from minimetro_agent.pqn import QPolicy
from minimetro_agent.service import receive_frame, send_frame
from minimetro_agent.training import TrainConfig, train

from test_causal_action_memory import (choices, public_history, relabel_candidate,
                                       relabel_observation, scene)
from test_pqn import network


def test_q_own_current_action_has_no_path_into_current_memory_or_maximum(monkeypatch):
    model = network()
    actions = choices()
    monkeypatch.setattr(model, "candidates", lambda observation: actions)
    chosen, memories, maxima = set(), [], []
    for seed in range(16):
        policy = QPolicy(model, seed=seed, exploration=1.)
        decision = policy.act(scene())
        chosen.add(decision.training["action_index"])
        memories.append(policy.hidden)
        maxima.append(decision.training["value"])
    assert len(chosen) > 1
    assert all(value == maxima[0] for value in maxima)
    for memory in memories:
        torch.testing.assert_close(memory, memories[0], rtol=0, atol=0)


def test_q_causal_memory_and_operand_roles_are_grounded_and_relabel_invariant():
    model = network()
    before, actions = scene(), choices()
    current = scene(60)
    stations, trains = {1: 101, 2: 303, 3: 202}, {11: 71, 22: 18}
    with torch.no_grad():
        a = model(current, actions, contexts=[public_history(before, actions[1])])
        b = model(relabel_observation(current, stations, trains),
                  [relabel_candidate(value, stations, trains) for value in actions],
                  contexts=[public_history(relabel_observation(before, stations, trains),
                                           relabel_candidate(actions[1], stations, trains))])
        other = model(current, actions, contexts=[public_history(before, actions[0])])
    torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-6)
    assert not torch.allclose(a[2], other[2])
    reversed_transfer = deepcopy(actions[2])
    reversed_transfer["actions"][0].update(train=22, target=11)
    with torch.no_grad():
        encoded = model.encode_batch([current])
        embeddings = model.plan_embeddings([current], [[actions[2], reversed_transfer]], encoded)[0]
    assert not torch.allclose(embeddings[0], embeddings[1])


def test_q_full_checkpoint_resume_preserves_updates_rng_clock_and_exact_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(runs, "source_identity", lambda: {"source_sha256": "pqn-native-resume-fixture"})
    config = TrainConfig(algorithm="pqn", architecture_version=6, gamma=1., shaping_coefficient=0.,
                         auxiliary_updates=0, search=False, teacher_coefficient=0.,
                         training_tick_budget=2400, workers=2, simulation_workers=1,
                         catalog_workers=1, threads=1, width=8, graph_layers=0, max_ticks=600,
                         validation_every=0, q_epochs=1, sequence_length=4, minibatch_size=8,
                         q_epsilon_decay_decisions=100, seed=37)
    whole = train(config, directory=tmp_path / "whole")
    split = train(replace(config, training_tick_budget=1200), directory=tmp_path / "split")
    train(config, resume=split)
    a = torch.load(whole / "checkpoint.pt", weights_only=True)
    b = torch.load(split / "checkpoint.pt", weights_only=True)
    for field in ("learning_ledger", "numpy_rng", "python_rng"):
        assert a[field] == b[field]
    assert a["learning_ledger"]["consumed_ticks"] == 2400
    assert a["learning_ledger"]["used_learning_ticks"] < 2400
    assert torch.equal(a["torch_rng"], b["torch_rng"])
    assert "replay_state" not in a and not (whole / "replay").exists()
    assert a["optimizer_state"]["state"]
    for name in a["model_state"]:
        torch.testing.assert_close(a["model_state"][name], b["model_state"][name], rtol=0, atol=0)
    for parameter, state in a["optimizer_state"]["state"].items():
        for name, expected in state.items():
            torch.testing.assert_close(expected, b["optimizer_state"]["state"][parameter][name], rtol=0, atol=0)
    logs = runs.read_jsonl(whole / "learning.jsonl")
    assert all(row["q_transform"] == "signed_sqrt_plus_linear_1e-3" for row in logs)
    assert all(row["teacher_samples"] == 0 for row in logs)


def test_q_evaluation_has_full_catalog_metadata_and_search_fails_before_run_creation(tmp_path):
    checkpoint = tmp_path / "q.pt"
    torch.save({"schema_version": 1, **model_payload(network())}, checkpoint)
    output = evaluation.evaluate(agent="policy", seeds=[42], checkpoint=checkpoint,
                                 directory=tmp_path / "eval", max_ticks=120, lazy_inference=True)
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["config"]["lazy_inference"] is False
    decisions = [row for row in runs.read_jsonl(output / "episodes/000000.jsonl") if row["type"] == "decision"]
    assert decisions and all(row["diagnostics"]["full_catalog_scoring"] for row in decisions)
    policy, _ = load_policy(checkpoint)
    with pytest.raises(ValueError, match="search"):
        SampledPlanner(policy)
    with pytest.raises(ValueError, match="search"):
        CounterfactualTeacher(policy.model, calibration=PredictionCalibration(), budget=TeacherBudget(100), seed=1)
    with pytest.raises(ValueError, match="search"):
        evaluation.evaluate(agent="planner", seeds=[42], checkpoint=checkpoint, directory=tmp_path / "unsupported")
    assert not (tmp_path / "unsupported" / "manifest.json").exists()


def test_q_socket_service_dispatches_raw_argmax_and_preserves_live_feedback(tmp_path):
    checkpoint = tmp_path / "q.pt"
    torch.save({"schema_version": 1, **model_payload(network())}, checkpoint)
    local, _ = load_policy(checkpoint)
    path = tmp_path / "agent.sock"
    process = subprocess.Popen([sys.executable, "-m", "minimetro_agent", "serve", "--agent", "policy",
                                "--checkpoint", str(checkpoint), "--socket", str(path)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 20
        while not path.exists():
            if process.poll() is not None:
                raise AssertionError(process.stderr.read())
            if time.monotonic() >= deadline:
                raise AssertionError("Q service did not become ready")
            time.sleep(.01)
        with NativeBatch([42]) as engine, socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as stream:
            stream.settimeout(20)
            stream.connect(str(path))
            current, previous = engine.observe()[0], plan()
            for request_id in (1, 2):
                local.confirm_previous(current, previous)
                expected = local.act(current, deterministic=True)
                send_frame(stream, {"protocol_version": 1, "session_epoch": 1, "request_id": request_id,
                                    "observation_tick": current["tick"], "structural_revision": current["revision"],
                                    "observation": current, "previous_plan": previous, "history": []})
                response = receive_frame(stream)
                diagnostics = response["diagnostics"]
                assert "error" not in diagnostics and diagnostics["full_catalog_scoring"]
                assert response["plan"] == expected.plan
                assert diagnostics["q_selected"] == diagnostics["q_max"]
                result = engine.step([response["plan"]], 240)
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
