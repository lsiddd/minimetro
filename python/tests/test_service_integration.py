"""Actual Python socket service → public policy → actual Rust command host."""
from pathlib import Path
import socket
import subprocess
import sys
import time

import pytest

from minimetro_agent.contracts import plan
from minimetro_agent.policy.loading import PlanPolicyValue, model_payload
from minimetro_agent.engine.native import NativeBatch, native_module
from minimetro_agent.runtime.service import receive_frame, send_frame


def test_socket_policy_is_public_only_and_its_plan_runs_in_rust(tmp_path, monkeypatch):
    import torch

    try:
        native_module()
    except RuntimeError as error:
        pytest.skip(str(error))
    torch.manual_seed(4)
    checkpoint = tmp_path / "initial.pt"
    torch.save({"schema_version": 2, **model_payload(PlanPolicyValue())}, checkpoint)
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
                raise AssertionError("socket service did not become ready")
            time.sleep(0.01)
        batch = NativeBatch([42])
        observation = batch.observe()[0]
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as stream:
            stream.settimeout(20)
            stream.connect(str(path))
            replies = []
            for epoch, hidden in ((1, 123), (2, 999)):
                request = {"protocol_version": 1, "session_epoch": epoch, "request_id": epoch,
                           "observation_tick": observation["tick"],
                           "structural_revision": observation["revision"], "budget_ms": 200,
                           "observation": {**observation, "random": hidden, "pending": [hidden]},
                           "previous_plan": plan(), "history": []}
                send_frame(stream, request)
                reply = receive_frame(stream)
                assert reply["session_epoch"] == epoch
                assert reply["structural_revision"] == observation["revision"]
                assert "error" not in reply["diagnostics"]
                replies.append(reply)
        assert replies[0]["plan"] == replies[1]["plan"]
        result = batch.step([replies[0]["plan"]], 60)
        assert result["outcomes"][0]["accepted"]
        assert result["observations"][0]["tick"] == 60
    finally:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        if process.stderr:
            process.stderr.close()
