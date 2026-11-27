"""Integrity failures must be visible and isolated to the affected request."""
import argparse
import json
import struct
from unittest.mock import Mock, patch

import pytest
from minimetro_agent.artifacts.store import read_jsonl
from minimetro_agent.cli import seed_list
from minimetro_agent.contracts import Decision, plan, public_observation
from minimetro_agent.runtime import service as service
from minimetro_agent.runtime.evaluation import paired_comparison


def test_jsonl_rejects_corrupt_middle_and_complete_bad_tail(tmp_path):
    path = tmp_path / "metrics.jsonl"
    for contents in ('{"episode":1}\nBAD\n{"episode":3}\n', '{"episode":1}\nBAD\n'):
        path.write_text(contents)
        with pytest.raises(ValueError, match="corrupt JSONL record"):
            read_jsonl(path, allow_partial_tail=True)


def test_partial_tail_requires_explicit_live_reader(tmp_path):
    path = tmp_path / "metrics.jsonl"
    path.write_text('{"episode":1}\n{"episode":')
    with pytest.raises(ValueError):
        read_jsonl(path)
    assert read_jsonl(path, allow_partial_tail=True) == [{"episode": 1}]


def test_seed_ranges_are_bounded_before_expansion():
    assert seed_list(f"{2**64 - 1}:{2**64}") == [2**64 - 1]
    with pytest.raises(argparse.ArgumentTypeError, match="unsigned 64-bit seeds"):
        seed_list(f"0:{2**64}")


def test_duplicate_seeds_are_not_silently_overwritten():
    rows = [{"seed": 2, "score": 1}, {"seed": 2, "score": 10}]
    with pytest.raises(ValueError, match="duplicate evaluation seed"):
        paired_comparison(rows, rows)


def test_public_projection_preserves_visible_train_kind_without_private_state():
    source = {"trains": [{"id": 1, "shinkansen": True, "private_rng": 4}],
              "stock": {"shinkansens": 2, "private_rng": 3}}
    result = public_observation(source)
    assert result["trains"] == [{"id": 1, "shinkansen": True}]
    assert result["stock"] == {"shinkansens": 2}


def test_frame_shape_and_size_are_bounded(monkeypatch):
    stream = Mock()
    payload = json.dumps([]).encode()
    stream.recv.side_effect = [struct.pack("!I", len(payload)), payload]
    with pytest.raises(ValueError, match="JSON object"):
        service.receive_frame(stream)
    monkeypatch.setattr(service, "MAX_FRAME_BYTES", 8)
    with pytest.raises(ValueError, match="frame length"):
        service.send_frame(stream, {"long": "payload"})
    stream.sendall.assert_not_called()


def test_service_forwards_host_feedback_without_marking_a_discard_as_a_refusal():
    policy = Mock()
    obs, actual = {"tick": 23}, plan()
    service.confirm_host_action(policy, obs, actual, "discarded")
    policy.confirm_previous.assert_called_once_with(obs, actual, "discarded")
    service.confirm_host_action(policy, obs, actual, None)
    policy.confirm_previous.assert_called_with(obs, actual)
    with pytest.raises(ValueError, match="previous_outcome"):
        service.confirm_host_action(policy, obs, actual, "unknown")


def test_transition_only_baseline_receives_engine_refusals_and_ignores_discarded_proposals():
    before, after = {"tick": 7}, {"tick": 12}
    candidate = Decision(plan([{"type": "deploy_train", "line": 1}]))
    policy = Mock(spec=["observe_transition"])
    service.confirm_host_action(policy, after, plan(), "discarded", (before, candidate))
    policy.observe_transition.assert_not_called()
    service.confirm_host_action(policy, after, plan(), "rejected", (before, candidate))
    policy.observe_transition.assert_called_once_with(before, candidate, after, {"accepted": False}, 5)


@pytest.mark.parametrize("agent", ["random", "planner"])
def test_service_accepts_another_client_after_broken_pipe(tmp_path, agent):
    policy = Mock()
    policy.act.return_value = Decision(plan())
    planner = Mock()
    planner.act.return_value = Decision(plan())
    server = Mock()
    streams = [Mock() for _ in range(2)]
    for stream in streams:
        stream.__enter__ = Mock(return_value=stream)
        stream.__exit__ = Mock(return_value=False)
    server.accept.side_effect = [(streams[0], None), (streams[1], None), KeyboardInterrupt()]
    request = {"protocol_version": 1, "session_epoch": 1, "request_id": 1,
               "observation_tick": 0, "structural_revision": 0, "observation": {"tick": 0}}
    with patch.object(service, "make_policy", return_value=policy), \
         patch.object(service, "SampledPlanner", return_value=planner), \
         patch.object(service, "BackgroundBelief"), \
         patch.object(service, "prepare_background_belief") as prepare_belief, \
         patch.object(service.socket, "socket", return_value=server), \
         patch.object(service, "receive_frame", side_effect=[request, request, EOFError()]), \
         patch.object(service, "send_frame", side_effect=[BrokenPipeError(), None]) as send:
        with pytest.raises(KeyboardInterrupt):
            service.serve(socket_path=tmp_path / "agent.sock", agent=agent)
        assert send.call_count == 2
        assert policy.reset.call_count == 2
        if agent == "planner":
            assert len({call.args[2] for call in prepare_belief.call_args_list}) == 2
        server.close.assert_called_once()
