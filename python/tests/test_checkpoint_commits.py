"""Faults around publication cannot mix checkpoint and log generations."""
import json
import pytest
import torch
from minimetro_agent.artifacts.checkpoints import CheckpointStore
from minimetro_agent.artifacts import checkpoints


def state(episode):
    return {"schema_version": 2, "completed_episodes": episode, "model_state": {"weight": torch.tensor([episode])}}


def test_uncommitted_tail_is_archived_and_committed_prefix_preserved(tmp_path):
    log = tmp_path / "metrics.jsonl"
    log.write_text('{"episode":0}\n')
    store = CheckpointStore(tmp_path)
    record = store.commit(state(1))
    log.write_text(log.read_text() + '{"episode":1}\n{"par')
    (tmp_path / "performance.jsonl").write_text('{"episode":1}\n')
    store.recover_logs(record)
    assert log.read_text() == '{"episode":0}\n'
    assert (tmp_path / "performance.jsonl").read_bytes() == b""
    assert len(list((tmp_path / "incomplete").iterdir())) == 2
    assert store.read()[0]["completed_episodes"] == 1


@pytest.mark.parametrize("phase", ["before_commit", "after_commit"])
def test_failure_around_authority_publication_has_one_valid_generation(tmp_path, monkeypatch, phase):
    store = CheckpointStore(tmp_path)
    first = store.commit(state(0))
    original = checkpoints.atomic_json
    def interrupted(path, value):
        if phase == "after_commit":
            original(path, value)
        raise OSError("injected interruption")
    monkeypatch.setattr(checkpoints, "atomic_json", interrupted)
    with pytest.raises(OSError):
        store.commit(state(1))
    payload, record = store.read()
    assert payload["completed_episodes"] == (0 if phase == "before_commit" else 1)
    assert torch.equal(payload["model_state"]["weight"], torch.tensor([payload["completed_episodes"]]))
    assert (tmp_path / first["checkpoint"]).exists()
    # The convenience symlink may lag; resume always reads the authority.
    assert record["checkpoint"] == json.loads((tmp_path / "commit.json").read_text())["checkpoint"]


def test_corrupt_committed_log_fails_before_any_truncation(tmp_path):
    log = tmp_path / "metrics.jsonl"
    log.write_text('{"episode":0}\n')
    store = CheckpointStore(tmp_path)
    record = store.commit(state(1))
    log.write_text('{"episode":9}\n{"tail":1}\n')
    original = log.read_bytes()
    with pytest.raises(ValueError, match="digest"):
        store.recover_logs(record)
    assert log.read_bytes() == original


def test_checkpoint_hash_is_checked_before_deserialization(tmp_path, monkeypatch):
    store = CheckpointStore(tmp_path)
    record = store.commit(state(0))
    (tmp_path / record["checkpoint"]).write_bytes(b"corrupt")
    monkeypatch.setattr(torch, "load", lambda *_args, **_kwargs: pytest.fail("unverified checkpoint was deserialized"))
    with pytest.raises(ValueError, match="digest"):
        store.read()


def test_failed_atomic_json_keeps_committed_file_and_removes_draft(tmp_path):
    path = tmp_path / "commit.json"
    checkpoints.atomic_json(path, {"id": 1})
    with pytest.raises(ValueError):
        checkpoints.atomic_json(path, {"incomplete": float("nan")})
    assert json.loads(path.read_text()) == {"id": 1}
    assert list(tmp_path.iterdir()) == [path]
