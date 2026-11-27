"""Faults around publication cannot mix checkpoint and log generations."""
import json

import pytest
import torch
from minimetro_agent.artifacts import checkpoints
from minimetro_agent.artifacts.checkpoints import CheckpointStore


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
    archived = next((tmp_path / "incomplete").glob("metrics.jsonl-*"))
    assert archived.read_bytes() == b'{"episode":1}\n{"par'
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


def test_reader_retries_if_retention_prunes_a_just_superseded_generation(tmp_path, monkeypatch):
    store = CheckpointStore(tmp_path)
    stale = store.commit(state(1))
    current = store.commit(state(2))
    (tmp_path / stale["checkpoint"]).unlink()
    records = iter([stale, current])
    monkeypatch.setattr(store, "record", lambda **kw: next(records))
    payload, record = store.read()
    assert record == current and payload["completed_episodes"] == 2


@pytest.mark.parametrize("alias", ["checkpoint.pt", "best.pt"])
def test_model_alias_follows_verified_record_when_symlink_lags_publication(tmp_path, alias):
    from minimetro_agent.artifacts.checkpoints import checkpoint_bytes
    from minimetro_agent.policy.loading import ModelConfig, build_model, load_policy, model_payload

    store = CheckpointStore(tmp_path)
    payload = model_payload(build_model(ModelConfig(width=8, graph_layers=0)))
    stale = store.commit({**state(0), **payload})
    current = store.commit({**state(2), **payload})
    if alias == "best.pt":
        checkpoints.atomic_json(tmp_path / "best.json", current)
    link = tmp_path / alias
    link.unlink(missing_ok=True)
    link.symlink_to(stale["checkpoint"])
    assert checkpoint_bytes(link) == (tmp_path / current["checkpoint"]).read_bytes()
    _, loaded = load_policy(link)
    assert loaded["completed_episodes"] == 2
    (tmp_path / current["checkpoint"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="digest"):
        load_policy(link)


def test_failed_atomic_json_keeps_committed_file_and_removes_draft(tmp_path):
    path = tmp_path / "commit.json"
    checkpoints.atomic_json(path, {"id": 1})
    with pytest.raises(ValueError):
        checkpoints.atomic_json(path, {"incomplete": float("nan")})
    assert json.loads(path.read_text()) == {"id": 1}
    assert list(tmp_path.iterdir()) == [path]


def test_concurrent_run_creation_has_exactly_one_manifest_owner(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from minimetro_agent.artifacts import store

    barrier = Barrier(2)
    publish = store.atomic_json

    def publish_together(*args, **kwargs):
        barrier.wait(timeout=5)
        publish(*args, **kwargs)

    def start(writer):
        try:
            store.RunStore(tmp_path, config={"writer": writer})
        except ValueError as error:
            assert "already exists" in str(error)
            return None
        return writer

    monkeypatch.setattr(store, "atomic_json", publish_together)
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(start, [1, 2]))
    winner = json.loads((tmp_path / "manifest.json").read_text())["config"]["writer"]
    assert sorted(result for result in results if result is not None) == [winner]
    assert list(tmp_path.iterdir()) == [tmp_path / "manifest.json"]


def test_bounded_reader_keeps_record_at_exact_byte_boundary(tmp_path):
    from minimetro_agent.artifacts.reader import read_jsonl_tail

    path = tmp_path / "metrics.jsonl"
    path.write_bytes(b'{"id":0}\n{"id":1}\n{"id":2}\n')
    assert read_jsonl_tail(path, max_bytes=18) == ([{"id": 1}, {"id": 2}], True)
    assert read_jsonl_tail(path, max_bytes=17) == ([{"id": 2}], True)
