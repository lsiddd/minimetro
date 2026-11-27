"""Immutable checkpoints; commit.json is the only authority for resume."""

import hashlib
import io
import json
import os
import shutil
import uuid
from pathlib import Path

import torch

from .atomic import atomic_json, directory_descriptor


def file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class CheckpointStore:
    def __init__(self, directory):
        self.path = Path(directory)

    def commit(self, payload):
        directory = self.path / "checkpoints"
        directory.mkdir(parents=True, exist_ok=True)
        temporary = directory / f".{uuid.uuid4().hex}.tmp"
        try:
            with temporary.open("xb") as stream:
                torch.save(payload, stream)
                stream.flush()
                os.fsync(stream.fileno())
            digest = file_digest(temporary)
            destination = directory / f"episode-{payload['completed_episodes']:06d}-{digest}.pt"
            os.replace(temporary, destination)
            with directory_descriptor(directory):
                pass
            for log in [*self.path.glob("*.jsonl"), *(self.path / "episodes").glob("*.jsonl")]:
                with log.open("rb") as stream:
                    os.fsync(stream.fileno())
            offsets = {
                str(path.relative_to(self.path)): path.stat().st_size
                for path in self.path.glob("*.jsonl")
            }
            record = {
                "schema_version": 2,
                "checkpoint": str(destination.relative_to(self.path)),
                "sha256": digest,
                "completed_episodes": payload["completed_episodes"],
                "log_offsets": offsets,
                "log_sha256": {name: file_digest(self.path / name) for name in offsets},
            }
            atomic_json(self.path / "commit.json", record)
            self.link("checkpoint.pt", record)
            return record
        finally:
            temporary.unlink(missing_ok=True)

    def link(self, name, record):
        destination = self.path / name
        target = Path(record["checkpoint"])
        if destination.is_symlink() and destination.readlink() == target:
            return
        temporary = self.path / f".{name}-{uuid.uuid4().hex}"
        try:
            temporary.symlink_to(target)
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)

    def record(self, *, best=False):
        record = json.loads((self.path / ("best.json" if best else "commit.json")).read_text())
        if record.get("schema_version") != 2:
            raise ValueError("unsupported checkpoint commit schema")
        path = (self.path / record["checkpoint"]).resolve()
        if not path.is_relative_to(self.path.resolve() / "checkpoints"):
            raise ValueError("checkpoint path escapes its store")
        return record

    def committed_bytes(self, *, best=False):
        record = self.record(best=best)
        while True:
            try:
                raw = (self.path / record["checkpoint"]).read_bytes()
                break
            except FileNotFoundError:
                # A live trainer may publish and prune this generation between
                # reading its record and opening its immutable file.
                latest = self.record(best=best)
                if latest["checkpoint"] == record["checkpoint"]:
                    raise
                record = latest
        if hashlib.sha256(raw).hexdigest() != record["sha256"]:
            raise ValueError("checkpoint digest mismatch")
        return raw, record

    def read(self, *, best=False):
        raw, record = self.committed_bytes(best=best)
        payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        if (
            payload.get("schema_version") != 2
            or payload["completed_episodes"] != record["completed_episodes"]
        ):
            raise ValueError("checkpoint and commit disagree")
        return payload, record

    def validate_logs(self, record):
        # Validate every committed prefix before changing any file.
        offsets = record["log_offsets"]
        for name, offset in offsets.items():
            if Path(name).name != name or type(offset) is not int or offset < 0:
                raise ValueError("invalid committed log offset")
            if not (self.path / name).is_file() or (self.path / name).stat().st_size < offset:
                raise ValueError(f"committed log is missing or truncated: {name}")
        for name, offset in offsets.items():
            digest = hashlib.sha256()
            with (self.path / name).open("rb") as stream:
                remaining = offset
                while remaining:
                    line = stream.readline(remaining)
                    if not line.endswith(b"\n"):
                        raise ValueError(f"committed log has an incomplete record: {name}")
                    remaining -= len(line)
                    digest.update(line)
                    if line.strip():
                        json.loads(line)
            if digest.hexdigest() != record["log_sha256"][name]:
                raise ValueError(f"committed log digest mismatch: {name}")

    def recover_logs(self, record):
        self.validate_logs(record)
        offsets = record["log_offsets"]
        for path in self.path.glob("*.jsonl"):
            offset = offsets.get(path.name, 0)
            if path.stat().st_size != offset:
                archive = self.path / "incomplete" / f"{path.name}-{uuid.uuid4().hex}"
                archive.parent.mkdir(exist_ok=True)
                with path.open("r+b") as stream:
                    stream.seek(offset)
                    with archive.open("xb") as tail:
                        shutil.copyfileobj(stream, tail)
                        tail.flush()
                        os.fsync(tail.fileno())
                    with directory_descriptor(archive.parent), directory_descriptor(self.path):
                        pass
                    stream.truncate(offset)
                    stream.flush()
                    os.fsync(stream.fileno())

    def retain(self, count, *, current, protected=()):
        keep = {current, *protected}
        paths = sorted(
            (self.path / "checkpoints").glob("episode-*.pt"), key=lambda p: p.stat().st_mtime_ns
        )
        keep.update(str(path.relative_to(self.path)) for path in paths[-count:])
        initial = next((path for path in paths if path.name.startswith("episode-000000-")), None)
        if initial is not None:
            keep.add(str(initial.relative_to(self.path)))
        for path in paths:
            if str(path.relative_to(self.path)) not in keep:
                path.unlink()


def checkpoint_reference(path):
    """Resolve a training run or viewer alias to its authoritative record."""
    path = Path(path)
    if path.is_dir():
        return CheckpointStore(path), False
    if path.name == "checkpoint.pt" and (path.parent / "commit.json").is_file():
        return CheckpointStore(path.parent), False
    if path.name == "best.pt" and (path.parent / "best.json").is_file():
        return CheckpointStore(path.parent), True
    return None


def checkpoint_bytes(path):
    if reference := checkpoint_reference(path):
        store, best = reference
        return store.committed_bytes(best=best)[0]
    return Path(path).read_bytes()
