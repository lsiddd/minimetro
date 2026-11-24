"""Append-only experiment data and atomic manifests/checkpoints."""

from __future__ import annotations

import datetime as dt
import json
import os
import uuid
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def directory_descriptor(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
        yield descriptor
    finally:
        os.close(descriptor)


SCHEMA_VERSION = 2


def utc_now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}-{uuid.uuid4().hex}.tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)
    with directory_descriptor(path.parent):
        pass


def read_jsonl(path, *, allow_partial_tail=False):
    path = Path(path)
    if not path.exists():
        return []
    result = []
    with path.open(encoding="utf-8") as file:
        for number, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                result.append(json.loads(line))
            except json.JSONDecodeError as error:
                if allow_partial_tail and not line.endswith("\n") and not file.read(1):
                    break
                raise ValueError(f"{path}:{number}: corrupt JSONL record") from error
    return result


class RunStore:
    def __init__(
        self,
        directory=None,
        *,
        kind="train",
        config=None,
        resume=False,
    ):
        if directory is None:
            stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            directory = Path("artifacts/agents/runs") / f"{stamp}-{uuid.uuid4().hex[:8]}"
        self.path = Path(directory).resolve()
        self.path.mkdir(parents=True, exist_ok=True)
        manifest_path = self.path / "manifest.json"
        if resume:
            self.manifest = json.loads(manifest_path.read_text())
            if self.manifest.get("schema_version") != SCHEMA_VERSION:
                raise ValueError("unsupported run schema")
            self.manifest.setdefault("resumed_at", []).append(utc_now())
        else:
            if manifest_path.exists():
                raise ValueError(f"run already exists: {self.path}; use --resume")
            self.manifest = {
                "schema_version": SCHEMA_VERSION,
                "run_id": self.path.name,
                "kind": kind,
                "created_at": utc_now(),
                "config": config or {},
                "status": "running",
            }
        self.manifest.update(status="running", updated_at=utc_now())
        atomic_json(manifest_path, self.manifest)

    def append(self, filename, value):
        path = self.path / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n")

    def finish(self, status="completed", **fields):
        self.manifest.update(status=status, updated_at=utc_now(), **fields)
        atomic_json(self.path / "manifest.json", self.manifest)

    def checkpoint(self, payload):
        from .checkpoints import CheckpointStore

        record = CheckpointStore(self.path).commit(payload)
        self.manifest.update(
            checkpoint=record["checkpoint"],
            checkpoint_sha256=record["sha256"],
            updated_at=utc_now(),
        )
        atomic_json(self.path / "manifest.json", self.manifest)
        return self.path / record["checkpoint"]
