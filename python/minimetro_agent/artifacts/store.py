"""Append-only experiment data and atomic manifests/checkpoints."""

from __future__ import annotations

import datetime as dt
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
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


def atomic_jsonl(path, values):
    path = Path(path)
    temporary = path.with_name(f".{path.name}-{uuid.uuid4().hex}.tmp")
    with temporary.open("w", encoding="utf-8") as file:
        for value in values:
            file.write(json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n")
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)
    with directory_descriptor(path.parent):
        pass


def source_identity(root=None):
    root = Path(root or Path(__file__).resolve().parents[3])

    def git(*arguments):
        result = subprocess.run(
            ["git", *arguments], cwd=root, capture_output=True, text=True, check=False
        )
        return result.stdout.strip() if result.returncode == 0 else None

    digest = hashlib.sha256()
    paths = []
    ignored = {"__pycache__", "target", ".venv", "build", "dist"}
    for directory in ("src", "crates", "python/minimetro_agent", "bindings"):
        parent = root / directory
        if parent.exists():
            for current, directories, files in os.walk(parent):
                directories[:] = [name for name in directories if name not in ignored]
                paths.extend(
                    Path(current) / name
                    for name in files
                    if Path(name).suffix in {".rs", ".py", ".toml"}
                )
    paths.extend(
        root / name
        for name in (
            "Cargo.toml",
            "Cargo.lock",
            "pyproject.toml",
            "uv.lock",
            "bindings/python/Cargo.lock",
        )
        if (root / name).is_file()
    )
    for path in sorted(paths):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    versions = {}
    for name in ("torch", "numpy", "maturin", "streamlit", "plotly"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    rust = subprocess.run(["rustc", "--version"], capture_output=True, text=True, check=False)
    from minimetro_agent.engine.native import native_module

    native = native_module()
    binary = Path(native.__file__)
    return {
        "git_revision": git("rev-parse", "HEAD"),
        "git_dirty": git("status", "--porcelain"),
        "source_sha256": digest.hexdigest(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "rust": rust.stdout.strip(),
        "packages": versions,
        "native_api_schema": native.API_VERSION,
        "rules_version": native.RULES_VERSION,
        "native_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
    }


class RunStore:
    def __init__(
        self,
        directory=None,
        *,
        kind="train",
        config=None,
        resume=False,
        allow_source_change=False,
        resume_episode=None,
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
            current = source_identity()
            previous = self.manifest.get("current_environment", self.manifest["environment"])
            if any(
                previous.get(key) != current.get(key)
                for key in ("source_sha256", "native_sha256", "native_api_schema")
            ):
                if not allow_source_change:
                    raise ValueError(
                        "source files changed since this run; start a new run or explicitly "
                        "use --allow-source-change to record a continuation with changed code"
                    )
                self.manifest.setdefault("source_changes", []).append(
                    {
                        "at": utc_now(),
                        "completed_episodes": resume_episode,
                        "previous_environment": previous,
                        "environment": current,
                    }
                )
                self.manifest["current_environment"] = current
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
                "environment": source_identity(),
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
