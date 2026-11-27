"""Atomic publication and directory durability for run artifacts."""

import json
import os
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def directory_descriptor(path: str | os.PathLike[str]) -> Iterator[int]:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
        yield descriptor
    finally:
        os.close(descriptor)


def atomic_json(path: str | os.PathLike[str], value: object, *, replace: bool = True) -> None:
    data = (json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8")
    atomic_bytes(path, data, replace=replace)


def atomic_bytes(path: str | os.PathLike[str], data: bytes, *, replace: bool) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}-{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        if replace:
            os.replace(temporary, path)
        else:
            # Publish complete bytes only if this writer wins the destination.
            os.link(temporary, path)
        with directory_descriptor(path.parent):
            pass
    finally:
        temporary.unlink(missing_ok=True)
