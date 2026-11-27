"""Bounded live artifact reads, independent of UI libraries."""

import json
from pathlib import Path

METRIC_LIMIT = 1000
LEARNING_LIMIT = 200
DECISION_LIMIT = 200
TAIL_BYTES = 4 * 1024 * 1024


def read_jsonl_tail(path, *, limit=METRIC_LIMIT, max_bytes=TAIL_BYTES):
    """Read a bounded suffix, tolerating retention races and a partial last row."""
    try:
        with Path(path).open("rb") as file:
            size = file.seek(0, 2)
            start = max(0, size - max_bytes)
            file.seek(max(0, start - 1))
            partial_first = start > 0 and file.read(1) != b"\n"
            source = file.read(max_bytes)
    except OSError:
        return [], False
    if partial_first:
        # The first bytes may start inside either JSON or a UTF-8 character.
        source = source.partition(b"\n")[2]
    records = []
    lines = source.splitlines()
    for index, line in reversed(list(enumerate(lines))):
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            if index == len(lines) - 1 and not source.endswith(b"\n"):
                continue
            raise ValueError(f"corrupt JSONL record in {path}") from error
        if isinstance(row, dict):
            records.append(row)
            if len(records) > limit:
                break
    return list(reversed(records[:limit])), start > 0 or len(records) > limit


def file_signature(path):
    try:
        stat = Path(path).stat()
        return stat.st_ino, stat.st_size, stat.st_mtime_ns
    except OSError:
        return None


def read_json(path):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def manifests_in(root):
    manifests = []
    for path in sorted(root.glob("*/manifest.json"), reverse=True):
        value = read_json(path)
        if value:
            value.setdefault("run_id", path.parent.name)
            value.setdefault("kind", "unknown")
            value.setdefault("status", "unknown")
            value["directory"] = path.parent
            manifests.append(value)
    return manifests
