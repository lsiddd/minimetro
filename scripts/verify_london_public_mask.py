"""Reproduce the sets of permitted London route edits on saved public frames."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from minimetro_agent.engine.native import native_module


def verify(directory):
    inputs = (directory / "cases.jsonl.gz").read_bytes()
    report = json.loads((directory / "result.json").read_text())
    if hashlib.sha256(inputs).hexdigest() != report["input_gzip_sha256"]:
        raise ValueError("different public geometry fixture")
    cases = [json.loads(x) for x in gzip.decompress(inputs).splitlines()]
    wanted = json.loads(gzip.decompress((directory / "indices.json.gz").read_bytes()))
    native = native_module()
    if native.RULES_VERSION != report["rules_version"]:
        raise ValueError("incompatible rules")
    got = [
        native.public_route_choices(o, queries, fast=False, occupied=True) for o, queries in cases
    ]
    digest = hashlib.sha256(json.dumps(got, separators=(",", ":")).encode()).hexdigest()
    if wanted != got or digest != report["allowed_indices_sha256"]:
        raise ValueError("a public choice or its order changed")
    return len(cases), sum(len(c) for _, c in cases), sum(map(len, got))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "directory",
        type=Path,
        nargs="?",
        default=Path(__file__).resolve().parents[1] / "docs/experiments/london-public-mask-cpu-v6",
    )
    n, total, permitted = verify(p.parse_args().directory)
    print(f"{n} frames, {total} route proposals and {permitted} identical admitted indices")
