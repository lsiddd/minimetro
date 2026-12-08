"""Replay the six frozen London v6 crossing workloads with the public runner."""

import argparse
import gzip
import hashlib
import json
import subprocess
from pathlib import Path


def verify(binary, directory):
    log = json.loads((directory / "london-tunnel-cache-v6.json").read_text())
    blob = (directory / "london-tunnel-traces-v6.jsonl.gz").read_bytes()
    if hashlib.sha256(blob).hexdigest() != log["action_fixture_sha256"]:
        raise ValueError("action fixture digest differs")
    total = 0
    for line in gzip.decompress(blob).splitlines():
        r = json.loads(line)
        plans = ("\n".join(map(json.dumps, r["plans"])) + "\n").encode()
        out = subprocess.check_output([binary, str(r["seed"]), str(r["interval"])], input=plans)
        count = len(out.splitlines())
        if (
            hashlib.sha256(out).hexdigest() != r["public_observations_with_ack_sha256"]
            or count != r["frames"]
        ):
            raise ValueError(f"public replay differs on seed {r['seed']}")
        total += count
    return total


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runner", type=Path)
    args = p.parse_args()
    folder = Path(__file__).resolve().parents[1] / "docs/experiments"
    print(
        f"{verify(args.runner.resolve(), folder)} public observations and command outcomes reproduced"
    )
