#!/usr/bin/env python3
"""Freeze native states/rewards before an engine optimization; never overwrite."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from minimetro_agent.contracts import plan
from minimetro_agent.engine.native import NativeBatch, native_module
from minimetro_agent.policy.baselines import HeuristicPolicy


def capture(seed, steps):
    policy = HeuristicPolicy()
    with NativeBatch([seed]) as engine:
        initial = engine.observe()[0]
        observation = initial
        records = []
        for index in range(steps):
            # Exercise idle slots as well as accepted and refused route edits.
            if index % 7 == 0:
                result = engine.step([plan()], 0)
                records.append({"plan": plan(), "ticks": 0, "expected": result})
            decision = policy.act(observation)
            result = engine.step([decision.plan], 60)
            records.append({"plan": decision.plan, "ticks": 60, "expected": result})
            observation = result["observations"][0]
            if index % 13 == 0:
                tokens = engine.checkpoint()
                branch = engine.step([plan()], 180)
                records.append({"operation": "checkpoint_branch", "ticks": 180,
                                "expected_branch": branch,
                                "expected_restore": engine.restore(tokens)})
            if observation["terminal"]:
                break
        return {"seed": seed, "initial": initial, "records": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=360)
    parser.add_argument("--seeds", default="42,71,90210,4398046511117")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("refusing to overwrite a frozen engine regression")
    native = Path(native_module().__file__)
    fixture = {"schema_version": 2, "rules_version": native_module().RULES_VERSION, "native_sha256": hashlib.sha256(native.read_bytes()).hexdigest(),
               "episodes": [capture(int(seed), args.steps) for seed in args.seeds.split(",")]}
    encoded = json.dumps(fixture, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        with gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as compressed:
            compressed.write(encoded)
    print(json.dumps({"output": str(args.output), "episodes": len(fixture["episodes"]),
                      "boundaries": sum(len(episode["records"]) for episode in fixture["episodes"]),
                      "native_sha256": fixture["native_sha256"]}))


if __name__ == "__main__":
    main()
