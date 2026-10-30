#!/usr/bin/env python3
"""Time a repeated native batch from the same checkpoint, excluding restore."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

sys.path.append(str(Path(__file__).resolve().parents[1] / "python"))
from minimetro_agent.contracts import plan
from minimetro_agent.native import NativeBatch, native_module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--environments", type=int, default=4)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--iterations", type=int, default=10)
    args = parser.parse_args()
    observation = json.loads(args.observation.read_text())
    rows = []
    with NativeBatch.scenarios(observation, list(range(5001, 5001 + args.environments))) as batch:
        tokens = batch.checkpoint()
        for ticks in (0, 60):
            samples = []
            expected = None
            for sample in range(args.samples + 1):
                elapsed = 0.
                for _ in range(args.iterations):
                    batch.restore(tokens)
                    started = time.perf_counter()
                    result = batch.step([plan()] * args.environments, ticks)
                    elapsed += time.perf_counter() - started
                    if expected is None:
                        expected = result
                    elif result != expected:
                        raise RuntimeError("repeated fixed-state native steps diverged")
                if sample:
                    samples.append(elapsed / args.iterations)
            rows.append({"ticks_per_environment": ticks, "seconds_per_call": samples,
                         "median_ms": statistics.median(samples) * 1000,
                         "result_sha256": hashlib.sha256(json.dumps(expected, sort_keys=True).encode()).hexdigest(),
                         "executed_ticks": sum(expected["executed_ticks"])})
    native = Path(native_module().__file__)
    report = {"scope": "fixed-state batch step; checkpoint restore excluded; serial owner",
              "environments": args.environments, "native_module": str(native),
              "native_sha256": hashlib.sha256(native.read_bytes()).hexdigest(), "measurements": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
