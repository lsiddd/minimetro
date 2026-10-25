#!/usr/bin/env python3
"""Time recurrent optimizer chunks, optionally against a saved Python package.

The baseline directory must contain minimetro_agent/ from the earlier revision.
This measures learning updates only, excluding collection, search and disk I/O.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
from pathlib import Path
import random
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))


def fixture():
    shapes = ("Circle", "Triangle", "Square", "Star")
    return {"schema_version": 1, "tick": 600, "elapsed_seconds": 10, "score": 20,
            "terminal": False, "revision": 1, "upgrade_offers": [],
            "stations": [{"id": index, "x": (index % 6) * 100 - 250,
                          "y": (index // 6) * 100 - 150, "shape": shapes[index % 4],
                          "queue": [shapes[(index + 1) % 4]] * (index % 8), "pressure": 0.1}
                         for index in range(24)],
            "lines": [{"index": index, "stops": list(range(index * 6, (index + 1) * 6)),
                       "closed": False} for index in range(4)],
            "trains": [{"id": 100 + index, "line": index % 4, "x": 0, "y": 0,
                        "carriages": 0, "passengers": []} for index in range(8)],
            "stock": {"unlocked_lines": 4, "locomotives": 4, "carriages": 2,
                      "tunnels": 3, "interchanges": 2}}


def baseline_package(directory):
    path = Path(directory).resolve() / "minimetro_agent"
    spec = importlib.util.spec_from_file_location("minimetro_baseline", path / "__init__.py",
                                                 submodule_search_locations=[str(path)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return "minimetro_baseline"


def candidate(package, architecture, chunk):
    import torch
    module = importlib.import_module(f"{package}.model")
    fit = importlib.import_module(f"{package}.training").fit_episode
    torch.manual_seed(42)
    kwargs = {} if architecture is None else {"architecture_version": architecture}
    model = module.ObjectPolicyValue(module.ModelConfig(**kwargs))
    policy = module.NeuralPolicy(model, seed=42, exploration=0.2)
    trace = []
    for index in range(chunk):
        observation = fixture()
        observation["tick"] += index * 60
        observation["elapsed_seconds"] += index
        decision = policy.act(observation)
        trace.append({"observation": observation, "decision": decision,
                      "reward": float(index % 3), "teacher": None})
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)
    def run():
        return fit(model, optimizer, trace, terminal=True)

    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=Path)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--chunk", type=int, default=16)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.samples, args.chunk) < 1:
        parser.error("samples and chunk must be positive")
    import torch
    torch.set_num_threads(1)
    candidates = {"current_v2": candidate("minimetro_agent", 2, args.chunk)}
    if args.baseline_dir:
        candidates["baseline_v1"] = candidate(baseline_package(args.baseline_dir), None, args.chunk)
        candidates["current_v1"] = candidate("minimetro_agent", 1, args.chunk)
    for run in candidates.values():
        for _ in range(3):
            run()
    durations = {name: [] for name in candidates}
    rng = random.Random(42)
    names = list(candidates)
    for _ in range(args.samples):
        rng.shuffle(names)
        for name in names:
            started = time.perf_counter()
            result = candidates[name]()
            durations[name].append((time.perf_counter() - started) * 1000)
            if not result["optimizer_steps"]:
                raise RuntimeError("benchmark did not run the optimizer")
    report = {"scope": "recurrent_optimizer_chunk_excludes_collection_search_and_io",
              "torch_threads": 1, "samples": args.samples, "decisions_per_chunk": args.chunk,
              "measurements": {name: {"median_ms": statistics.median(values),
                                      "p95_ms": sorted(values)[int(0.95 * (len(values) - 1))]}
                               for name, values in durations.items()}}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
