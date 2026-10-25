#!/usr/bin/env python3
"""Measure catalog128 inference, optionally against a saved baseline model.py.

Example:
    .venv/bin/python scripts/benchmark_inference.py --output /tmp/inference.json
    git show HEAD:python/minimetro_agent/model.py > /tmp/baseline-model.py
    .venv/bin/python scripts/benchmark_inference.py --baseline-model /tmp/baseline-model.py

This microbenchmark excludes catalog generation, game ticks, training and IPC.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import platform
import random
import statistics
import sys
import time

ROOT = next((parent for parent in Path(__file__).resolve().parents
             if (parent / "python" / "minimetro_agent").is_dir()), None)
if ROOT is not None:
    sys.path.insert(0, str(ROOT / "python"))


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def benchmark_observation():
    return {
        "schema_version": 1, "tick": 1200, "elapsed_seconds": 20, "score": 40,
        "stations": [{"id": index, "x": 400 * math.cos(index * .41), "y": 250 * math.sin(index * .41),
                      "shape": ("circle", "triangle", "square")[index % 3],
                      "queue": ["triangle"] * (index % 12), "pressure": index % 8 / 8,
                      "interchange": False} for index in range(24)],
        "lines": [{"index": index, "stops": list(range(index, 24, 4)), "closed": False}
                  for index in range(4)],
        "trains": [{"id": index, "line": index % 4, "x": index * 30, "y": index * 15,
                    "angle": .2 * index, "carriages": 1, "passengers": ["square"] * index}
                   for index in range(8)],
        "stock": {"locomotives": 2, "carriages": 3, "tunnels": 2,
                  "interchanges": 1, "unlocked_lines": 4},
    }


def load_baseline(path):
    # A package-qualified name preserves the saved model's relative imports.
    name = "minimetro_agent._benchmark_baseline_model"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load baseline model: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def benchmark(*, baseline_model=None, batch_sizes=(1, 2, 8), samples=100,
              warmup=10, threads=1, width=64):
    import torch
    from minimetro_agent import model as model_module
    from minimetro_agent.actions import catalog
    from minimetro_agent.model import ModelConfig, ObjectPolicyValue

    torch.set_num_threads(threads)
    visible = benchmark_observation()
    choices = catalog(visible)
    if len(choices) != 128:
        raise RuntimeError("benchmark requires a catalog of exactly 128 actions")
    torch.manual_seed(42)
    current = ObjectPolicyValue(ModelConfig(width=width)).eval()
    baseline = None
    if baseline_model is not None:
        module = load_baseline(baseline_model)
        torch.manual_seed(42)
        baseline = module.ObjectPolicyValue(module.ModelConfig(width=width)).eval()
    report = {
        "schema_version": 1,
        "scope": "CPU no-grad graph inference and action scoring; excludes catalog generation, game ticks, training and IPC",
        "fixture": {"stations": 24, "lines": 4, "trains": 8, "catalog_size": 128, "width": width},
        "python": platform.python_version(), "torch": torch.__version__,
        "torch_threads": threads, "samples": samples, "warmup": warmup,
        "architecture_version": current.config.architecture_version,
        "current_model_sha256": hashlib.sha256(Path(model_module.__file__).read_bytes()).hexdigest(),
        "baseline_model": str(Path(baseline_model).resolve()) if baseline_model else None,
        "baseline_sha256": hashlib.sha256(Path(baseline_model).read_bytes()).hexdigest() if baseline_model else None,
        "results": {},
    }
    rng = random.Random(42)
    with torch.no_grad():
        for size in batch_sizes:
            operations = {
                "current_single": lambda: [current(visible, choices) for _ in range(size)],
                "current_batch": lambda: current.forward_batch([visible] * size, [choices] * size),
            }
            if baseline is not None:
                operations["baseline_single"] = lambda: [baseline(visible, choices) for _ in range(size)]
            measurements = {name: [] for name in operations}
            for operation in operations.values():
                for _ in range(warmup):
                    operation()
            for _ in range(samples):
                # Alternate variants to avoid assigning machine-load drift to
                # one implementation merely because it ran first.
                names = list(operations)
                rng.shuffle(names)
                for name in names:
                    started = time.perf_counter()
                    operations[name]()
                    measurements[name].append(1000 * (time.perf_counter() - started))
            result = {name: {"median_ms": statistics.median(values),
                             "p95_ms": sorted(values)[math.ceil(.95 * len(values)) - 1]}
                      for name, values in measurements.items()}
            result["batch_vs_single_speedup"] = (result["current_single"]["median_ms"]
                                                   / result["current_batch"]["median_ms"])
            if baseline is not None:
                result["baseline_speedup"] = (result["baseline_single"]["median_ms"]
                                               / result["current_batch"]["median_ms"])
            report["results"][str(size)] = result
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-model", type=Path, help="saved model.py to compare with the current implementation")
    parser.add_argument("--batch-sizes", nargs="+", type=positive, default=[1, 2, 8])
    parser.add_argument("--samples", type=positive, default=100)
    parser.add_argument("--warmup", type=positive, default=10)
    parser.add_argument("--threads", type=positive, default=1)
    parser.add_argument("--width", type=positive, default=64)
    parser.add_argument("--output", type=Path)
    arguments = vars(parser.parse_args(argv))
    output = arguments.pop("output")
    report = benchmark(**arguments)
    encoded = json.dumps(report, indent=2) + "\n"
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")


if __name__ == "__main__":
    main()
