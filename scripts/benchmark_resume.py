#!/usr/bin/env python3
"""Benchmark real resumed training in copies; never modify the source run."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import resource
import shutil
import sys
import time

sys.path.append(str(Path(__file__).resolve().parents[1] / "python"))

import torch
from benchmark_learner import state_hash
from minimetro_agent.cli import resolve_training_config
from minimetro_agent.native import native_module
from minimetro_agent.training import train


def records(path):
    return [json.loads(row) for row in path.read_text().splitlines() if row.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--episodes", type=int, default=16)
    args = parser.parse_args()
    source = args.resume.resolve()
    output = args.output.resolve()
    if output.is_relative_to(source):
        parser.error("the output must be outside the source run")
    if output.exists() or args.samples < 1 or args.episodes < 1:
        parser.error("use a new output path and positive sample/episode counts")
    source_hash = hashlib.sha256((source / "checkpoint.pt").read_bytes()).hexdigest()
    initial = torch.load(source / "checkpoint.pt", weights_only=True, map_location="cpu")
    entries = initial.get("replay_state", {}).get("entries", [])
    start = initial["completed_episodes"]
    output.parent.mkdir(parents=True, exist_ok=True)
    root = output.with_suffix(".runs")
    root.mkdir(exist_ok=False)
    measurements = []
    for repeat in range(args.samples):
        destination = root / str(repeat)
        destination.mkdir()
        for name in ("manifest.json", "checkpoint.pt", "best.pt"):
            if (source / name).exists():
                shutil.copy2(source / name, destination / name)
        (destination / "replay").mkdir()
        for entry in entries:
            shutil.copy2(source / "replay" / entry["file"], destination / "replay" / entry["file"])
        config = resolve_training_config({"episodes": start + args.episodes, "forever": False,
                                           "catalog_workers": 4, "lazy_inference": True,
                                           "compile_model": False}, resume=destination)
        cpu_before = resource.getrusage(resource.RUSAGE_SELF)
        started = time.perf_counter()
        train(config, resume=destination, allow_source_change=True)
        elapsed = time.perf_counter() - started
        cpu_after = resource.getrusage(resource.RUSAGE_SELF)
        metrics = records(destination / "metrics.jsonl")
        phases = records(destination / "performance.jsonl")
        learning = records(destination / "learning.jsonl")
        final = torch.load(destination / "checkpoint.pt", weights_only=True)
        traces = [[{key: row[key] for key in ("tick", "plan", "outcomes", "executed_ticks")}
                   for row in records(path) if row["type"] == "decision"]
                  for path in sorted((destination / "episodes").glob("*.jsonl"))]
        ticks = sum(row["environment_ticks"] for row in phases)
        decisions = sum(row["decisions"] for row in metrics)
        row = {"repeat": repeat, "wall_seconds": elapsed, "environment_ticks": ticks,
               "ticks_per_second": ticks / elapsed, "decisions": decisions,
               "decisions_per_second": decisions / elapsed, "episodes_per_hour": len(metrics) * 3600 / elapsed,
               "cpu_seconds": cpu_after.ru_utime + cpu_after.ru_stime - cpu_before.ru_utime - cpu_before.ru_stime,
               "peak_rss_mib": cpu_after.ru_maxrss / 1024,
               "scores": [value["score"] for value in metrics],
               "optimizer_steps": sum(value["optimizer_steps"] for value in learning),
               "trajectory_sha256": hashlib.sha256(json.dumps(traces, sort_keys=True).encode()).hexdigest(),
               "model_state_sha256": state_hash(final["model_state"]),
               "phases": {key: sum(value[key] for value in phases) for key in
                          ("collection_seconds", "learner_seconds", "reanalysis_seconds", "validation_seconds",
                           "replay_write_seconds", "checkpoint_seconds", "batch_seconds")}}
        measurements.append(row)
        native = Path(native_module().__file__)
        package = Path(sys.modules[train.__module__].__file__).parent
        package_hash = hashlib.sha256()
        for path in sorted(package.glob("*.py")):
            package_hash.update(path.name.encode())
            package_hash.update(path.read_bytes())
        report = {"scope": "complete resumed training: optimizer, RNG, replay, teacher and enabled overhead",
                  "input_checkpoint_sha256": source_hash, "initial_completed_episodes": start,
                  "initial_replay_entries": len(entries), "python_package": str(package),
                  "python_package_sha256": package_hash.hexdigest(),
                  "native_sha256": hashlib.sha256(native.read_bytes()).hexdigest(),
                  "torch": str(torch.__version__), "measurements": measurements}
        report["train_config"] = asdict(config)
        output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(row), flush=True)
    if hashlib.sha256((source / "checkpoint.pt").read_bytes()).hexdigest() != source_hash:
        raise RuntimeError("source checkpoint changed during the benchmark")


if __name__ == "__main__":
    main()
