#!/usr/bin/env python3
"""Compare one/two Torch threads on an identical frozen PPO learner batch.

Use the frozen scratch package on PYTHONPATH. No environment is constructed,
no production artifact is written and no resulting weights are deployed.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import resource
import statistics
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from minimetro_agent.contracts import Decision
from minimetro_agent.hybrid import fit_hybrid
from minimetro_agent.model import ModelConfig, build_model
from minimetro_agent.planner import rejected
from minimetro_agent.plans import as_plan
from minimetro_agent.training import TrainConfig

PROJECT = Path(__file__).resolve().parents[1]
ORDER = (1, 2, 2, 1)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def state_hash(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        value = value.detach().cpu().contiguous()
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def state_distance(first, second):
    squared = reference_squared = maximum = 0.0
    changed = 0
    for name, value in first.items():
        a, b = value.detach().double(), second[name].detach().double()
        delta = a - b
        squared += float(delta.square().sum())
        reference_squared += float(a.square().sum())
        maximum = max(maximum, float(delta.abs().max()))
        changed += int(not torch.equal(value, second[name]))
    return {"l2": squared ** .5, "relative_l2": (squared / max(reference_squared, 1e-30)) ** .5,
            "max_absolute": maximum, "changed_tensors": changed}


def load_episode(path, *, episode, width):
    """Retain only adjacent decision roots; never invent a terminal observation."""
    raw = path.read_bytes()
    records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    headers = [row for row in records if row.get("type") == "episode"]
    decisions = [row for row in records if row.get("type") == "decision"]
    if len(headers) != 1 or len(decisions) < 2:
        raise ValueError(f"need one header and two or more complete decision records: {path}")
    trace = []
    for row, following_row in zip(decisions, decisions[1:]):
        before, following = row["observation"], following_row["observation"]
        behavior = row["behavior"]
        catalog, index = behavior["catalog"], behavior["action_index"]
        if not catalog or type(index) is not int or not 0 <= index < len(catalog):
            raise ValueError(f"invalid frozen behavior action in {path}")
        if as_plan(catalog[index]) != row["plan"] or row.get("teacher"):
            raise ValueError(f"benchmark requires the recorded untreated behavior policy: {path}")
        if any(not math.isfinite(float(behavior[name])) for name in ("log_probability", "value", "exploration")):
            raise ValueError(f"non-finite frozen behavior in {path}")
        hidden = torch.tensor(behavior["hidden"], dtype=torch.float32)
        if hidden.shape != (1, width) or not torch.isfinite(hidden).all():
            raise ValueError(f"invalid frozen recurrent state in {path}")
        executed = int(following["tick"]) - int(before["tick"])
        if executed < 0 or executed != row["executed_ticks"]:
            raise ValueError(f"adjacent roots do not reconcile executed ticks in {path}")
        reward = float(following["score"]) - float(before["score"])
        if not math.isfinite(reward):
            raise ValueError(f"non-finite observed reward in {path}")
        training = {**behavior, "hidden": hidden}
        decision = Decision(row["plan"], row.get("diagnostics", {}), training)
        item = {"observation": before, "next_observation": following, "decision": decision,
                "reward": reward, "executed_ticks": executed, "teacher": None,
                "outcomes": row.get("outcomes"), "rejected": rejected(row.get("outcomes"))}
        if row.get("reward_segments"):
            if not math.isclose(sum(part["reward"] for part in row["reward_segments"]), reward, abs_tol=1e-8):
                raise ValueError(f"recorded reward segments do not match adjacent scores in {path}")
            item["reward_segments"] = row["reward_segments"]
        trace.append(item)
    # The excluded decision's frozen V is a legitimate decision-root bootstrap.
    # Its later action, final result score and reported terminal flag are unused.
    cutoff = decisions[-1]
    bootstrap = float(cutoff["behavior"]["value"])
    if not math.isfinite(bootstrap):
        raise ValueError(f"non-finite excluded-root bootstrap in {path}")
    ticks = sum(item["executed_ticks"] for item in trace)
    metric = {"episode": episode, "seed": headers[0]["seed"], "terminal": False, "truncated": True,
              "bootstrap_value": bootstrap, "ticks": ticks, "tick": int(cutoff["observation"]["tick"]),
              "score": float(cutoff["observation"]["score"]), "decisions": len(trace)}
    metadata = {"episode": episode, "path": str(path.resolve()), "sha256": sha256(raw),
                "raw_decisions": len(decisions), "retained_decisions": len(trace), "retained_ticks": ticks,
                "excluded_decision_tick": metric["tick"], "frozen_root_bootstrap": bootstrap,
                "terminal": False}
    return trace, metric, metadata


def source_snapshot(source_root):
    package = source_root / "python/minimetro_agent"
    files = {str(path.relative_to(source_root)): sha256(path.read_bytes()) for path in sorted(package.glob("*.py"))}
    native_files = sorted(package.glob("*.so"))
    if not native_files:
        raise ValueError("the frozen source package has no native binary")
    files.update({str(path.relative_to(source_root)): sha256(path.read_bytes()) for path in native_files})
    return {"root": str(source_root), "files": files,
            "sha256": sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=PROJECT / "artifacts/research/scratch-20261030/ppo-raw-seed42")
    parser.add_argument("--source", type=Path, default=PROJECT / "artifacts/research/scratch-20261030/source")
    parser.add_argument("--checkpoint-episode", type=int, default=128)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.checkpoint_episode < 0 or args.count < 1:
        parser.error("checkpoint episode must be nonnegative and count positive")
    args.run, args.source, args.output = args.run.resolve(), args.source.resolve(), args.output.resolve()
    package = Path(sys.modules[build_model.__module__].__file__).resolve().parent
    if package != args.source / "python/minimetro_agent":
        parser.error(f"wrong package {package}; set PYTHONPATH={args.source / 'python'}")
    if args.output.exists():
        parser.error("refusing to overwrite an existing benchmark report")
    snapshot = source_snapshot(args.source)
    checkpoint = args.run / f"checkpoints/episode-{args.checkpoint_episode:06d}.pt"
    checkpoint_bytes = checkpoint.read_bytes()
    payload = torch.load(io.BytesIO(checkpoint_bytes), map_location="cpu", weights_only=True)
    config = TrainConfig(**payload["train_config"])
    if (payload["completed_episodes"] != args.checkpoint_episode or config.algorithm != "hybrid"
            or config.auxiliary_updates != 0 or config.search or config.teacher_coefficient != 0
            or config.gamma != 1 or payload["model_config"]["architecture_version"] != 4
            or payload["model_config"].get("shaping_coefficient", 1) != 0):
        raise ValueError("requires the matching raw-score v4 PPO checkpoint with search and auxiliary/teacher updates disabled")
    traces, metrics, inputs = [], [], []
    for episode in range(args.checkpoint_episode, args.checkpoint_episode + args.count):
        trace, metric, metadata = load_episode(args.run / f"episodes/{episode:06d}.jsonl",
                                              episode=episode, width=payload["model_config"]["width"])
        traces.append(trace)
        metrics.append(metric)
        inputs.append(metadata)
    report = {"schema_version": 1, "scope": "isolated frozen learner update; no environment, collection or deployment",
              "source": snapshot, "script_sha256": sha256(Path(__file__).read_bytes()),
              "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint_bytes),
              "completed_training_episodes": args.checkpoint_episode, "input_episodes": inputs,
              "trace_count": len(traces), "retained_decisions": sum(map(len, traces)),
              "retained_ticks": sum(row["ticks"] for row in metrics),
              "target_semantics": "truncate before final recorded decision; bootstrap its frozen V; never use terminal result scores",
              "cache_semantics": "same trace objects; each model starts with empty prepared-input and recurrent caches",
              "initial_optimizer": "deep copy of the identical checkpoint Adam state per trial",
              "initial_rng": "checkpoint Torch and Python states restored after model/optimizer construction per trial",
              "order": list(ORDER), "torch": str(torch.__version__),
              "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
              "measurements": [], "limitations": [
                  "one frozen batch and two repeats per thread count; not an isolated-host statistical speed claim",
                  "collection-prepared caches are not reconstructed; cold cache state is identical between trials",
                  "replay entries are metadata only because auxiliary_updates=0; no production archive is modified"]}
    print(json.dumps({"phase": "fixture_loaded", "traces": len(traces), "decisions": report["retained_decisions"],
                      "ticks": report["retained_ticks"], "order": list(ORDER)}), flush=True)
    states = []
    replay_state = payload.get("replay_state", {"entries": [], "seen": 0})
    for index, threads in enumerate(ORDER):
        if source_snapshot(args.source) != snapshot:
            raise RuntimeError("frozen source changed during benchmark")
        torch.set_num_threads(threads)
        model = build_model(ModelConfig(**payload["model_config"])).eval()
        model.load_state_dict(payload["model_state"])
        model.lazy_inference = config.lazy_inference
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
        optimizer.load_state_dict(deepcopy(payload["optimizer_state"]))
        replay = SimpleNamespace(entries=deepcopy(replay_state["entries"]), seen=replay_state["seen"])
        if state_hash(model.state_dict()) != state_hash(payload["model_state"]):
            raise RuntimeError("trial did not start from the frozen weights")
        torch.set_rng_state(payload["torch_rng"].clone())
        random.setstate(payload["python_rng"])
        np.random.seed(config.seed % 2**32)
        initial_rng_sha256 = sha256(torch.get_rng_state().numpy().tobytes())
        initial_cpu = time.process_time()
        started = time.perf_counter()
        update = fit_hybrid(model, optimizer, traces, metrics, config, replay)
        wall, cpu = time.perf_counter() - started, time.process_time() - initial_cpu
        final_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        states.append(final_state)
        row = {"trial": index + 1, "torch_threads": threads, "learner_seconds": wall,
               "process_cpu_seconds": cpu, "process_cpu_per_wall": cpu / max(wall, 1e-9),
               "initial_torch_rng_sha256": initial_rng_sha256,
               "final_torch_rng_sha256": sha256(torch.get_rng_state().numpy().tobytes()),
               "final_model_sha256": state_hash(final_state), "update": update,
               "distance_from_trial1": state_distance(states[0], final_state)}
        report["measurements"].append(row)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        atomic = args.output.with_suffix(args.output.suffix + ".tmp")
        atomic.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        atomic.replace(args.output)
        print(json.dumps({"trial": row["trial"], "threads": threads, "seconds": wall,
                          "updates": update["optimizer_steps"], "approx_kl": update.get("approx_kl"),
                          "gradient_norm": update.get("gradient_norm_mean"),
                          "delta_l2_from_trial1": row["distance_from_trial1"]["l2"]}), flush=True)
        del model, optimizer, replay
    if source_snapshot(args.source) != snapshot:
        raise RuntimeError("frozen source changed during benchmark")
    times = {threads: [row["learner_seconds"] for row in report["measurements"]
                      if row["torch_threads"] == threads] for threads in (1, 2)}
    report["summary"] = {"mean_learner_seconds": {str(key): statistics.fmean(value) for key, value in times.items()},
                         "two_threads_over_one_time_ratio": statistics.fmean(times[2]) / statistics.fmean(times[1]),
                         "update_counts": [row["update"]["optimizer_steps"] for row in report["measurements"]],
                         "model_distances": [{"first_trial": a + 1, "second_trial": b + 1,
                                              "threads": [ORDER[a], ORDER[b]], **state_distance(states[a], states[b])}
                                             for a in range(len(states)) for b in range(a + 1, len(states))],
                         "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["summary"], sort_keys=True), flush=True)
    return report


if __name__ == "__main__":
    main()
