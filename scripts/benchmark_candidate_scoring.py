#!/usr/bin/env python3
"""Cost gate for full-catalog Q control versus lazy hierarchical sampling.

This measures neural scoring on self-collected public observations. Catalog
generation, learning and transport simulation are excluded. The untrained
scalar head is only a workload proxy; no Q-learning performance is claimed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import statistics
import time

import torch

from minimetro_agent.hierarchical import select_hierarchical
from minimetro_agent.model import load_policy
from minimetro_agent.runs import atomic_json, source_identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episodes-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--roots", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=12)
    args = parser.parse_args()
    if min(args.roots, args.repeats) < 1:
        parser.error("roots and repeats must be positive")
    prototype, payload = load_policy(args.checkpoint)
    model = prototype.model
    if model.config.architecture_version != 4:
        parser.error("this initial workload gate expects the frozen v4 reference")
    manifest = json.loads((args.episodes_dir.parent / "manifest.json").read_text())
    completed = manifest["completed_episodes"]
    files = sorted(path for path in args.episodes_dir.glob("*.jsonl")
                   if path.stem.isdigit() and int(path.stem) < completed)
    if len(files) < args.roots:
        parser.error("not enough completed training episode files")
    selected = random.Random(90123).sample(files, args.roots)
    observations, inputs = [], []
    for path in selected:
        data = path.read_bytes()
        rows = [json.loads(line) for line in data.splitlines()]
        if not rows or rows[-1].get("type") != "result":
            parser.error(f"episode is not frozen/completed: {path}")
        decisions = [row for row in rows if row.get("type") == "decision"]
        index = len(decisions) // 2
        observations.append(decisions[index]["observation"])
        inputs.append({"file": str(path.resolve()), "sha256": hashlib.sha256(data).hexdigest(),
                       "decision_index": index, "tick": decisions[index]["tick"]})
    catalogs = [model.candidates(observation) for observation in observations]
    results = []
    with torch.no_grad():
        for threads in (1, 2):
            torch.set_num_threads(threads)
            for size in sorted({1, len(observations)}):
                obs, actions = observations[:size], catalogs[:size]
                hidden = torch.cat([model.initial_state() for _ in obs])
                contexts = [[0.0] * 32 for _ in obs]

                def lazy():
                    return select_hierarchical(model, obs, actions, hidden, contexts=contexts,
                                                explorations=[0.0] * size, uniforms=[.317] * size,
                                                deterministic=False)

                def full():
                    encoded = model.encode_batch(obs, contexts=contexts)
                    memory = model.memory(encoded[2], hidden)
                    embeddings, graphs, _ = model.plan_embeddings(obs, actions, encoded)
                    # Same parametric scalar MLP workload a Q controller needs,
                    # without computing policy softmax/normalization.
                    return model.action_head(torch.cat((memory[graphs], embeddings), 1))

                functions = {"lazy_actor": lazy, "full_catalog_scalar_proxy": full}
                for function in functions.values():
                    for _ in range(2):
                        function()
                timings = {name: [] for name in functions}
                for repeat in range(args.repeats):
                    order = list(functions) if repeat % 2 == 0 else list(reversed(functions))
                    for name in order:
                        started = time.perf_counter()
                        functions[name]()
                        timings[name].append((time.perf_counter() - started) * 1000)
                medians = {name: statistics.median(times) for name, times in timings.items()}
                results.append({"threads": threads, "batch_size": size,
                                "catalog_sizes": [len(candidates) for candidates in actions],
                                "milliseconds": timings, "median_milliseconds": medians,
                                "full_over_lazy_median_ratio": medians["full_catalog_scalar_proxy"] / medians["lazy_actor"]})
    atomic_json(args.output, {"schema_version": 1, "checkpoint": str(args.checkpoint.resolve()),
                "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                "checkpoint_training_episodes": payload["completed_episodes"],
                "training_data_completed_episode_boundary": completed,
                "source": source_identity(), "inputs": inputs, "results": results,
                "scope": "CPU workload estimate under shared-host contention; no training, Q accuracy or end-to-end speedup claim",
                "limitations": ["one frozen initial model and limited public roots", "fixed sampler uniform; selected group costs vary",
                                "full scalar head is a proxy, not a PQN implementation", "current action memory is zero in both workloads",
                                "catalog generation, simulation, gradients, checkpointing and replay are excluded",
                                "no cross-step feature cache; weight-independent inputs prepared per call"]})
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
