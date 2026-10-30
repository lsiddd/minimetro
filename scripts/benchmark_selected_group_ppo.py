#!/usr/bin/env python3
"""Experimental ABBA beta-zero PPO update comparison on frozen data, no environment.

Use PYTHONPATH for a frozen package containing selected_log_probabilities. This
script never deploys weights or changes the trainer; --execute is mandatory.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import random
import resource
import statistics
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from benchmark_ppo_threads import PROJECT, load_episode, sha256, source_snapshot, state_distance, state_hash
from minimetro_agent.model import ModelConfig, build_model
from minimetro_agent.plans import commands
from minimetro_agent.ppo import (advantage_targets, clipped_policy_loss, current_prefix_memories, fit_batch,
                                  recurrent_sequences, recurrent_workspace, transition_reward, update_return_scale)
from minimetro_agent.training import TrainConfig
from minimetro_agent.transport_model import TransportPolicyValue

ORDER = ("full", "selected", "selected", "full")


def selected_sequence_scores(model, chunks):
    """The v4/v5 sequence_scores unroll, with selected-group scoring at its end."""
    items = [item for chunk in chunks for item in chunk["items"]]
    observations = [item["observation"] for item in items]
    training = [item["decision"].training for item in items]
    encoded = model.encode_batch(observations, contexts=[row.get("context", [0.] * 32) for row in training])
    # Matches Python/Rust plan features: consecutive known route nodes imply
    # a route_segments forward in the full path, even for unchosen groups.
    full_routes = any(sum(("station", stop) in identity for stop in action.get("stops", [])) >= 2
                      for row, identity in zip(training, encoded[1]) for candidate in row["catalog"]
                      for action in commands(candidate))
    prefixes = current_prefix_memories(model, [(chunk["trace"], chunk["start"]) for chunk in chunks])
    sequences, offset = [], 0
    for chunk in chunks:
        sequences.append(encoded[2][offset:offset + len(chunk["items"])])
        offset += len(chunk["items"])
    memories = torch.cat(recurrent_sequences(model.memory, sequences, torch.cat(prefixes)))
    metadata = model.selected_log_probabilities(observations, [row["catalog"] for row in training],
                                                [row["action_index"] for row in training], encoded, memories,
                                                explorations=[row["exploration"] for row in training])
    return metadata["log_probability"], model.value_head(memories).squeeze(-1) * model.return_scale, full_routes


def validate_config(model, config, traces):
    if (model.config.architecture_version not in {4, 5} or model.config.actor_distribution != "hierarchical"
            or model.config.shaping_coefficient != 0 or config.shaping_coefficient != 0
            or config.gamma != 1 or config.entropy_coefficient != 0
            or config.teacher_coefficient != 0 or config.auxiliary_updates != 0 or config.search
            or any(item.get("teacher") for trace in traces for item in trace)):
        raise ValueError("requires raw-score hierarchical v4/v5, gamma1, entropy/teacher/auxiliary/search0")


def fit_selected_beta_zero(model, optimizer, traces, metrics, config):
    """Script-only PPO objective; no entropy estimator or production integration."""
    validate_config(model, config, traces)
    if len(traces) != len(metrics):
        raise ValueError("provide one result per trajectory")
    chunks, all_advantages, all_targets = [], [], []
    for trace, metric in zip(traces, metrics):
        if not trace:
            continue
        values = [item["decision"].training["value"] for item in trace]
        if not all(np.isfinite(item["decision"].training["log_probability"]) for item in trace):
            raise ValueError("frozen behavior log probabilities must be finite")
        targets = advantage_targets([transition_reward(item, config) for item in trace], values,
                                    terminal=metric["terminal"], bootstrap_value=metric.get("bootstrap_value"),
                                    gamma=config.gamma, gae_lambda=config.gae_lambda,
                                    durations=[item.get("executed_ticks", config.decision_ticks) / config.decision_ticks
                                               for item in trace])
        if targets is None:
            continue
        advantages, returns = targets
        all_advantages.extend(advantages)
        all_targets.extend(returns)
        for start in range(0, len(trace), config.sequence_length):
            stop = start + config.sequence_length
            chunks.append({"trace": trace, "start": start, "items": trace[start:stop],
                           "advantages": advantages[start:stop], "returns": returns[start:stop]})
    if not chunks:
        return {"optimizer_steps": 0, "value_samples": 0, "teacher_samples": 0,
                "update_skipped": "no_complete_or_bootstrapped_trajectories"}
    mean, std = statistics.fmean(all_advantages), max(statistics.pstdev(all_advantages), 1e-8)
    for chunk in chunks:
        chunk["advantages"] = [(value - mean) / std for value in chunk["advantages"]]
    update_return_scale(model, optimizer, all_targets)
    losses, kls, clips, steps, stopped, route_fills = [], [], [], 0, False, 0
    model.train()
    for epoch in range(config.ppo_epochs):
        order = torch.randperm(len(chunks)).tolist()
        per_minibatch = max(1, config.minibatch_size // config.sequence_length)
        for offset in range(0, len(order), per_minibatch):
            selected = [chunks[index] for index in order[offset:offset + per_minibatch]]
            items = [item for chunk in selected for item in chunk["items"]]
            logp, values, full_routes = selected_sequence_scores(model, selected)
            old = values.new_tensor([item["decision"].training["log_probability"] for item in items])
            advantages = values.new_tensor([value for chunk in selected for value in chunk["advantages"]])
            targets = values.new_tensor([value for chunk in selected for value in chunk["returns"]])
            policy, kl, clipped = clipped_policy_loss(logp, old, advantages, config.clip_ratio)
            if float(kl) > config.target_kl:
                stopped = True
                break
            scale = model.return_scale.detach()
            loss = policy + config.value_coefficient * F.smooth_l1_loss(values / scale, targets / scale)
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite PPO loss; refusing to update the model")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            # AdamW must see the full path's present-zero gradients, not skip
            # their momentum/decay as it would for None. Do not touch aux heads.
            if full_routes:
                for parameter in model.route_segments.parameters():
                    if parameter.requires_grad and parameter.grad is None:
                        parameter.grad = torch.zeros_like(parameter)
                        route_fills += 1
            gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), .5)
            if not torch.isfinite(gradient):
                raise RuntimeError("non-finite PPO gradient; refusing to update the model")
            optimizer.step()
            losses.append(float(loss.detach()))
            kls.append(float(kl))
            clips.append(float(clipped))
            steps += 1
        if stopped:
            break
    model.eval()
    return {"optimizer_steps": steps, "value_samples": len(all_targets), "teacher_samples": 0,
            "loss": statistics.fmean(losses) if losses else None, "approx_kl": statistics.fmean(kls) if kls else None,
            "clip_fraction": statistics.fmean(clips) if clips else None,
            "epochs_completed": epoch if stopped else config.ppo_epochs, "kl_early_stop": stopped,
            "script_route_present_zero_fills": route_fills,
            "advantage_std": std, "return_target_mean": statistics.fmean(all_targets),
            "shaped_value_target_mean": statistics.fmean(all_targets), "return_scale": float(model.return_scale)}


def fit_trial(mode, model, optimizer, traces, metrics, config):
    if mode not in {"full", "selected"}:
        raise ValueError("unknown benchmark mode")
    validate_config(model, config, traces)
    with model.cached_features(), recurrent_workspace(model):
        model.reuse_collected_inputs()
        return (fit_batch(model, optimizer, traces, metrics, config, diagnostics=False) if mode == "full"
                else fit_selected_beta_zero(model, optimizer, traces, metrics, config))


def tree_hash(value):
    def canonical(item):
        if isinstance(item, torch.Tensor):
            return {"tensor": state_hash({"value": item})}
        if isinstance(item, np.ndarray):
            return {"array": item.tolist(), "dtype": str(item.dtype)}
        if isinstance(item, dict):
            return {str(key): canonical(child) for key, child in item.items()}
        return [canonical(child) for child in item] if isinstance(item, (list, tuple)) else item
    return sha256(json.dumps(canonical(value), sort_keys=True, separators=(",", ":")).encode())


def rng_hash():
    return tree_hash({"torch": torch.get_rng_state(), "python": random.getstate(), "numpy": np.random.get_state()})


def summarize(rows, states, optimizers):
    parity_keys = ("optimizer_steps", "epochs_completed", "kl_early_stop")
    reasons = [key for key in parity_keys if len({row["update"].get(key) for row in rows}) != 1]
    reasons += [key for key in ("initial_rng_sha256", "final_rng_sha256", "initial_optimizer_sha256")
                if len({row[key] for row in rows}) != 1]
    reasons += ["repeat_nondeterminism"] if any(state_hash(states[a]) != state_hash(states[b]) or optimizers[a] != optimizers[b]
                                              for a, b in ((0, 3), (1, 2))) else []
    numeric = all(row["distance_from_trial1"]["relative_l2"] <= 1e-5 and
                  row["distance_from_trial1"]["max_absolute"] <= 1e-4 for row in rows)
    if not numeric:
        reasons.append("numeric_parity")
    speedup = statistics.fmean(row["learner_seconds"] for row in rows if row["mode"] == "full") / statistics.fmean(
        row["learner_seconds"] for row in rows if row["mode"] == "selected")
    return {"comparable": not reasons, "incomparable_reasons": reasons, "numeric_parity": numeric,
            "numeric_bounds": {"relative_l2": 1e-5, "max_absolute": 1e-4},
            "full_over_selected_wall_speedup": speedup,
            "speed_gate_1_5x": not reasons and numeric and speedup >= 1.5,
            "model_distances": [state_distance(states[a], states[b]) for a, b in ((0, 1), (0, 3), (1, 2))]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=PROJECT / "artifacts/research/scratch-20261030/ppo-raw-seed42")
    parser.add_argument("--source", type=Path, default=PROJECT)
    parser.add_argument("--checkpoint-episode", type=int, default=128)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if not args.execute or args.checkpoint_episode < 0 or args.count < 1:
        parser.error("requires --execute, nonnegative checkpoint episode and positive count")
    args.run, args.source, args.output = args.run.resolve(), args.source.resolve(), args.output.absolute()
    package = Path(sys.modules[build_model.__module__].__file__).resolve().parent
    if package != args.source / "python/minimetro_agent" or args.output.exists() or args.output.is_symlink():
        parser.error("require the exact --source package on PYTHONPATH and a new output path")
    if not hasattr(TransportPolicyValue, "selected_log_probabilities"):
        parser.error("the frozen source must contain the selected-group utility")
    snapshot = source_snapshot(args.source)
    checkpoint = args.run / f"checkpoints/episode-{args.checkpoint_episode:06d}.pt"
    checkpoint_bytes = checkpoint.read_bytes()
    payload = torch.load(io.BytesIO(checkpoint_bytes), map_location="cpu", weights_only=True)
    config = replace(TrainConfig(**payload["train_config"]), entropy_coefficient=0.)
    if payload["completed_episodes"] != args.checkpoint_episode or config.algorithm != "hybrid":
        raise ValueError("requires the matching frozen PPO checkpoint")
    traces, metrics, inputs = [], [], []
    for episode in range(args.checkpoint_episode, args.checkpoint_episode + args.count):
        trace, metric, metadata = load_episode(args.run / f"episodes/{episode:06d}.jsonl", episode=episode,
                                              width=payload["model_config"]["width"])
        traces.append(trace)
        metrics.append(metric)
        inputs.append(metadata)
    files = {str(Path(__file__).resolve()): sha256(Path(__file__).read_bytes()),
             str(Path(__file__).with_name("benchmark_ppo_threads.py").resolve()):
             sha256(Path(__file__).with_name("benchmark_ppo_threads.py").read_bytes()),
             str(checkpoint): sha256(checkpoint_bytes), **{row["path"]: row["sha256"] for row in inputs}}
    report = {"status": "running", "scope": "frozen learner whole-update comparison only; no environment, score or deployment claim",
              "source": snapshot, "input_sha256": files, "input_episodes": inputs, "order": ORDER,
              "checkpoint": str(checkpoint), "model_config": payload["model_config"], "torch": str(torch.__version__),
              "entropy_coefficient_both": 0., "checkpoint_entropy_coefficient": payload["train_config"]["entropy_coefficient"],
              "cpu_affinity": sorted(os.sched_getaffinity(0)), "torch_threads": 1, "measurements": [],
              "target_semantics": "adjacent recorded roots; final excluded decision frozen V bootstrap; no invented terminal",
              "cache_semantics": "cold identical prepared-input/recurrent caches; timing includes targets, prefix/feature work and optimizer",
              "full_path": "fit_batch(diagnostics=False), with the same feature/prefix cache scope as fit_hybrid auxiliary0",
              "rng_semantics": "restore checkpoint Torch/Python after construction; same seeded global NumPy; collector-specific numpy_rng unused by both learners",
              "adam_graph_semantics": "preserve route_segments present-zero only if full current catalogs contain known route segments; never zero unused auxiliary heads",
              "limitations": ["one frozen batch, two repeats per mode; not learning or score evidence",
                              "full beta0 path still computes its existing entropy diagnostic; selected has no entropy term",
                              "same historical checkpoint Adam moments; beta0 is this comparison's explicit objective",
                              "ABBA does not establish isolated-host statistical speed or remove all kernel/cache warmup effects",
                              "no retuning if step counts, stopping or RNG diverge"]}
    # Shared feature-extension setup only; never construct/reset/step an environment.
    from minimetro_agent.native import native_module
    native_module()
    states, optimizers = [], []
    for index, mode in enumerate(ORDER):
        if source_snapshot(args.source) != snapshot or any(sha256(Path(path).read_bytes()) != digest for path, digest in files.items()):
            raise RuntimeError("source, scripts, checkpoint or inputs changed during comparison")
        torch.set_num_threads(1)
        model = build_model(ModelConfig(**payload["model_config"])).eval()
        model.load_state_dict(payload["model_state"])
        model.lazy_inference = config.lazy_inference
        initial_model = state_hash(model.state_dict())
        if initial_model != state_hash(payload["model_state"]):
            raise RuntimeError("trial did not start from the frozen parameters")
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
        optimizer.load_state_dict(deepcopy(payload["optimizer_state"]))
        validate_config(model, config, traces)
        torch.set_rng_state(payload["torch_rng"].clone())
        random.setstate(payload["python_rng"])
        np.random.seed(config.seed % 2**32)
        initial_rng, initial_optimizer = rng_hash(), tree_hash(optimizer.state_dict())
        started, initial_cpu = time.perf_counter(), time.process_time()
        update = fit_trial(mode, model, optimizer, traces, metrics, config)
        wall, cpu = time.perf_counter() - started, time.process_time() - initial_cpu
        states.append({name: value.detach().clone() for name, value in model.state_dict().items()})
        optimizers.append(tree_hash(optimizer.state_dict()))
        row = {"trial": index + 1, "mode": mode, "learner_seconds": wall, "process_cpu_seconds": cpu,
               "initial_model_sha256": initial_model, "final_model_sha256": state_hash(states[-1]),
               "initial_optimizer_sha256": initial_optimizer, "final_optimizer_sha256": optimizers[-1],
               "initial_rng_sha256": initial_rng, "final_rng_sha256": rng_hash(), "update": update,
               "distance_from_trial1": state_distance(states[0], states[-1]),
               "peak_process_rss_mib_cumulative": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
        report["measurements"].append(row)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temporary.replace(args.output)
        print(json.dumps({"mode": mode, "seconds": wall, "optimizer_steps": update["optimizer_steps"]}), flush=True)
        del model, optimizer
    report["summary"] = summarize(report["measurements"], states, optimizers)
    if source_snapshot(args.source) != snapshot or any(sha256(Path(path).read_bytes()) != digest for path, digest in files.items()):
        raise RuntimeError("source or inputs changed during comparison")
    report["status"] = "completed"
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    main()
