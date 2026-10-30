#!/usr/bin/env python3
"""Print a matched v4 PPO/auxiliary pilot protocol; train only with --execute.

This pilot equalizes actual training-engine ticks, not wall-clock time or the
number of decisions. Both arms archive replay and use the same hybrid wrapper;
only auxiliary_updates differs. No search, teacher, model selection or tuning.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import sys
import time

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "python"))

from minimetro_agent.cli import seed_list
from minimetro_agent.episodes import play_batch
from minimetro_agent.hybrid import fit_hybrid
from minimetro_agent.model import ModelConfig, NeuralPolicy, build_model, load_policy, model_payload
from minimetro_agent.native import native_module
from minimetro_agent.policies import FeasibleHeuristicPolicy, HeuristicPolicy
from minimetro_agent.replay import DiverseReplay
from minimetro_agent.runs import atomic_json
from minimetro_agent.training import TrainConfig

ARMS = ("ppo_v4", "auxiliary_v4")


def batch_budget(remaining, workers, horizon):
    """Every slot can reach its cap without exceeding the remaining tick budget."""
    if min(remaining, workers, horizon) < 1:
        raise ValueError("remaining ticks, workers and horizon must be positive")
    size = min(workers, remaining)
    return size, min(horizon, remaining // size)


def consumed_ticks(metrics, *, size, cap, remaining):
    ticks = [row.get("ticks") for row in metrics]
    if len(ticks) != size or any(type(value) is not int or not 0 <= value <= cap for value in ticks):
        raise RuntimeError("collector returned an invalid per-episode tick count")
    spent = sum(ticks)
    if not 0 < spent <= size * cap <= remaining:
        raise RuntimeError("collector exceeded its budget or made no progress")
    for row in metrics:
        if not row["terminal"] and (row["ticks"] != cap or row.get("bootstrap_value") is None
                                    or not math.isfinite(float(row["bootstrap_value"]))):
            raise RuntimeError("a truncated trajectory needs its full requested horizon and a frozen bootstrap")
    return spent


def learning_prefixes(traces, metrics, *, cap, decision_ticks, model):
    """Censor at a root chosen before its action, never by its later outcome.

    A decision can enter PPO only when every candidate in its recorded catalog
    could complete before the collection deadline. Once a root fails this
    check, discard its entire suffix even if that suffix later terminates or
    interrupts naturally. Raw engine interactions still count toward budget.
    """
    if len(traces) != len(metrics):
        raise ValueError("provide one metric per collected trace")
    retained, results, rows = [], [], []
    for trace, metric in zip(traces, metrics):
        prefix, result, cut_tick = trace, metric, None
        start = int(trace[0]["observation"]["tick"]) if trace else 0
        for index, item in enumerate(trace):
            root, training = item["observation"], item["decision"].training
            durations = [action.get("duration", 1) for action in training["catalog"]]
            if not durations or any(type(value) is not int or value < 1 for value in durations):
                raise ValueError("recorded catalogs require positive integer durations")
            remaining = cap - (int(root["tick"]) - start)
            if remaining < decision_ticks * max(durations):
                # training.value is frozen SHAPED V at this decision root.
                # fit_batch subtracts Phi from this public raw-return bootstrap.
                bootstrap = float(training["value"]) + model.potential(root)
                if not math.isfinite(bootstrap):
                    raise ValueError("the frozen prefix bootstrap must be finite")
                prefix, cut_tick = trace[:index], int(root["tick"])
                result = {**metric, "terminal": False, "truncated": True,
                          "bootstrap_value": bootstrap, "tick": cut_tick,
                          "ticks": sum(row["executed_ticks"] for row in prefix),
                          "score": float(root["score"]),
                          "elapsed_seconds": float(root.get("elapsed_seconds", 0.0)),
                          "decisions": len(prefix),
                          "rejected_decisions": sum(bool(row.get("rejected")) for row in prefix),
                          "metric_scope": "retained_learning_prefix_at_predictable_option_cutoff"}
                break
        used = sum(item["executed_ticks"] for item in prefix)
        discarded = int(metric["ticks"]) - used
        if discarded < 0:
            raise RuntimeError("learning prefix exceeds its collected interaction budget")
        rows.append({"seed": metric["seed"], "consumed_ticks": metric["ticks"],
                     "used_learning_ticks": used, "discarded_tail_ticks": discarded,
                     "raw_decisions": len(trace), "used_learning_decisions": len(prefix),
                     "cutoff_tick": cut_tick})
        if prefix:
            retained.append(prefix)
            results.append(result)
    return retained, results, {
        "used_learning_ticks": sum(row["used_learning_ticks"] for row in rows),
        "discarded_tail_ticks": sum(row["discarded_tail_ticks"] for row in rows),
        "used_learning_decisions": sum(row["used_learning_decisions"] for row in rows),
        "prefixes": rows,
        "scope": "predictable pre-action cutoff; retained sample counts may differ between arms"}


def balanced_order(seeds, seed):
    rng = random.Random(seed)
    seeds = list(seeds)
    rng.shuffle(seeds)
    first = rng.randrange(2)
    return [(training_seed, arm) for index, training_seed in enumerate(seeds)
            for arm in (ARMS if (index + first) % 2 == 0 else ARMS[::-1])]


def iqm(values):
    """Middle-half trimmed mean, with fractional boundary weights if needed."""
    values = np.sort(np.asarray(values, dtype=float), axis=-1)
    count = values.shape[-1]
    if count == 0:
        raise ValueError("IQM requires observations")
    positions = np.arange(count)
    weights = np.maximum(0.0, np.minimum(positions + 1, .75 * count) - np.maximum(positions, .25 * count))
    return (values * weights).sum(axis=-1) / (.5 * count)


def paired_bootstrap(first, second, *, samples=10000, seed=701549):
    """Paired two-way bootstrap: training clusters and shared scenario columns."""
    first, second = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if first.shape != second.shape or first.ndim != 2 or min(first.shape) < 1 \
            or not np.isfinite(first).all() or not np.isfinite(second).all() or samples < 1:
        raise ValueError("provide matched finite training-seed by scenario matrices and positive samples")
    rng = np.random.default_rng(seed)
    training = rng.integers(first.shape[0], size=(samples, first.shape[0]))
    scenarios = rng.integers(first.shape[1], size=(samples, first.shape[1]))
    a = first[training[:, :, None], scenarios[:, None, :]]
    b = second[training[:, :, None], scenarios[:, None, :]]
    mean_samples = (b - a).mean(axis=(1, 2))
    iqm_samples = (iqm(b) - iqm(a)).mean(axis=1)
    return {"training_seeds": first.shape[0], "scenario_seeds": first.shape[1],
            "bootstrap_samples": samples, "bootstrap_seed": seed,
            "resampling": "paired training clusters and shared scenario columns, with replacement",
            "mean_difference": float((second - first).mean()),
            "mean_difference_ci95": np.quantile(mean_samples, [.025, .975]).tolist(),
            "mean_training_iqm_difference": float((iqm(second) - iqm(first)).mean()),
            "mean_training_iqm_difference_ci95": np.quantile(iqm_samples, [.025, .975]).tolist(),
            "per_training_seed_mean_differences": (second - first).mean(axis=1).tolist(),
            "per_training_seed_iqm_differences": (iqm(second) - iqm(first)).tolist(),
            "arm_mean_scores": [float(first.mean()), float(second.mean())],
            "arm_mean_training_iqm_scores": [float(iqm(first).mean()), float(iqm(second).mean())],
            "scope": "exploratory pilot; training seeds are independent units, not all evaluation games",
            "intervals": "marginal percentile intervals; few training clusters limit precision"}


def source_snapshot():
    paths = [Path(__file__).resolve()]
    for directory, pattern in ((PROJECT / "python/minimetro_agent", "*.py"),
                               (PROJECT / "src", "*.rs"), (PROJECT / "bindings/python/src", "*.rs")):
        paths.extend(directory.rglob(pattern))
    paths.extend(PROJECT / name for name in ("Cargo.toml", "Cargo.lock", "pyproject.toml", "uv.lock",
                                            "bindings/python/Cargo.toml", "bindings/python/Cargo.lock")
                 if (PROJECT / name).is_file())
    binary = Path(native_module().__file__).resolve()
    files = {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(set(paths))}
    files[str(binary)] = hashlib.sha256(binary.read_bytes()).hexdigest()
    encoded = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    return {"sha256": hashlib.sha256(encoded).hexdigest(), "files": files}


def assert_sources_unchanged(expected):
    if source_snapshot() != expected:
        raise RuntimeError("source files or native binary changed during the pilot; results are invalid")


def state_hash(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        value = value.detach().cpu().contiguous()
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def append_jsonl(path, row):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")


def checkpoint(path, model, optimizer, config, *, role, ticks, used_ticks, episodes, rng):
    payload = {"schema_version": 1, **model_payload(model), "optimizer_state": optimizer.state_dict(),
               "train_config": asdict(config), "checkpoint_role": role,
               "resume_supported": False, "checkpoint_purpose": "evaluation and analysis, not train --resume",
               "completed_episodes": episodes, "training_engine_ticks": ticks,
               "consumed_ticks": ticks, "used_learning_ticks": used_ticks,
               "discarded_tail_ticks": ticks - used_ticks,
               "value_calibration": {"validated": False, "reason": "pilot_has_no_value_calibration"},
               "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(),
               "numpy_rng": rng.bit_generator.state}
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def train_arm(directory, config, *, tick_budget, excluded_seeds, source):
    directory.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    random.seed(config.seed)
    np.random.seed(config.seed % 2**32)
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    model = build_model(ModelConfig(width=config.width, graph_layers=config.graph_layers, architecture_version=4)).eval()
    model.lazy_inference = config.lazy_inference
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    replay = DiverseReplay(directory / "replay", capacity=config.replay_capacity, seed=config.seed)
    initial_hash = state_hash(model)
    phase = time.perf_counter()
    checkpoint(directory / "initial.pt", model, optimizer, config, role="initial", ticks=0, used_ticks=0, episodes=0, rng=rng)
    checkpoint_seconds = time.perf_counter() - phase
    engine, engine_size, ticks, episodes, batches, decisions = None, 0, 0, 0, 0, 0
    used_ticks = discarded_ticks = used_decisions = skipped_learning_batches = 0
    collection_total = learner_total = replay_total = provenance_total = prefix_total = 0.0
    try:
        while ticks < tick_budget:
            phase = time.perf_counter()
            assert_sources_unchanged(source)
            provenance_seconds = time.perf_counter() - phase
            provenance_total += provenance_seconds
            size, cap = batch_budget(tick_budget - ticks, config.workers, config.max_ticks)
            if engine is not None and engine_size != size:
                engine.close()
                engine = None
            game_seeds, policies = [], []
            for episode in range(episodes, episodes + size):
                game_seed = int(rng.integers(1, 2**62))
                while game_seed in excluded_seeds:
                    game_seed = int(rng.integers(1, 2**62))
                game_seeds.append(game_seed)
                policies.append(NeuralPolicy(model, seed=int(rng.integers(2**32)),
                                             exploration=max(.005, .05 * .999**episode)))
            phase = time.perf_counter()
            metrics, traces, engine = play_batch(
                policies, seeds=game_seeds, episodes=list(range(episodes, episodes + size)),
                decision_ticks=config.decision_ticks, max_ticks=cap, engine=engine,
                simulation_workers=config.simulation_workers, catalog_workers=config.catalog_workers)
            collection_seconds = time.perf_counter() - phase
            engine_size = size
            spent = consumed_ticks(metrics, size=size, cap=cap, remaining=tick_budget - ticks)
            if len(traces) != size or [row["seed"] for row in metrics] != game_seeds or any(
                    sum(item["executed_ticks"] for item in trace) != metric["ticks"]
                    for trace, metric in zip(traces, metrics)):
                raise RuntimeError("collector traces, seed order and episode ticks do not reconcile")
            if sum(row.get("planning_ticks", 0) for row in metrics):
                raise RuntimeError("search is disabled; unexpected extra simulated ticks")
            phase = time.perf_counter()
            learning_traces, learning_metrics, usage = learning_prefixes(
                traces, metrics, cap=cap, decision_ticks=config.decision_ticks, model=model)
            prefix_seconds = time.perf_counter() - phase
            phase = time.perf_counter()
            for trace, metric in zip(learning_traces, learning_metrics):
                replay.add(trace, metric, policy_version=batches)
            replay_seconds = time.perf_counter() - phase
            phase = time.perf_counter()
            # Identical cache/prefix handling in both arms; fit_hybrid invokes
            # the same fit_batch PPO update before its optional auxiliaries.
            if learning_traces:
                health = fit_hybrid(model, optimizer, learning_traces, learning_metrics, config, replay)
            else:
                # Do not allow replay-only auxiliary updates to consume a tiny
                # budget remainder with no eligible fresh PPO transitions.
                health = {"optimizer_steps": 0, "value_samples": 0, "auxiliary_steps": 0,
                          "update_skipped": "no_complete_option_prefix"}
                skipped_learning_batches += 1
            learner_seconds = time.perf_counter() - phase
            ticks += spent
            used_ticks += usage["used_learning_ticks"]
            discarded_ticks += usage["discarded_tail_ticks"]
            used_decisions += usage["used_learning_decisions"]
            if used_ticks + discarded_ticks != ticks:
                raise RuntimeError("consumed and retained learning ticks do not reconcile")
            episodes += size
            batches += 1
            decisions += sum(len(trace) for trace in traces)
            collection_total += collection_seconds
            learner_total += learner_seconds
            replay_total += replay_seconds
            prefix_total += prefix_seconds
            row = {"batch": batches, "episodes": episodes, "real_training_ticks": ticks,
                   "consumed_ticks": ticks, "used_learning_ticks": used_ticks,
                   "discarded_tail_ticks": discarded_ticks,
                   "raw_decisions": decisions, "used_learning_decisions": used_decisions,
                   "batch_learning_usage": usage,
                   "batch_real_ticks": spent, "remaining_ticks": tick_budget - ticks,
                   "extra_simulated_ticks": 0, "batch_size": size, "requested_horizon_ticks": cap,
                   "nominal_horizon_ticks": config.max_ticks, "budget_tail_horizon": cap < config.max_ticks,
                   "decisions": decisions, "wall_seconds": time.perf_counter() - started,
                   "collection_seconds": collection_seconds, "replay_write_seconds": replay_seconds,
                   "provenance_check_seconds": provenance_seconds, "prefix_filter_seconds": prefix_seconds,
                   "learner_seconds": learner_seconds, "collection_metrics": metrics, "health": health,
                   "retained_learning_metrics": learning_metrics,
                   "censored_episodes": sum(not metric["terminal"] for metric in metrics),
                   "collection_scores_scope": "training distribution; variable horizons, not held-out score@H"}
            append_jsonl(directory / "curve.jsonl", row)
            print(json.dumps({key: row[key] for key in (
                "batch", "consumed_ticks", "used_learning_ticks", "discarded_tail_ticks", "wall_seconds")}), flush=True)
        phase = time.perf_counter()
        assert_sources_unchanged(source)
        provenance_total += time.perf_counter() - phase
        phase = time.perf_counter()
        checkpoint(directory / "final.pt", model, optimizer, config, role="final_exact_tick_budget",
                   ticks=ticks, used_ticks=used_ticks, episodes=episodes, rng=rng)
        checkpoint_seconds += time.perf_counter() - phase
    finally:
        if engine is not None:
            engine.close()
    report = {"real_training_ticks": ticks, "requested_training_ticks": tick_budget,
              "consumed_ticks": ticks, "used_learning_ticks": used_ticks,
              "discarded_tail_ticks": discarded_ticks,
              "raw_decisions": decisions, "used_learning_decisions": used_decisions,
              "skipped_learning_batches": skipped_learning_batches, "prefix_filter_seconds": prefix_total,
              "extra_simulated_ticks": 0, "episodes": episodes, "batches": batches, "decisions": decisions,
              "training_wall_seconds": time.perf_counter() - started,
              "collection_seconds": collection_total, "learner_seconds": learner_total,
              "replay_write_seconds": replay_total, "provenance_check_seconds": provenance_total,
              "checkpoint_seconds": checkpoint_seconds, "initial_state_sha256": initial_hash,
              "final_state_sha256": state_hash(model), "final_state": "exact_tick_budget_reached",
              "budget_equalization": "consumed engine ticks only; retained learning ticks/decisions and wall-clock are measured"}
    report["other_setup_and_io_seconds"] = max(0.0, report["training_wall_seconds"] - sum(
        report[name] for name in ("collection_seconds", "learner_seconds", "replay_write_seconds",
                                 "provenance_check_seconds", "checkpoint_seconds", "prefix_filter_seconds")))
    atomic_json(directory / "training.json", report)
    return model, report


def evaluate_policies(factory, *, seeds, horizon, config, deterministic):
    results, engine, size = [], None, 0
    started = time.perf_counter()
    try:
        for start in range(0, len(seeds), config.workers):
            selected = seeds[start:start + config.workers]
            if engine is not None and size != len(selected):
                engine.close()
                engine = None
            policies = [factory(seed) for seed in selected]
            metrics, _, engine = play_batch(
                policies, seeds=selected, max_ticks=horizon, decision_ticks=config.decision_ticks,
                deterministic=deterministic, simulation_workers=config.simulation_workers,
                catalog_workers=config.catalog_workers, engine=engine, retain_inputs=False)
            size = len(selected)
            for metric in metrics:
                if not (metric["terminal"] and metric["ticks"] <= horizon or metric["ticks"] == horizon):
                    raise RuntimeError("evaluation did not observe the predefined horizon or natural termination")
            results.extend(metrics)
    finally:
        if engine is not None:
            engine.close()
    return {"objective": "score_at_horizon", "horizon_ticks": horizon, "deterministic": deterministic,
            "wall_seconds": time.perf_counter() - started,
            "environment_ticks": sum(row["ticks"] for row in results), "metrics": results}


def evaluate_model(model, **kwargs):
    return evaluate_policies(lambda seed: NeuralPolicy(model, seed=seed ^ 0x5A17), **kwargs)


def ordered_scores(result, seeds):
    by_seed = {row["seed"]: row["score"] for row in result["metrics"]}
    if len(result["metrics"]) != len(seeds) or set(by_seed) != set(seeds):
        raise RuntimeError("evaluation seed set is incomplete or duplicated")
    return [by_seed[seed] for seed in seeds]


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--execute", action="store_true")
    result.add_argument("--output", type=Path, default=PROJECT / "artifacts/research/pilot-learning")
    result.add_argument("--tick-budget", type=int, default=115200)
    result.add_argument("--train-horizon", type=int, default=36000)
    result.add_argument("--evaluation-horizon", type=int, default=36000)
    result.add_argument("--training-seeds", type=seed_list, default=[42, 137, 271])
    result.add_argument("--test-seeds", type=seed_list, default=list(range(970001, 970033)))
    result.add_argument("--order-seed", type=int, default=71129)
    result.add_argument("--bootstrap-samples", type=int, default=10000)
    result.add_argument("--workers", type=int, default=4)
    result.add_argument("--simulation-workers", type=int, default=4)
    result.add_argument("--catalog-workers", type=int, default=4)
    result.add_argument("--threads", type=int, default=2)
    result.add_argument("--width", type=int, default=128)
    result.add_argument("--graph-layers", type=int, default=4)
    return result


def make_protocol(args):
    if min(args.tick_budget, args.train_horizon, args.evaluation_horizon, args.bootstrap_samples,
           args.workers, args.simulation_workers, args.catalog_workers, args.threads, args.width) < 1 \
            or args.graph_layers < 0 or args.workers > 256:
        raise ValueError("invalid compute, model or horizon budget")
    if any(len(values) != len(set(values)) or not values for values in (args.training_seeds, args.test_seeds)):
        raise ValueError("training and test seed lists must each be nonempty and distinct")
    config = TrainConfig(algorithm="hybrid", width=args.width, graph_layers=args.graph_layers,
                         learning_rate=.0002, ppo_epochs=2, sequence_length=64, burn_in=16,
                         workers=args.workers, simulation_workers=args.simulation_workers,
                         catalog_workers=args.catalog_workers, threads=args.threads,
                         max_ticks=args.train_horizon, search=False, validation_every=0)
    configs = {arm: asdict(replace(config, auxiliary_updates=updates))
               for arm, updates in zip(ARMS, (0, 2))}
    return {"schema_version": 1, "status": "protocol_only_until_execute", "source": source_snapshot(),
            "training_seeds": args.training_seeds, "test_seeds": args.test_seeds,
            "order": balanced_order(args.training_seeds, args.order_seed), "order_seed": args.order_seed,
            "real_training_tick_budget_per_arm_per_seed": args.tick_budget,
            "train_horizon_ticks": args.train_horizon, "evaluation_horizon_ticks": args.evaluation_horizon,
            "configs": configs, "architecture_version": 4,
            "intervention": "auxiliary_updates=0 versus 2; both arms archive replay and use fit_hybrid/fit_batch",
            "selection": "final checkpoint at exact tick budget; no test or validation weight selection",
            "checkpoint_purpose": "initial/final evaluation artifacts; train --resume is not supported",
            "primary_evaluation": "stochastic policy, epsilon=0; paired score_at_horizon",
            "primary_estimand": "mean across training seeds of scenario-IQM(auxiliary) minus scenario-IQM(PPO)",
            "primary_interpretation": "exploratory screening only; interval containing zero is inconclusive, not equivalence",
            "secondary_estimands": "mean score difference and deterministic-policy results, descriptive",
            "secondary_evaluation": "deterministic hierarchical policy; no multiplicity adjustment",
            "sanity_evaluations": "initial checkpoint once per training seed and mode; deterministic heuristic/feasible once globally",
            "evaluation_accounting": "all initial/final/reference evaluations are outside the training tick budget; separate ledger",
            "exploration": "max(0.005, 0.05 * 0.999**episode), identical schedule in both arms",
            "budget_tail": "consume exact ticks; discard suffix from first root with remaining < decision_ticks * max(catalog duration)",
            "learning_cutoff": "pre-action and outcome-independent; frozen shaped V(root)+Phi(root); no empty-prefix replay or learner",
            "used_samples": "retained ticks and decisions can differ between arms; consumed ticks are equalized separately",
            "equal_budgets": "consumed engine ticks; retained learning ticks, decisions, wall-clock and episode count are NOT equalized",
            "bootstrap_samples": args.bootstrap_samples,
            "uncertainty": "paired two-way training-seed/scenario bootstrap; exploratory with few training seeds",
            "hardware": {"device": "cpu", "platform": platform.platform(), "processor": platform.processor(),
                         "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                         "torch": str(torch.__version__), "numpy": str(np.__version__)}}


def main(argv=None):
    args = parser().parse_args(argv)
    protocol = make_protocol(args)
    if not args.execute:
        print(json.dumps(protocol, indent=2))
        return protocol
    args.output.mkdir(parents=True, exist_ok=False)
    atomic_json(args.output / "protocol.json", protocol)
    torch.set_num_threads(args.threads)
    reports, evaluations, initial, initial_evaluations, references = {}, {}, {}, {}, {}
    evaluation_ledger = []

    def save_evaluation(path, result, *, role, seed=None, mode=None):
        atomic_json(path, result)
        row = {"role": role, "training_seed": seed, "mode": mode,
               "environment_ticks": result["environment_ticks"], "wall_seconds": result["wall_seconds"],
               "outside_training_budget": True, "path": str(path.relative_to(args.output))}
        evaluation_ledger.append(row)
        append_jsonl(args.output / "evaluation-ledger.jsonl", row)

    try:
        reference_config = TrainConfig(**protocol["configs"][ARMS[0]])
        for name, factory in (("heuristic", lambda seed: HeuristicPolicy()),
                              ("feasible", lambda seed: FeasibleHeuristicPolicy(seed))):
            assert_sources_unchanged(protocol["source"])
            result = evaluate_policies(factory, seeds=args.test_seeds, horizon=args.evaluation_horizon,
                                        config=reference_config, deterministic=True)
            assert_sources_unchanged(protocol["source"])
            result.update(policy=name, applies_to_modes=["stochastic", "deterministic"],
                          policy_is_deterministic=True)
            references[name] = ordered_scores(result, args.test_seeds)
            save_evaluation(args.output / f"reference-{name}.json", result, role=f"reference_{name}",
                            mode="deterministic_public_policy")
        for seed, arm in protocol["order"]:
            assert_sources_unchanged(protocol["source"])
            config = TrainConfig(**{**protocol["configs"][arm], "seed": seed})
            directory = args.output / f"seed-{seed}" / arm
            model, report = train_arm(directory, config, tick_budget=args.tick_budget,
                                       excluded_seeds=set(args.test_seeds), source=protocol["source"])
            if seed in initial and initial[seed] != report["initial_state_sha256"]:
                raise RuntimeError("paired arms did not start from identical model states")
            initial[seed] = report["initial_state_sha256"]
            reports[f"{seed}:{arm}"] = report
            if (seed, "stochastic") not in initial_evaluations:
                initial_policy, _ = load_policy(directory / "initial.pt")
                if state_hash(initial_policy.model) != initial[seed]:
                    raise RuntimeError("loaded initial checkpoint does not match its recorded model state")
                for deterministic in (False, True):
                    assert_sources_unchanged(protocol["source"])
                    mode = "deterministic" if deterministic else "stochastic"
                    result = evaluate_model(initial_policy.model, seeds=args.test_seeds,
                                             horizon=args.evaluation_horizon, config=config,
                                             deterministic=deterministic)
                    assert_sources_unchanged(protocol["source"])
                    result.update(checkpoint_role="initial", initial_state_sha256=initial[seed])
                    initial_evaluations[seed, mode] = ordered_scores(result, args.test_seeds)
                    save_evaluation(directory.parent / f"initial-evaluation-{mode}.json", result,
                                    role="initial", seed=seed, mode=mode)
            for deterministic in (False, True):
                assert_sources_unchanged(protocol["source"])
                mode = "deterministic" if deterministic else "stochastic"
                result = evaluate_model(model, seeds=args.test_seeds, horizon=args.evaluation_horizon,
                                         config=config, deterministic=deterministic)
                assert_sources_unchanged(protocol["source"])
                result.update(checkpoint_role="final", final_state_sha256=report["final_state_sha256"])
                save_evaluation(directory / f"evaluation-{mode}.json", result,
                                role=arm, seed=seed, mode=mode)
                evaluations[seed, arm, mode] = ordered_scores(result, args.test_seeds)
            atomic_json(args.output / "training-results.json", reports)
        comparisons = {}
        for mode in ("stochastic", "deterministic"):
            matrices = [[evaluations[seed, arm, mode] for seed in args.training_seeds] for arm in ARMS]
            comparisons[mode] = paired_bootstrap(*matrices, samples=args.bootstrap_samples)
            comparisons[mode]["training_seed_order"] = args.training_seeds
            comparisons[mode]["scenario_seed_order"] = args.test_seeds
            comparisons[mode]["contrast"] = "auxiliary_v4_minus_ppo_v4"
            initial_matrix = [initial_evaluations[seed, mode] for seed in args.training_seeds]
            comparisons[mode]["versus_initial"] = {
                arm: paired_bootstrap(initial_matrix, matrix, samples=args.bootstrap_samples)
                for arm, matrix in zip(ARMS, matrices)}
            comparisons[mode]["versus_public_references"] = {
                arm: {name: paired_bootstrap([scores] * len(args.training_seeds), matrix,
                                              samples=args.bootstrap_samples)
                      for name, scores in references.items()}
                for arm, matrix in zip(ARMS, matrices)}
        assert_sources_unchanged(protocol["source"])
        atomic_json(args.output / "comparisons.json", comparisons)
        atomic_json(args.output / "status.json", {"status": "completed", "arms": len(reports),
                                                  "budget_equalization": "consumed engine ticks only; retained learning samples reported separately",
                                                  "evaluation_ticks_outside_training_budget": sum(
                                                      row["environment_ticks"] for row in evaluation_ledger)})
    except BaseException as error:
        atomic_json(args.output / "status.json", {"status": "failed_or_interrupted", "arms": len(reports),
                                                  "error_type": type(error).__name__, "error": str(error)})
        raise
    return protocol


if __name__ == "__main__":
    main()
