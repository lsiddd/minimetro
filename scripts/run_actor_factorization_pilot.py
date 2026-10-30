#!/usr/bin/env python3
"""Prepare a paired scratch actor-factorization pilot; run only with --execute.

The common matched driver owns process/resource/checkpoint validation. This
adapter supplies six v4 jobs, actor-specific preflight checks and paired
statistics, without changing that driver's existing screen or confirmation.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sys

_SPEC = importlib.util.spec_from_file_location(
    "actor_pilot_matched_core", Path(__file__).with_name("run_matched_scratch.py"))
core = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(core)

TRAINING_SEEDS = (6229, 8713, 9901)
SCENARIO_SEEDS = tuple(range(982001, 982017))
TICK_BUDGET = 576000
ORDER_SEED = 493871
MODES = ("hierarchical", "joint")


def snapshot(source, evaluator):
    return {**core.snapshot(source, evaluator), "actor_pilot_sha256": core.digest(__file__)}


def job_order():
    rng = random.Random(ORDER_SEED)
    seeds, modes = list(TRAINING_SEEDS), list(MODES)
    rng.shuffle(seeds)
    rng.shuffle(modes)
    return [(mode, seed, block) for block, seed in enumerate(seeds)
            for mode in (modes if block % 2 == 0 else modes[::-1])]


def make_protocol(source, output, python, evaluator, *, background_workload="disjoint-8-11"):
    plan = core.make_protocol(source, output, python, evaluator, phase="confirm",
                              expected_cpu_affinity=list(range(8)),
                              background_workload=background_workload)
    jobs = []
    for index, (mode, seed, block) in enumerate(job_order()):
        cfg = {**core.COMMON, "seed": seed, "training_tick_budget": TICK_BUDGET,
               "algorithm": "hybrid", "architecture_version": 4, "actor_distribution": mode,
               "ppo_epochs": 4, "gae_lambda": .97, "entropy_coefficient": .005,
               "lazy_inference": mode == "hierarchical"}
        identity = f"{index + 1:02d}-{mode}-seed-{seed}"
        parent = output / identity
        prefix = "ppo-raw-seed"
        run_dir = parent / f"{prefix}{seed}"
        jobs.append({"id": identity, "family": mode, "setting_index": 0,
                     "training_seed": seed, "block": block, "config": cfg,
                     "job_parent": str(parent), "run_dir": str(run_dir), "run_prefix": prefix,
                     "train_argv": core.train_argv(python, run_dir, cfg)})
    plan.update(phase="actor_factorization_pilot", snapshot=snapshot(source, evaluator), jobs=jobs,
                training_seeds=list(TRAINING_SEEDS), training_tick_budget_per_job=TICK_BUDGET,
                order_seed=ORDER_SEED,
                order_design="three paired seed blocks, seed order shuffled; randomized first mode then alternating order; first/second positions balanced as closely as possible (2:1 because three blocks)",
                hyperparameter_budget="one literal setting per mode, no tuning or checkpoint selection; identical network capacity, physical inputs, learner and reward",
                contrasts={"changed": "actor_distribution hierarchical -> joint",
                           "required_execution": "hierarchical uses its efficient exact lazy sampler; joint must score the complete catalog; this unavoidable cost is reported, with no decoder change",
                           "joint_energy": "raw plan score + family head + object head + log typed grammar prior, normalized once across all available complete plans"},
                confirmation="a directional pilot; any promising result needs a larger independently preregistered budget/scenario confirmation",
                inference_scope="three new paired training seeds and sixteen new shared development scenarios; limited cluster precision, short training budget, final test untouched; no global superiority or >1000 claim",
                hypothesis="candidate-dependent object/family marginals remove a concrete actor expressivity restriction and may improve passenger returns enough to repay full-catalog inference",
                decision_rules={"invalid": "any nonfinite update or failed/aborted/missing/inconsistent checkpoint invalidates the pilot; no retry or resume",
                                "kill_at_this_budget": "upper95% fixed-tick IQM difference <=0 abandons this configuration as an immediate improvement, not every joint actor",
                                "advance": "fixed-tick lower95% IQM difference >0 and point IQM gain >=10%, followed by explicit wall-cost review; pilot success is not final evidence",
                                "wall_risk": "upper95% wall-endpoint difference <=0 rejects a wall-efficiency benefit; sample gains alone do not justify calling the system faster",
                                "uncertain": "interval crossing0 or missing wall matrices means uncertainty; never equivalence or invented wall superiority"})
    plan["resources"]["scoring"] = "hierarchical: efficient exact lazy sampling; joint: full available catalog; compile off, same architecture/heads/parameter count; wall and real collection ticks reported separately"
    plan["primary_endpoint"].update(deployment="same existing hierarchical modal decoder for both actor distributions",
                                      scenario_seeds=list(SCENARIO_SEEDS))
    return plan


PROBE = r'''
import hashlib, json, os, pathlib, sys, torch, minimetro_agent
from minimetro_agent.model import ModelConfig, build_model
from minimetro_agent.native import native_module
torch.set_num_threads(1)
counts, initial, by_seed, modes = {}, {}, {}, {}
for job in json.loads(sys.argv[1]):
    cfg = job['config']
    torch.manual_seed(cfg['seed'])
    model_config = ModelConfig(width=cfg['width'], graph_layers=cfg['graph_layers'],
        architecture_version=cfg['architecture_version'], shaping_coefficient=cfg['shaping_coefficient'],
        actor_distribution=cfg['actor_distribution'])
    network = build_model(model_config)
    if network.config.actor_distribution != cfg['actor_distribution']:
        raise ValueError('runtime did not construct requested actor distribution')
    if cfg['actor_distribution']=='joint' and network.lazy_inference:
        raise ValueError('joint actor incorrectly enables lazy inference')
    counts[job['id']] = sum(parameter.numel() for parameter in network.parameters())
    digest = hashlib.sha256()
    for name, value in network.state_dict().items():
        digest.update(name.encode()); digest.update(value.detach().cpu().numpy().tobytes())
    initial[job['id']] = digest.hexdigest()
    if cfg['seed'] in by_seed and by_seed[cfg['seed']] != (counts[job['id']], initial[job['id']]):
        raise ValueError('paired modes do not have identical random initial parameters/buffers')
    by_seed[cfg['seed']] = (counts[job['id']], initial[job['id']])
    modes[job['id']] = network.config.actor_distribution
print(json.dumps({'package': str(pathlib.Path(minimetro_agent.__file__).resolve()),
    'native': str(pathlib.Path(native_module().__file__).resolve()),
    'torch_version': torch.__version__, 'torch_threads': torch.get_num_threads(),
    'cpu_affinity': sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,
    'parameters_by_job': counts, 'initial_state_sha256_by_job': initial, 'actor_distribution_by_job': modes}))
'''


def checkpoint_program():
    marker = "if payload['model_config']['architecture_version'] != expected['architecture_version']: raise ValueError('wrong model')"
    if core.CHECKPOINT.count(marker) != 1:
        raise RuntimeError("common checkpoint validator changed; review actor adapter")
    checks = """
if payload['model_config'].get('actor_distribution', 'hierarchical') != expected['actor_distribution']:
    raise ValueError('wrong actor model metadata')
for name, value in payload['model_state'].items():
    if not torch.isfinite(value).all(): raise ValueError('nonfinite model tensor: '+name)
for state in payload['optimizer_state']['state'].values():
    for name, value in state.items():
        if torch.is_tensor(value) and not torch.isfinite(value).all():
            raise ValueError('nonfinite optimizer tensor: '+name)
"""
    return core.CHECKPOINT.replace(marker, marker + checks)


def summarize(plan, records):
    expected_seeds = plan["training_seeds"]
    columns = len(plan["primary_endpoint"]["scenario_seeds"])
    seen = set()
    for row in records:
        identity = row["family"], row["training_seed"]
        if identity in seen or identity[0] not in MODES or identity[1] not in expected_seeds:
            raise ValueError("unexpected or repeated actor/seed result")
        seen.add(identity)
    results = {}
    for endpoint in ("fixed_ticks", "wall_clock"):
        matrices, missing = {}, []
        for mode in MODES:
            indexed = {row["training_seed"]: row["endpoints"].get(endpoint, {})
                       for row in records if row["family"] == mode}
            if any(not indexed.get(seed, {}).get("available") or "scores" not in indexed[seed]
                   for seed in expected_seeds):
                missing.append(mode)
                continue
            matrix = [indexed[seed]["scores"] for seed in expected_seeds]
            if any(len(row) != columns or not all(math.isfinite(score) for score in row) for row in matrix):
                raise ValueError("actor result has incomplete or nonfinite scenario scores")
            matrices[mode] = matrix
        summary = {"training_seed_order": expected_seeds,
                   "scenario_seed_order": plan["primary_endpoint"]["scenario_seeds"],
                   "score_matrices": matrices, "missing_complete_mode_matrices": missing,
                   "mean_per_training_seed_iqm": {mode: sum(map(core.iqm, values)) / len(values)
                                                   for mode, values in matrices.items()},
                   "mean_return": {mode: sum(map(sum, values)) / (len(values) * columns)
                                   for mode, values in matrices.items()}}
        if not missing:
            summary["joint_minus_hierarchical"] = core.paired_iqm_bootstrap(
                matrices["hierarchical"], matrices["joint"],
                samples=plan["statistics"]["bootstrap_samples"], seed=plan["statistics"]["bootstrap_seed"])
        results[endpoint] = summary
    results["training_resources"] = [{"mode": row["family"], "training_seed": row["training_seed"],
        "wall_seconds": row.get("training_wall_seconds"), "resources": row.get("training_resources"),
        "final_ledger": row.get("learning_ledger"),
        "wall_checkpoint": {key: value for key, value in row["endpoints"].get("wall_clock", {}).items()
                            if key not in {"scores", "evaluation_artifact"}}} for row in records]
    results["scope"] = plan["inference_scope"]
    return results


def execute(plan):
    # Bind only this invocation of the generic engine, restoring it on failure.
    # Both launcher bytes and core bytes are checked before every subprocess.
    original = {name: getattr(core, name) for name in ("snapshot", "summarize_confirmation", "PROBE", "CHECKPOINT")}
    try:
        core.snapshot = lambda source, evaluator: {**original["snapshot"](source, evaluator),
                                                    "actor_pilot_sha256": core.digest(__file__)}
        core.summarize_confirmation = summarize
        core.PROBE = PROBE
        core.CHECKPOINT = checkpoint_program()
        return core.execute(plan)
    finally:
        for name, value in original.items():
            setattr(core, name, value)


def prepare(plan):
    output = Path(plan["output"])
    output.mkdir(parents=True, exist_ok=True)
    path = output / "protocol.json"
    digest = hashlib.sha256(core.canonical(plan)).hexdigest()
    if path.exists():
        recorded = json.loads(path.read_text())
        if recorded.get("protocol") != plan or recorded.get("protocol_sha256") != digest:
            raise ValueError("refusing to overwrite a different protocol; use a new output directory")
    else:
        if any(output.iterdir()):
            raise ValueError("prepare requires an empty output directory")
        core.atomic_json(path, {"prepared_at": core.now(), "protocol_sha256": digest, "protocol": plan})
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="caller-created frozen checkout with joint actor support and native extension")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--evaluator", type=Path)
    parser.add_argument("--background-workload", choices=("none", "disjoint-8-11"), default="disjoint-8-11")
    parser.add_argument("--execute", action="store_true", help="run matching protocol now; no wait/retry/resume; requires external taskset -c 0-7")
    args = parser.parse_args(argv)
    source, output = args.source.resolve(), args.output.resolve()
    evaluator = (args.evaluator or source / "scripts/evaluate_scratch_checkpoints.py").resolve()
    if not (source / "python/minimetro_agent/model.py").is_file() or not evaluator.is_file():
        parser.error("source must contain the model and fixed-checkpoint evaluator")
    plan = make_protocol(source, output, os.path.abspath(args.python), evaluator,
                         background_workload=args.background_workload)
    path = prepare(plan)
    print(json.dumps({"protocol": str(path), "jobs": [job["id"] for job in plan["jobs"]],
                      "execute": args.execute, "training_started": False}), flush=True)
    if args.execute:
        execute(plan)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
