#!/usr/bin/env python3
"""Preregister a matched scratch screen/confirmation; launch only with --execute.

Each subprocess uses the caller's frozen checkout. A failed/aborted screen is
never resumed or retried by this launcher. No training occurs in prepare mode.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time

ORDER_SEED = 701549
PHASES = {
    "screen": {"training_seeds": [617], "tick_budget": 576000,
               "scenario_seeds": list(range(980001, 980017)), "wall_budget_seconds": None},
    "confirm": {"training_seeds": [104729, 130363, 155921], "tick_budget": 2304000,
                "scenario_seeds": list(range(981001, 981033)), "wall_budget_seconds": 150.},
}
COMMON = {
    "width": 64, "graph_layers": 2,
    "workers": 16, "simulation_workers": 4, "scenario_workers": 4, "catalog_workers": 4,
    "threads": 1, "sequence_length": 64, "minibatch_size": 256, "burn_in": 16,
    "decision_ticks": 60, "max_ticks": 36000, "learning_rate": .0003,
    "gamma": 1., "shaping_coefficient": 0., "auxiliary_updates": 0,
    "teacher_coefficient": 0., "validation_every": 0, "search": False, "compile_model": False,
}


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)


def snapshot(source, evaluator):
    """Hash runtime sources, lock files, assets and the actual native binary."""
    paths = set()
    for directory in ("python/minimetro_agent", "src", "bindings", "assets"):
        root = source / directory
        for current, directories, files in os.walk(root):
            directories[:] = [name for name in directories if name not in {
                "__pycache__", "target", ".venv", "build", "dist"}]
            paths.update(Path(current) / name for name in files
                         if directory == "assets" or Path(name).suffix in {".py", ".rs", ".toml", ".so", ".pyd"})
    paths.update(source / name for name in ("Cargo.toml", "Cargo.lock", "pyproject.toml", "uv.lock",
                                          "bindings/python/Cargo.lock") if (source / name).is_file())
    files = {str(path.relative_to(source)): digest(path) for path in sorted(paths)}
    if not any(name.endswith((".so", ".pyd")) for name in files):
        raise ValueError("--source must contain its native extension, not just Python files")
    return {"source_files": files, "source_tree_sha256": hashlib.sha256(canonical(files)).hexdigest(),
            "evaluator_sha256": digest(evaluator), "launcher_sha256": digest(__file__)}


def job_order(phase="screen"):
    rng = random.Random(ORDER_SEED)
    families = ["ppo-v4", "ppo-v5", "pqn-v6"]
    rng.shuffle(families)
    if phase == "screen":
        settings = {family: rng.sample([0, 1, 2], 3) for family in families}
        return [(family, settings[family][block], PHASES[phase]["training_seeds"][0], block)
                for block in range(3) for family in families[block:] + families[:block]]
    seeds = list(PHASES[phase]["training_seeds"])
    rng.shuffle(seeds)
    winners = {"ppo-v4": 0, "ppo-v5": 2, "pqn-v6": 0}
    return [(family, winners[family], seed, block) for block, seed in enumerate(seeds)
            for family in families[block:] + families[:block]]


def train_argv(python, run_dir, config):
    arguments = [python, "-m", "minimetro_agent", "train", "--run-dir", str(run_dir)]
    for name, value in config.items():
        flag = name.replace("_", "-")
        if isinstance(value, bool):
            arguments.append("--" + ("" if value else "no-") + flag)
        else:
            arguments.extend(["--" + flag, str(value)])
    return arguments


def make_protocol(source, output, python, evaluator, *, phase="screen", expected_cpu_affinity=None,
                  background_workload="none"):
    context = PHASES[phase]
    if expected_cpu_affinity is None and phase == "confirm":
        expected_cpu_affinity = list(range(8))
    jobs = []
    for index, (family, setting, seed, block) in enumerate(job_order(phase)):
        cfg = {**COMMON, "seed": seed, "training_tick_budget": context["tick_budget"]}
        if family.startswith("ppo"):
            gae, entropy = [(.97, .005), (.97, .001), (1., .005)][setting]
            label = f"gae-{str(gae).replace('.', 'p')}-entropy-{str(entropy).replace('.', 'p')}"
            cfg.update(algorithm="hybrid", architecture_version=int(family[-1]),
                       ppo_epochs=4, gae_lambda=gae, entropy_coefficient=entropy, lazy_inference=True)
            prefix = "ppo-raw-seed"
        else:
            trace, decay = [("peng", 2000), ("peng", 6000), ("watkins", 6000)][setting]
            label = f"{trace}-epsilon-decay-{decay}"
            cfg.update(algorithm="pqn", architecture_version=6, q_epochs=4, q_lambda=.95,
                       q_trace=trace, q_epsilon_start=1., q_epsilon_end=.05,
                       q_epsilon_decay_decisions=decay, q_weight_decay=.01, lazy_inference=False)
            prefix = "pqn-raw-seed"
        job_id = f"{index + 1:02d}-{family}-{label}" + (f"-seed-{seed}" if phase == "confirm" else "")
        parent = output / job_id
        run_dir = parent / f"{prefix}{seed}"
        jobs.append({"id": job_id, "family": family, "setting_index": setting,
                     "training_seed": seed, "block": block,
                     "config": cfg, "job_parent": str(parent), "run_dir": str(run_dir),
                     "run_prefix": prefix, "train_argv": train_argv(python, run_dir, cfg)})
    return {"schema_version": 2, "phase": phase, "source": str(source), "output": str(output),
            "python": python, "evaluator": str(evaluator), "snapshot": snapshot(source, evaluator),
            "training_seeds": context["training_seeds"], "training_tick_budget_per_job": context["tick_budget"],
            "tick_budget_definition": "exact committed collection ticks; used-learning and discarded ticks reported separately; excludes validation, evaluation and aborted uncommitted attempts",
            "initialization": "fresh random weights per job; no initialization checkpoint, heuristic, teacher, imitation or historical replay",
            "order_seed": ORDER_SEED,
            "order_design": ("three cyclic Latin blocks of one random family permutation; each family occupies each block position once; "
                             + ("three settings independently permuted within each family" if phase == "screen"
                                else "one new training seed per block, seed order pre-shuffled; screen-selected settings frozen")),
            "resources": {"concurrent_trainers": 1, "expected_cpu_affinity": expected_cpu_affinity,
                          "affinity_control": "external taskset on launcher; every subprocess inherits it; launcher verifies but never changes affinity",
                          "background_workload": background_workload,
                          "background_cpu_affinity": list(range(8, 12)) if background_workload == "disjoint-8-11" else [],
                          "hardware_isolation": "CPU sets may be disjoint; CPU turbo, power, shared caches, memory bandwidth and RAM remain shared. This is not complete hardware isolation",
                          "scoring": "PPO uses its exact lazy hierarchical sampler; Q scores the full available catalog to obtain maxQ. Both use their valid efficient collection path; compile off for all families",
                          "environment": {"PYTHONPATH": str(source / "python"),
                                          "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                                          "PYTHONDONTWRITEBYTECODE": "1"}},
            "primary_endpoint": {"name": "fixed_ticks", "deployment": "PPO deployment hierarchical greedy; Q argmax raw Q",
                                 "statistic": "mean across training seeds of each seed's scenario IQM",
                                 "horizon_ticks": 36000, "scenario_seeds": context["scenario_seeds"],
                                 "workers": COMMON["workers"],
                                 "checkpoint": "final exact-budget checkpoint only; no episode-0 evaluation or training validation/model selection"},
            "secondary_endpoint": ({"name": "wall_clock", "wall_budget_seconds": context["wall_budget_seconds"],
                "selection": "last collection-batch checkpoint with performance.updated_at - training subprocess.started_at <= budget; updated_at occurs after save",
                "clock_consistency_tolerance_seconds": .25,
                "resolution": "checkpoint publication boundaries, not exact wall consumption or instantaneous RNG endpoint; report selected/next publication, slack, interval width and samples",
                "unavailable": "no qualifying performance row means unavailable; never infer episode0 availability or use a later checkpoint/mtime",
                "budget_capped": "if training finishes before deadline, use final tick-capped checkpoint and report the shortfall",
                "evaluation": "separate frozen checkpoint snapshot; same greedy scenarios/horizon as primary; all training finishes before any evaluation"}
                if context["wall_budget_seconds"] is not None else None),
            "inference_scope": ("screening direction/configuration only, one training seed; cannot establish family superiority, equivalence or optimality, or a training-seed confidence interval"
                                if phase == "screen" else "confirmation on three new paired training seeds and new shared development scenarios; limited training-cluster precision; final test untouched"),
            "hyperparameter_budget": ("three predeclared configurations per family, same committed ticks per configuration" if phase == "screen"
                                      else "one setting per family, selected by prior screen development IQM; no retuning on confirmation outcomes"),
            "contrasts": {"ppo": "baseline GAE=.97 entropy=.005; entropy=.001 only; GAE=1 only (MC actor advantage at gamma=1 with terminal or frozen technical-tail bootstrap)",
                          "pqn": "Peng decay2000; Peng decay6000; Watkins decay6000 (single-factor contrast with Peng6000); all lambda=.95"},
            "confirmation": ("future preregistered confirmation with at least three independent training seeds and equally tuned families"
                             if phase == "screen" else "PPOv4 GAE=.97 entropy=.005; PPOv5 GAE=1 entropy=.005; PQNv6 Peng lambda=.95 epsilon decay=2000 decisions, literal unchanged"),
            "statistics": {"unit": "training seed; scenario columns paired across families", "bootstrap_samples": 10000,
                           "bootstrap_seed": 120471, "method": "paired training-cluster and shared scenario-column bootstrap; marginal percentile intervals for pairwise mean-per-training-seed IQM differences; no equivalence or global optimality claim"},
            "final_test": {"seeds": list(range(990001, 990065)), "access": "untouched; never invoked by this script"},
            "failure_policy": "stop on any failed/aborted/partial/missing checkpoint or lost process handle; mark invalid; no automatic retry/resume",
            "jobs": jobs}


PROBE = r'''
import json, os, pathlib, sys, torch, minimetro_agent
from minimetro_agent.model import ModelConfig, build_model
from minimetro_agent.native import native_module
torch.set_num_threads(1)
counts = {}
for job in json.loads(sys.argv[1]):
    cfg = job['config']
    torch.manual_seed(cfg['seed'])
    network = build_model(ModelConfig(width=cfg['width'], graph_layers=cfg['graph_layers'],
                         architecture_version=cfg['architecture_version'], shaping_coefficient=cfg['shaping_coefficient']))
    counts[job['id']] = sum(parameter.numel() for parameter in network.parameters())
print(json.dumps({"package": str(pathlib.Path(minimetro_agent.__file__).resolve()),
                  "native": str(pathlib.Path(native_module().__file__).resolve()),
                  "torch_version": torch.__version__, "torch_threads": torch.get_num_threads(),
                  "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
                  "parameters_by_job": counts}))
'''


CHECKPOINT = r'''
import hashlib, json, pathlib, sys, torch
path, expected, boundary = pathlib.Path(sys.argv[1]), json.loads(sys.argv[2]), json.loads(sys.argv[3])
payload = torch.load(path, weights_only=True, map_location='cpu')
for field in ('model_state','model_config','optimizer_state','numpy_rng','python_rng','torch_rng','learning_ledger','train_config'):
    if field not in payload: raise ValueError('full checkpoint missing '+field)
if payload.get('schema_version') != 1: raise ValueError('unsupported checkpoint schema')
config = payload['train_config']
for name, value in expected.items():
    if config.get(name) != value: raise ValueError('checkpoint config mismatch: '+name)
if config.get('initial_checkpoint') or config.get('replay_sources') or config.get('search') or config.get('forever'):
    raise ValueError('scratch constraints violated')
if config['algorithm']=='hybrid' and ('replay_state' not in payload or 'prediction_calibration' not in payload):
    raise ValueError('hybrid full checkpoint is missing replay/calibration state')
if payload['model_config']['architecture_version'] != expected['architecture_version']: raise ValueError('wrong model')
ledger, count = payload['learning_ledger'], payload['completed_episodes']
if type(count) is not int or count < 1: raise ValueError('no published collection batch')
if boundary.get('completed_episodes') is not None and count != boundary['completed_episodes']: raise ValueError('wrong checkpoint episode count')
if ledger.get('prior_usage_unknown', True) or ledger.get('prior_completed_episodes') != 0: raise ValueError('unknown prior usage')
if ledger['consumed_ticks'] != boundary['consumed_ticks']: raise ValueError('inexact committed checkpoint usage')
if boundary.get('learning_ledger') is not None and ledger != boundary['learning_ledger']: raise ValueError('checkpoint ledger differs from publication row')
if ledger['used_learning_ticks']+ledger['discarded_tail_ticks'] != ledger['consumed_ticks']: raise ValueError('tick ledger mismatch')
if ledger['used_learning_decisions']+ledger['discarded_tail_decisions'] != ledger['raw_decisions']: raise ValueError('decision ledger mismatch')
if boundary.get('require_updates') and not payload['optimizer_state']['state']: raise ValueError('optimizer never updated')
checkpoint_hash = hashlib.sha256(path.read_bytes()).hexdigest()
print(json.dumps({'completed_episodes': count, 'learning_ledger': ledger,
                  'checkpoint_sha256': checkpoint_hash,
                  'epsilon_clock': {'initial_decisions': 0, 'final_decisions': ledger['raw_decisions'],
                      'start': config.get('q_epsilon_start'), 'end': config.get('q_epsilon_end'),
                      'decay_decisions': config.get('q_epsilon_decay_decisions')} if config['algorithm']=='pqn' else None}))
'''


def strict_jsonl(path):
    with Path(path).open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def validate_logs(job, checkpoint):
    root = Path(job["run_dir"])
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("status") != "completed" or manifest.get("completed_episodes") != checkpoint["completed_episodes"]:
        raise ValueError("training manifest is incomplete or aborted")
    if manifest.get("resumed_at") or manifest.get("source_changes"):
        raise ValueError("a matched job must have no resume or source-change history")
    if any((root / "episodes" / "incomplete").glob("*")):
        raise ValueError("aborted/partial collection attempts invalidate this matched job")
    if any(root.rglob("*.tmp")):
        raise ValueError("unfinished atomic artifacts invalidate this matched job")
    metrics = strict_jsonl(root / "metrics.jsonl")
    performance = strict_jsonl(root / "performance.jsonl")
    learning = strict_jsonl(root / "learning.jsonl")
    count = checkpoint["completed_episodes"]
    if [row["episode"] for row in metrics] != list(range(count)) or [row["episode"] for row in learning] != list(range(count)):
        raise ValueError("episode logs have missing, repeated or incomplete records")
    budget = job["config"]["training_tick_budget"]
    if sum(row["ticks"] for row in metrics) != budget or sum(row["environment_ticks"] for row in performance) != budget:
        raise ValueError("raw metrics/performance disagree with the exact committed budget")
    if not performance or performance[-1]["learning_ledger"] != checkpoint["learning_ledger"]:
        raise ValueError("performance is missing its final committed learning ledger")
    final = root / "checkpoints" / f"episode-{count:06d}.pt"
    if not final.is_file() or digest(final) != checkpoint["checkpoint_sha256"]:
        raise ValueError("final versioned checkpoint is missing or inconsistent")
    expected_start = 0
    for batch in performance:
        cap, start, size = batch["collection_cap_ticks"], batch["batch_start"], batch["batch_size"]
        if start != expected_start or batch["episode"] + 1 != start + size:
            raise ValueError("performance batches are missing, repeated or out of order")
        expected_start = start + size
        if not 1 <= cap <= job["config"]["max_ticks"] or batch["environment_ticks"] > cap * size:
            raise ValueError("batch exceeded its recorded collection allocation")
        for row in metrics[start:start + size]:
            if not 0 <= row["ticks"] <= cap or not (row["terminal"] or row["ticks"] == cap):
                raise ValueError("collection ended before cap/terminal")
    if expected_start != count:
        raise ValueError("performance batches do not cover all committed episodes")
    if (root / "validation.jsonl").exists() and (root / "validation.jsonl").stat().st_size:
        raise ValueError("training validation was forbidden in this matched comparison")
    return {"learner_seconds": sum(row["learner_seconds"] for row in performance),
            "collection_seconds": sum(row["collection_seconds"] for row in performance),
            "batches": len(performance), "optimizer_steps": sum(row["optimizer_steps"] for row in learning)}


def timestamp(value):
    result = datetime.fromisoformat(value)
    if result.tzinfo is None or result.utcoffset() is None:
        raise ValueError("publication timestamps must have an explicit timezone")
    return result


def select_wall_checkpoint(performance, training, budget, *, clock_tolerance=.25):
    """Select only a batch whose post-save publication is known by the deadline.

    This operates on timestamps/ledgers, without opening weights. Episode zero
    has no performance publication and is deliberately not an inferred fallback.
    """
    if not math.isfinite(budget) or budget <= 0:
        raise ValueError("wall budget must be finite and positive")
    start, end = timestamp(training["started_at"]), timestamp(training["ended_at"])
    utc_seconds = (end - start).total_seconds()
    discrepancy = utc_seconds - training["wall_seconds"]
    if utc_seconds < 0 or abs(discrepancy) > clock_tolerance:
        raise ValueError("UTC elapsed time disagrees with monotonic subprocess time")
    publications = []
    previous = -1.
    for row in performance:
        elapsed = (timestamp(row["updated_at"]) - start).total_seconds()
        if elapsed < 0 or elapsed <= previous or elapsed > utc_seconds:
            raise ValueError("publication timestamps are negative, unordered or outside subprocess lifetime")
        count = row["episode"] + 1
        if count != row["batch_start"] + row["batch_size"]:
            raise ValueError("publication episode index/count is inconsistent")
        publications.append((elapsed, row))
        previous = elapsed
    eligible = [(elapsed, row) for elapsed, row in publications if elapsed <= budget]
    common = {"wall_budget_seconds": budget, "time_origin": training["started_at"],
              "publication_time_scope": "performance.updated_at after checkpoint save; conservative availability evidence",
              "utc_minus_monotonic_seconds": discrepancy, "clock_tolerance_seconds": clock_tolerance,
              "training_process_finished_before_deadline": utc_seconds <= budget,
              "not_exact_wall_consumption": True}
    if not eligible:
        return {**common, "available": False, "reason": "no collection-batch checkpoint published by deadline",
                "first_publication_seconds": publications[0][0] if publications else None,
                "initial_checkpoint": "availability was not observed; no inferred fallback"}
    elapsed, selected = eligible[-1]
    following = next((seconds for seconds, _ in publications if seconds > elapsed), None)
    return {**common, "available": True, "completed_episodes": selected["episode"] + 1,
            "published_at": selected["updated_at"], "checkpoint_available_seconds": elapsed,
            "slack_seconds": budget - elapsed, "next_publication_seconds": following,
            "publication_interval_seconds": following - elapsed if following is not None else None,
            "final_batch_selected": selected is publications[-1][1],
            "learning_ledger": dict(selected["learning_ledger"])}


def freeze_wall_checkpoint(job, selection):
    """Copy the selected version once; no live checkpoint.pt or mtime fallback."""
    count = selection["completed_episodes"]
    source = Path(job["run_dir"]) / "checkpoints" / f"episode-{count:06d}.pt"
    if not source.is_file():
        raise ValueError(f"selected wall checkpoint is missing: {source}")
    data = source.read_bytes()
    frozen_hash = hashlib.sha256(data).hexdigest()
    parent = Path(job["job_parent"]) / "snapshots" / "wall_clock"
    checkpoint = parent / f"{job['run_prefix']}{job['training_seed']}" / "checkpoints" / source.name
    checkpoint.parent.mkdir(parents=True, exist_ok=False)
    with checkpoint.open("xb") as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())
    if digest(checkpoint) != frozen_hash:
        raise RuntimeError("frozen wall checkpoint copy differs from its source bytes")
    return {**selection, "source_checkpoint": str(source), "snapshot_root": str(parent),
            "checkpoint_path": str(checkpoint), "checkpoint_sha256": frozen_hash,
            "tick_budget_capped": selection["learning_ledger"]["consumed_ticks"] == job["config"]["training_tick_budget"],
            "sample_scope": "the selected publication ledger, not the final training ledger"}


def parse_cpu_affinity(value):
    cpus = set()
    try:
        for part in value.split(","):
            if "-" in part:
                first, last = map(int, part.split("-"))
                if last < first:
                    raise ValueError
                cpus.update(range(first, last + 1))
            else:
                cpus.add(int(part))
        if not cpus or min(cpus) < 0 or len(cpus) > 4096:
            raise ValueError
    except ValueError as error:
        raise argparse.ArgumentTypeError("use CPU IDs/ranges, e.g. 0-7 or 0,2,4") from error
    return sorted(cpus)


def cpu_topology(cpus):
    result = {}
    for cpu in cpus or []:
        root = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        result[str(cpu)] = {name: (root / name).read_text().strip() if (root / name).is_file() else None
                            for name in ("physical_package_id", "core_id", "thread_siblings_list")}
    return result


def iqm(values):
    values = sorted(values)
    n = len(values)
    return sum(value * max(0., min(index + 1, .75 * n) - max(index, .25 * n))
               for index, value in enumerate(values)) / (.5 * n)


def paired_iqm_bootstrap(first, second, *, samples=10000, seed=120471):
    if len(first) != len(second) or not first or not first[0] or samples < 1:
        raise ValueError("require paired nonempty training-by-scenario matrices")
    rows, columns = len(first), len(first[0])
    if any(len(row) != columns or not all(math.isfinite(x) for x in row) for row in first + second):
        raise ValueError("require complete finite paired scenario matrices")
    rng, differences = random.Random(seed), []
    for _ in range(samples):
        selected_rows = rng.choices(range(rows), k=rows)
        selected_columns = rng.choices(range(columns), k=columns)
        differences.append(sum(iqm([second[row][column] for column in selected_columns])
                               - iqm([first[row][column] for column in selected_columns])
                               for row in selected_rows) / rows)
    differences.sort()

    def percentile(fraction):
        position = fraction * (samples - 1)
        low = int(position)
        high = min(low + 1, samples - 1)
        return differences[low] + (position - low) * (differences[high] - differences[low])

    observed = [iqm(b) - iqm(a) for a, b in zip(first, second)]
    return {"difference_second_minus_first": sum(observed) / rows,
            "per_training_seed_iqm_differences": observed,
            "ci95": [percentile(.025), percentile(.975)], "bootstrap_samples": samples,
            "training_clusters": rows, "scenario_columns": columns,
            "scope": "paired two-way percentile bootstrap; marginal intervals, few training clusters; no equivalence or global-optimality inference"}


def summarize_confirmation(plan, records):
    if plan["phase"] != "confirm":
        return None
    families = ("ppo-v4", "ppo-v5", "pqn-v6")
    seeds = plan["training_seeds"]
    results = {}
    for endpoint in ("fixed_ticks", "wall_clock"):
        matrices, missing = {}, []
        for family in families:
            indexed = {row["training_seed"]: row["endpoints"].get(endpoint, {})
                       for row in records if row["family"] == family}
            if any(not indexed.get(seed, {}).get("available") or "scores" not in indexed[seed] for seed in seeds):
                missing.append(family)
            else:
                matrices[family] = [indexed[seed]["scores"] for seed in seeds]
        summary = {"training_seed_order": seeds, "scenario_seed_order": plan["primary_endpoint"]["scenario_seeds"],
                   "score_matrices": matrices, "missing_complete_family_matrices": missing,
                   "mean_per_training_seed_iqm": {family: sum(map(iqm, values)) / len(values)
                                                   for family, values in matrices.items()}}
        if not missing:
            summary["pairwise"] = {f"{first}__{second}": paired_iqm_bootstrap(
                matrices[first], matrices[second], samples=plan["statistics"]["bootstrap_samples"],
                seed=plan["statistics"]["bootstrap_seed"])
                for index, first in enumerate(families) for second in families[index + 1:]}
        results[endpoint] = summary
    return results


def execute(plan):
    output, source = Path(plan["output"]), Path(plan["source"])
    execution_path = output / "execution.json"
    state = {"status": "starting", "started_at": now(), "pid": os.getpid(),
             "protocol_sha256": hashlib.sha256(canonical(plan)).hexdigest(), "jobs": [],
             "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None}
    # A stale 'running' file is deliberately not a resume authorization.
    with execution_path.open("x", encoding="utf-8") as file:
        json.dump(state, file)
    env = dict(os.environ)
    env.pop("PYTHONHOME", None)
    env.update(plan["resources"]["environment"])
    child = None
    requests = 0

    def stop(_kind, _frame):
        nonlocal requests
        requests += 1
        state["stop_requested"] = True
        if child is not None and child.returncode is None:
            try:
                os.killpg(child.pid, signal.SIGTERM if requests == 1 else signal.SIGKILL)
            except ProcessLookupError:
                pass

    previous = {kind: signal.signal(kind, stop) for kind in (signal.SIGINT, signal.SIGTERM)}

    def unchanged():
        if snapshot(source, Path(plan["evaluator"])) != plan["snapshot"]:
            raise RuntimeError("frozen sources, native extension, evaluator or launcher changed")
        if requests:
            raise RuntimeError("matched comparison aborted by caller; no retry/resume is permitted")
        if hasattr(os, "sched_getaffinity") and sorted(os.sched_getaffinity(0)) != state["cpu_affinity"]:
            raise RuntimeError("launcher CPU affinity changed during the comparison")

    def run(arguments, log, label, *, seed):
        nonlocal child
        unchanged()
        record = {"label": label, "argv": arguments, "cwd": str(source), "shell": False,
                  "started_at": now(), "status": "running", "log": str(log),
                  "cpu_affinity": state["cpu_affinity"], "python_hash_seed": seed}
        state.setdefault("subprocesses", []).append(record)
        started = time.perf_counter()
        with Path(log).open("xb") as file:
            child = subprocess.Popen(arguments, cwd=source, env={**env, "PYTHONHASHSEED": str(seed)}, shell=False,
                                     stdout=file, stderr=subprocess.STDOUT, start_new_session=True)
            record["pid"] = child.pid
            atomic_json(execution_path, state)
            while True:
                try:
                    pid, status, usage = os.wait4(child.pid, 0)
                    break
                except InterruptedError:
                    continue
            if pid != child.pid:
                raise RuntimeError("lost subprocess handle; screen invalid")
            child.returncode = os.waitstatus_to_exitcode(status)
        record.update(ended_at=now(), wall_seconds=time.perf_counter() - started,
                      returncode=child.returncode, status="completed" if child.returncode == 0 else "failed",
                      resources={"user_cpu_seconds": usage.ru_utime, "system_cpu_seconds": usage.ru_stime,
                                 "max_rss_kib": usage.ru_maxrss, "minor_page_faults": usage.ru_minflt,
                                 "major_page_faults": usage.ru_majflt,
                                 "voluntary_context_switches": usage.ru_nvcsw,
                                 "involuntary_context_switches": usage.ru_nivcsw})
        atomic_json(execution_path, state)
        if child.returncode != 0:
            raise RuntimeError(f"{label} failed ({child.returncode}); inspect {log}")
        unchanged()
        return record

    try:
        unchanged()
        expected = plan["resources"]["expected_cpu_affinity"]
        if expected is not None and state["cpu_affinity"] != expected:
            raise ValueError("launcher affinity differs from the protocol; apply external taskset before --execute")
        background = plan["resources"]["background_cpu_affinity"]
        if set(state["cpu_affinity"] or []) & set(background):
            raise ValueError("comparison affinity overlaps the declared background CPUs")
        state["cpu_topology"] = cpu_topology(state["cpu_affinity"])
        state["background_cpu_topology"] = cpu_topology(background)
        for job in plan["jobs"]:
            if Path(job["job_parent"]).exists():
                raise ValueError(f"refusing to overwrite/retry existing job: {job['job_parent']}")
        run([plan["python"], "-c", PROBE, json.dumps(plan["jobs"])], output / "preflight.log", "preflight",
            seed=plan["training_seeds"][0])
        environment = json.loads((output / "preflight.log").read_text())
        if not Path(environment["package"]).is_relative_to(source / "python") \
                or not Path(environment["native"]).is_relative_to(source / "python"):
            raise RuntimeError("runtime imported package/native outside --source")
        if environment["cpu_affinity"] != state["cpu_affinity"]:
            raise RuntimeError("subprocess did not inherit the launcher's CPU affinity")
        state["environment"] = environment
        atomic_json(execution_path, state)
        for job in plan["jobs"]:
            parent = Path(job["job_parent"])
            parent.mkdir()
            state["status"] = "training"
            seed = job["training_seed"]
            training = run(job["train_argv"], parent / "train.log", job["id"] + ":train", seed=seed)
            final_path = Path(job["run_dir"]) / "checkpoint.pt"
            boundary = {"consumed_ticks": job["config"]["training_tick_budget"], "require_updates": True}
            run([plan["python"], "-c", CHECKPOINT, str(final_path), json.dumps(job["config"]), json.dumps(boundary)],
                parent / "checkpoint-validation.log", job["id"] + ":checkpoint_validation", seed=seed)
            checkpoint = json.loads((parent / "checkpoint-validation.log").read_text())
            health = validate_logs(job, checkpoint)
            record = {"id": job["id"], "family": job["family"], "status": "valid_training",
                      "training_seed": seed,
                      "setting_index": job["setting_index"], "run_dir": job["run_dir"],
                      "training_wall_seconds": training["wall_seconds"], "training_resources": training["resources"],
                      "parameter_count": environment["parameters_by_job"][job["id"]],
                      **checkpoint, **health}
            final_version = Path(job["run_dir"]) / "checkpoints" / f"episode-{checkpoint['completed_episodes']:06d}.pt"
            record["endpoints"] = {"fixed_ticks": {"available": True, "snapshot_root": str(parent),
                "checkpoint_path": str(final_version), **checkpoint}}
            if plan["secondary_endpoint"] is not None:
                endpoint = plan["secondary_endpoint"]
                try:
                    selection = select_wall_checkpoint(strict_jsonl(Path(job["run_dir"]) / "performance.jsonl"),
                        training, endpoint["wall_budget_seconds"],
                        clock_tolerance=endpoint["clock_consistency_tolerance_seconds"])
                except ValueError as error:
                    selection = {"available": False, "reason": f"unreliable publication clock: {error}"}
                if selection["available"]:
                    selection = freeze_wall_checkpoint(job, selection)
                    boundary = {"consumed_ticks": selection["learning_ledger"]["consumed_ticks"],
                                "completed_episodes": selection["completed_episodes"],
                                "learning_ledger": selection["learning_ledger"], "require_updates": False}
                    run([plan["python"], "-c", CHECKPOINT, selection["checkpoint_path"],
                         json.dumps(job["config"]), json.dumps(boundary)], parent / "wall-checkpoint-validation.log",
                        job["id"] + ":wall_checkpoint_validation", seed=seed)
                    validated = json.loads((parent / "wall-checkpoint-validation.log").read_text())
                    if validated["checkpoint_sha256"] != selection["checkpoint_sha256"]:
                        raise ValueError("wall snapshot changed while being validated")
                    selection["epsilon_clock"] = validated["epsilon_clock"]
                record["endpoints"]["wall_clock"] = selection
            state["jobs"].append(record)
            atomic_json(execution_path, state)
            unchanged()
        # All settings are trained before development results are inspected.
        for job, record in zip(plan["jobs"], state["jobs"]):
            parent, seed = Path(job["job_parent"]), job["training_seed"]
            state["status"] = "development_evaluation"
            context = plan["primary_endpoint"]
            scenarios = context["scenario_seeds"]
            for name, endpoint in record["endpoints"].items():
                if not endpoint["available"]:
                    continue
                episode = endpoint["completed_episodes"]
                if digest(endpoint["checkpoint_path"]) != endpoint["checkpoint_sha256"]:
                    raise ValueError("selected checkpoint changed before evaluation")
                evaluation_output = parent / ("evaluation" if name == "fixed_ticks" else "evaluation-wall-clock")
                command = [plan["python"], plan["evaluator"], "--root", endpoint["snapshot_root"],
                           "--output", str(evaluation_output), "--run-prefix", job["run_prefix"],
                           "--episodes", str(episode), "--modes", "deterministic", "--training-seeds", str(seed),
                           "--seed-start", str(scenarios[0]), "--scenarios", str(len(scenarios)),
                           "--horizon", str(context["horizon_ticks"]), "--workers", str(context["workers"])]
                evaluation = run(command, parent / f"evaluate-{name}.log", job["id"] + ":evaluate:" + name, seed=seed)
                result = json.loads((evaluation_output / f"seed-{seed}-episode-{episode:06d}-deterministic.json").read_text())
                if result["checkpoint_sha256"] != endpoint["checkpoint_sha256"] \
                        or result["seeds"] != scenarios or result["deterministic"] is not True \
                        or result["horizon_ticks"] != context["horizon_ticks"] or len(result["scores"]) != len(scenarios) \
                        or result["learning_ledger"] != endpoint["learning_ledger"] \
                        or digest(endpoint["checkpoint_path"]) != endpoint["checkpoint_sha256"]:
                    raise ValueError("evaluation output violates the predeclared endpoint")
                endpoint.update(iqm=iqm(result["scores"]), mean=sum(result["scores"]) / len(scenarios),
                                scores=result["scores"], evaluation_wall_seconds=evaluation["wall_seconds"],
                                evaluation_ticks=result["evaluation_ticks"], evaluation_artifact=str(evaluation_output))
            primary = record["endpoints"]["fixed_ticks"]
            record.update(status="valid", development_iqm=primary["iqm"], development_mean=primary["mean"],
                          development_scores=primary["scores"], evaluation_wall_seconds=primary["evaluation_wall_seconds"],
                          evaluation_ticks=primary["evaluation_ticks"])
            atomic_json(execution_path, state)
        state.update(status="completed", ended_at=now(),
                     comparison_statistics=summarize_confirmation(plan, state["jobs"]),
                     conclusion=plan["inference_scope"], next_step="final test remains untouched; decisions require review of paired estimates and uncertainty")
        atomic_json(execution_path, state)
        return state
    except BaseException as error:
        state.update(status="invalid", ended_at=now(), error=f"{type(error).__name__}: {error}",
                     retry_resume="forbidden; investigate and preregister a new screen directory")
        atomic_json(execution_path, state)
        raise
    finally:
        if child is not None and child.poll() is None:
            # An unexpected launcher exception must not orphan a live trainer.
            try:
                os.killpg(child.pid, signal.SIGTERM)
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            except ProcessLookupError:
                pass
        for kind, handler in previous.items():
            signal.signal(kind, handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="caller-created frozen checkout, including native extension")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=tuple(PHASES), default="screen")
    parser.add_argument("--python", default=sys.executable, help="absolute venv interpreter; defaults to the current interpreter")
    parser.add_argument("--evaluator", type=Path, help="defaults to --source/scripts/evaluate_scratch_checkpoints.py")
    parser.add_argument("--expected-cpu-affinity", type=parse_cpu_affinity,
                        help="verify external taskset CPU IDs; confirm defaults to 0-7; children inherit affinity")
    parser.add_argument("--background-workload", choices=("none", "disjoint-8-11"), default="none",
                        help="record scheduling: optional long learner on disjoint CPUs8-11, sharing turbo/cache/RAM")
    parser.add_argument("--execute", action="store_true", help="launch the previously prepared/matching protocol")
    args = parser.parse_args(argv)
    source, output = args.source.resolve(), args.output.resolve()
    evaluator = (args.evaluator or source / "scripts/evaluate_scratch_checkpoints.py").resolve()
    if not (source / "python/minimetro_agent/pqn.py").is_file() or not evaluator.is_file():
        parser.error("source must contain the PQN core and the development evaluator")
    plan = make_protocol(source, output, os.path.abspath(args.python), evaluator, phase=args.phase,
                         expected_cpu_affinity=args.expected_cpu_affinity, background_workload=args.background_workload)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "protocol.json"
    if path.exists():
        recorded = json.loads(path.read_text())
        if recorded["protocol"] != plan or recorded["protocol_sha256"] != hashlib.sha256(canonical(plan)).hexdigest():
            raise ValueError("refusing to overwrite a different protocol; use a new output directory")
    else:
        if any(output.iterdir()):
            raise ValueError("prepare requires an empty output directory")
        atomic_json(path, {"prepared_at": now(), "protocol_sha256": hashlib.sha256(canonical(plan)).hexdigest(),
                           "protocol": plan})
    print(json.dumps({"protocol": str(path), "jobs": [job["id"] for job in plan["jobs"]],
                      "execute": args.execute, "training_started": False}), flush=True)
    if args.execute:
        execute(plan)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
