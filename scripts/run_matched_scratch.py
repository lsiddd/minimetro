#!/usr/bin/env python3
"""Prepare a nine-job scratch screen; launch it only with --execute.

Each subprocess uses the caller's frozen checkout. A failed/aborted screen is
never resumed or retried by this launcher. No training occurs in prepare mode.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time

SEED = 617
BUDGET = 576000
ORDER_SEED = 701549
COMMON = {
    "seed": SEED, "training_tick_budget": BUDGET, "width": 64, "graph_layers": 2,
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


def job_order():
    rng = random.Random(ORDER_SEED)
    families = ["ppo-v4", "ppo-v5", "pqn-v6"]
    rng.shuffle(families)
    settings = {family: rng.sample([0, 1, 2], 3) for family in families}
    return [(family, settings[family][block]) for block in range(3)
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


def make_protocol(source, output, python, evaluator):
    jobs = []
    for index, (family, setting) in enumerate(job_order()):
        cfg = dict(COMMON)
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
        job_id = f"{index + 1:02d}-{family}-{label}"
        parent = output / job_id
        run_dir = parent / f"{prefix}{SEED}"
        jobs.append({"id": job_id, "family": family, "setting_index": setting,
                     "config": cfg, "job_parent": str(parent), "run_dir": str(run_dir),
                     "run_prefix": prefix, "train_argv": train_argv(python, run_dir, cfg)})
    return {"schema_version": 1, "phase": "screen", "source": str(source), "output": str(output),
            "python": python, "evaluator": str(evaluator), "snapshot": snapshot(source, evaluator),
            "training_seed": SEED, "training_tick_budget_per_job": BUDGET,
            "tick_budget_definition": "exact committed collection ticks; used-learning and discarded ticks reported separately; excludes validation, evaluation and aborted uncommitted attempts",
            "initialization": "fresh random weights per job; no initialization checkpoint, heuristic, teacher, imitation or historical replay",
            "order_seed": ORDER_SEED,
            "order_design": "three cyclic Latin blocks of one random family permutation; each family occupies each block position once; three settings independently permuted within each family",
            "resources": {"concurrent_trainers": 1, "hardware_isolation": "caller must stop competing workloads; launcher records affinity and resources, does not reserve CPUs",
                          "scoring": "PPO uses its exact lazy hierarchical sampler; Q scores the full available catalog to obtain maxQ. Both use their valid efficient collection path; compile off for all families",
                          "environment": {"PYTHONPATH": str(source / "python"), "PYTHONHASHSEED": str(SEED),
                                          "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                                          "PYTHONDONTWRITEBYTECODE": "1"}},
            "primary_endpoint": {"deployment": "greedy/deterministic", "statistic": "IQM of 16 shared development scenario scores",
                                 "horizon_ticks": 36000, "scenario_seeds": list(range(980001, 980017)),
                                 "checkpoint": "final exact-budget checkpoint only; no episode-0 evaluation or training validation/model selection"},
            "inference_scope": "screening direction/configuration only, one training seed; cannot establish family superiority, equivalence or optimality, or a training-seed confidence interval",
            "hyperparameter_budget": "three predeclared configurations per family, same committed ticks per configuration",
            "contrasts": {"ppo": "baseline GAE=.97 entropy=.005; entropy=.001 only; GAE=1 only (MC actor advantage at gamma=1 with terminal or frozen technical-tail bootstrap)",
                          "pqn": "Peng decay2000; Peng decay6000; Watkins decay6000 (single-factor contrast with Peng6000); all lambda=.95"},
            "confirmation": "future preregistered confirmation with at least three independent training seeds and equally tuned families",
            "final_test": {"seeds": list(range(990001, 990065)), "access": "untouched; never invoked by this script"},
            "failure_policy": "stop on any failed/aborted/partial/missing checkpoint or lost process handle; mark invalid; no automatic retry/resume",
            "jobs": jobs}


PROBE = r'''
import json, pathlib, torch, minimetro_agent
from minimetro_agent.model import ModelConfig, build_model
from minimetro_agent.native import native_module
torch.set_num_threads(1)
counts = {}
for version in (4,5,6):
    torch.manual_seed(617)
    network = build_model(ModelConfig(width=64, graph_layers=2, architecture_version=version, shaping_coefficient=0.))
    counts[str(version)] = sum(parameter.numel() for parameter in network.parameters())
print(json.dumps({"package": str(pathlib.Path(minimetro_agent.__file__).resolve()),
                  "native": str(pathlib.Path(native_module().__file__).resolve()),
                  "torch_version": torch.__version__, "torch_threads": torch.get_num_threads(),
                  "parameters_by_architecture": counts}))
'''


CHECKPOINT = r'''
import hashlib, json, pathlib, sys, torch
root, expected = pathlib.Path(sys.argv[1]), json.loads(sys.argv[2])
payload = torch.load(root/'checkpoint.pt', weights_only=True, map_location='cpu')
for field in ('model_state','model_config','optimizer_state','numpy_rng','python_rng','torch_rng','learning_ledger','train_config'):
    if field not in payload: raise ValueError('full checkpoint missing '+field)
if payload.get('schema_version') != 1: raise ValueError('unsupported checkpoint schema')
config = payload['train_config']
for name, value in expected.items():
    if config.get(name) != value: raise ValueError('checkpoint config mismatch: '+name)
if config.get('initial_checkpoint') or config.get('replay_sources') or config.get('search') or config.get('forever'):
    raise ValueError('scratch constraints violated')
if payload['model_config']['architecture_version'] != expected['architecture_version']: raise ValueError('wrong model')
ledger, count = payload['learning_ledger'], payload['completed_episodes']
if type(count) is not int or count < 1: raise ValueError('no completed training episodes')
if ledger.get('prior_usage_unknown', True) or ledger.get('prior_completed_episodes') != 0: raise ValueError('unknown prior usage')
if ledger['consumed_ticks'] != expected['training_tick_budget']: raise ValueError('inexact committed budget')
if ledger['used_learning_ticks']+ledger['discarded_tail_ticks'] != ledger['consumed_ticks']: raise ValueError('tick ledger mismatch')
if ledger['used_learning_decisions']+ledger['discarded_tail_decisions'] != ledger['raw_decisions']: raise ValueError('decision ledger mismatch')
if not payload['optimizer_state']['state']: raise ValueError('optimizer never updated')
final = root/'checkpoints'/f'episode-{count:06d}.pt'
checkpoint_hash = hashlib.sha256((root/'checkpoint.pt').read_bytes()).hexdigest()
if not final.is_file() or hashlib.sha256(final.read_bytes()).hexdigest()!=checkpoint_hash: raise ValueError('final checkpoint missing/inconsistent')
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
        raise ValueError("a screen job must have no resume or source-change history")
    if any((root / "episodes" / "incomplete").glob("*")):
        raise ValueError("aborted/partial collection attempts invalidate this screen job")
    if any(root.rglob("*.tmp")):
        raise ValueError("unfinished atomic artifacts invalidate this screen job")
    metrics = strict_jsonl(root / "metrics.jsonl")
    performance = strict_jsonl(root / "performance.jsonl")
    learning = strict_jsonl(root / "learning.jsonl")
    count = checkpoint["completed_episodes"]
    if [row["episode"] for row in metrics] != list(range(count)) or [row["episode"] for row in learning] != list(range(count)):
        raise ValueError("episode logs have missing, repeated or incomplete records")
    if sum(row["ticks"] for row in metrics) != BUDGET or sum(row["environment_ticks"] for row in performance) != BUDGET:
        raise ValueError("raw metrics/performance disagree with the exact committed budget")
    if not performance or performance[-1]["learning_ledger"] != checkpoint["learning_ledger"]:
        raise ValueError("performance is missing its final committed learning ledger")
    for batch in performance:
        cap, start, size = batch["collection_cap_ticks"], batch["batch_start"], batch["batch_size"]
        if not 1 <= cap <= COMMON["max_ticks"] or batch["environment_ticks"] > cap * size:
            raise ValueError("batch exceeded its recorded collection allocation")
        for row in metrics[start:start + size]:
            if not 0 <= row["ticks"] <= cap or not (row["terminal"] or row["ticks"] == cap):
                raise ValueError("collection ended before cap/terminal")
    if (root / "validation.jsonl").exists() and (root / "validation.jsonl").stat().st_size:
        raise ValueError("training validation was forbidden in the screen")
    return {"learner_seconds": sum(row["learner_seconds"] for row in performance),
            "collection_seconds": sum(row["collection_seconds"] for row in performance),
            "batches": len(performance), "optimizer_steps": sum(row["optimizer_steps"] for row in learning)}


def iqm(values):
    values = sorted(values)
    n = len(values)
    return sum(value * max(0., min(index + 1, .75 * n) - max(index, .25 * n))
               for index, value in enumerate(values)) / (.5 * n)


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
            raise RuntimeError("screen aborted by caller; no retry/resume is permitted")

    def run(arguments, log, label):
        nonlocal child
        unchanged()
        record = {"label": label, "argv": arguments, "cwd": str(source), "shell": False,
                  "started_at": now(), "status": "running", "log": str(log)}
        state.setdefault("subprocesses", []).append(record)
        started = time.perf_counter()
        with Path(log).open("xb") as file:
            child = subprocess.Popen(arguments, cwd=source, env=env, shell=False,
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
        for job in plan["jobs"]:
            if Path(job["job_parent"]).exists():
                raise ValueError(f"refusing to overwrite/retry existing job: {job['job_parent']}")
        run([plan["python"], "-c", PROBE], output / "preflight.log", "preflight")
        environment = json.loads((output / "preflight.log").read_text())
        if not Path(environment["package"]).is_relative_to(source / "python") \
                or not Path(environment["native"]).is_relative_to(source / "python"):
            raise RuntimeError("runtime imported package/native outside --source")
        state["environment"] = environment
        atomic_json(execution_path, state)
        for job in plan["jobs"]:
            parent = Path(job["job_parent"])
            parent.mkdir()
            state["status"] = "training"
            training = run(job["train_argv"], parent / "train.log", job["id"] + ":train")
            run([plan["python"], "-c", CHECKPOINT, job["run_dir"], json.dumps(job["config"])],
                parent / "checkpoint-validation.log", job["id"] + ":checkpoint_validation")
            checkpoint = json.loads((parent / "checkpoint-validation.log").read_text())
            health = validate_logs(job, checkpoint)
            record = {"id": job["id"], "family": job["family"], "status": "valid_training",
                      "setting_index": job["setting_index"], "run_dir": job["run_dir"],
                      "training_wall_seconds": training["wall_seconds"], "training_resources": training["resources"],
                      "parameter_count": environment["parameters_by_architecture"][str(job["config"]["architecture_version"])],
                      **checkpoint, **health}
            state["jobs"].append(record)
            atomic_json(execution_path, state)
            unchanged()
        # All settings are trained before development results are inspected.
        for job, record in zip(plan["jobs"], state["jobs"]):
            parent, episode = Path(job["job_parent"]), record["completed_episodes"]
            state["status"] = "development_evaluation"
            command = [plan["python"], plan["evaluator"], "--root", str(parent), "--output", str(parent / "evaluation"),
                       "--run-prefix", job["run_prefix"], "--episodes", str(episode), "--modes", "deterministic",
                       "--training-seeds", str(SEED), "--seed-start", "980001", "--scenarios", "16",
                       "--horizon", "36000", "--workers", "16"]
            evaluation = run(command, parent / "evaluate.log", job["id"] + ":evaluate")
            result = json.loads((parent / "evaluation" / f"seed-{SEED}-episode-{episode:06d}-deterministic.json").read_text())
            if result["checkpoint_sha256"] != record["checkpoint_sha256"] \
                    or result["seeds"] != list(range(980001, 980017)) or result["deterministic"] is not True \
                    or result["horizon_ticks"] != 36000 or len(result["scores"]) != 16:
                raise ValueError("evaluation output violates the predeclared endpoint")
            record.update(status="valid", development_iqm=iqm(result["scores"]),
                          development_mean=sum(result["scores"]) / 16,
                          development_scores=result["scores"], evaluation_wall_seconds=evaluation["wall_seconds"],
                          evaluation_ticks=result["evaluation_ticks"])
            atomic_json(execution_path, state)
        state.update(status="completed", ended_at=now(),
                     conclusion="screen only; one training seed cannot establish family superiority",
                     next_step="choose hypotheses/settings for preregistered >=3-seed confirmation; final test remains untouched")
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
    parser.add_argument("--python", default=sys.executable, help="absolute venv interpreter; defaults to the current interpreter")
    parser.add_argument("--evaluator", type=Path, help="defaults to --source/scripts/evaluate_scratch_checkpoints.py")
    parser.add_argument("--execute", action="store_true", help="launch the previously prepared/matching protocol")
    args = parser.parse_args(argv)
    source, output = args.source.resolve(), args.output.resolve()
    evaluator = (args.evaluator or source / "scripts/evaluate_scratch_checkpoints.py").resolve()
    if not (source / "python/minimetro_agent/pqn.py").is_file() or not evaluator.is_file():
        parser.error("source must contain the PQN core and the development evaluator")
    plan = make_protocol(source, output, os.path.abspath(args.python), evaluator)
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
