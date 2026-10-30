#!/usr/bin/env python3
"""Observe the neural teacher under one frozen checkpoint, without training.

This measures teacher eligibility, budget use, calibration and label weight.
It does not measure true counterfactual rankings or policy improvement. Teacher
callbacks leave the sampled real action unchanged and retain only small label
summaries. A single collection budget is shared across all sixteen episodes.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "python"))

from minimetro_agent.counterfactual import CounterfactualTeacher, PredictionCalibration, TeacherBudget
from minimetro_agent.episodes import play_batch
from minimetro_agent.model import NeuralPolicy, load_policy
from minimetro_agent.native import ScenarioPool, default_worker_count, native_module
from minimetro_agent.plans import family


SEEDS = tuple(range(56001, 56017))
HORIZONS = (720, 1800, 3600)
DECISION_TICKS = 60
SEARCH_EVERY = 32
TEACHER_LIMIT = 2
WARMUP_EPISODES = 16
PARTICLES = 4
CANDIDATES = 6
TOTAL_TRAINING_BUDGET = 45000
REANALYSIS_RESERVE = 17280
COLLECTION_BUDGET = TOTAL_TRAINING_BUDGET - REANALYSIS_RESERVE
POLICY_SEED_BASE = 0x615A20
TEACHER_SEED_BASE = 0x7EA000


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def source_hashes():
    paths = [Path(__file__).resolve(), *sorted((PROJECT / "python/minimetro_agent").glob("*.py"))]
    return {str(path.relative_to(PROJECT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths}


def weights_hash(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(str((str(value.dtype), tuple(value.shape))).encode())
        digest.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def save(path, report):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-ticks", type=int, choices=(9000, 36000), default=9000)
    parser.add_argument("--threads", type=int, default=min(2, default_worker_count()))
    parser.add_argument("--simulation-workers", type=int, default=default_worker_count())
    parser.add_argument("--scenario-workers", type=int, default=default_worker_count())
    parser.add_argument("--catalog-workers", type=int, default=default_worker_count())
    args = parser.parse_args(argv)
    if not args.checkpoint.is_file():
        parser.error("checkpoint must be an existing file")
    if args.output.exists():
        parser.error("refusing to overwrite an existing diagnostic report")
    if min(args.threads, args.simulation_workers, args.scenario_workers, args.catalog_workers) < 1:
        parser.error("execution worker/thread counts must be positive")
    return args


def label_summary(label, observation, decision, episode_index):
    reference, best = str(label["reference"]), str(label["best"])
    best_margin = label["advantages"][best] - label["standard_errors"][best]
    return {"episode_index": episode_index, "tick": int(observation["tick"]),
            "horizon_ticks": label["horizon_ticks"], "weight": label["weight"],
            "prediction_confidence": label["prediction_confidence"],
            "simulated_ticks": label["simulated_ticks"], "reference": int(reference), "best": int(best),
            "reference_family": family(label["catalog"][int(reference)]),
            "best_family": family(label["catalog"][int(best)]),
            "catalog_size": len(label["catalog"]), "catalog_hash": decision.diagnostics.get("catalog_hash"),
            "complete_compared_candidates": len(label["returns"]),
            "reference_mean_return": statistics.fmean(label["returns"][reference]),
            "best_mean_return": statistics.fmean(label["returns"][best]),
            "best_advantage": label["advantages"][best],
            "best_standard_error": label["standard_errors"][best],
            "best_conservative_margin": best_margin,
            "use_value": label["use_value"], "gamma": label["gamma"],
            "continuation_exploration": label["continuation_exploration"],
            "scope": label["scope"]}


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(args.threads)
    checkpoint_hash = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    loaded, payload = load_policy(args.checkpoint, seed=POLICY_SEED_BASE)
    completed = int(payload.get("completed_episodes", 0))
    if completed < WARMUP_EPISODES:
        raise ValueError("the checkpoint must already have completed the 16-episode teacher warmup")
    model = loaded.model
    if model.config.architecture_version < 4:
        raise ValueError("this diagnostic requires the current architecture-v4 neural policy")
    model.eval()
    if hasattr(model, "lazy_inference"):
        model.lazy_inference = payload.get("train_config", {}).get("lazy_inference", False)
    exploration = max(.005, .05 * .999**completed)
    gamma = float(payload.get("train_config", {}).get("gamma", 1.0))
    calibration = PredictionCalibration()
    calibration.load_state_dict(payload.get("prediction_calibration", {}))
    initial_calibration = calibration.state_dict()
    initial_confidence = {str(h): calibration.confidence(h) for h in HORIZONS}
    budget = TeacherBudget(COLLECTION_BUDGET)
    pool = ScenarioPool(workers=args.scenario_workers)
    teachers, states, callbacks = [], [], []
    engine = None
    policies = [NeuralPolicy(model, seed=POLICY_SEED_BASE + index, exploration=exploration)
                for index in range(len(SEEDS))]
    frozen_hash = weights_hash(model)
    sources = source_hashes()
    native = Path(native_module().__file__)
    binary_hash = hashlib.sha256(native.read_bytes()).hexdigest()
    report = {"schema_version": 1, "status": "running",
              "scope": "health of the current neural teacher under one frozen checkpoint and real sampled-policy continuations",
              "limitations": ["No model updates, training, action substitution, true-counterfactual ranking or policy-improvement claim.",
                              "Calibration is the existing normalized predictive-error heuristic, not a statistical confidence interval.",
                              "Teacher predictions come from approximate public scenarios, not privileged real-state branches.",
                              "A shared limited collection budget and deterministic callback order can favor earlier eligible slots.",
                              "Per-episode wall_seconds and collection_timing refer to the same whole play_batch call; do not sum them."],
              "protocol": {"environment_seeds_manifest_only": list(SEEDS), "max_ticks": args.max_ticks,
                           "decision_ticks": DECISION_TICKS, "episodes": len(SEEDS),
                           "search_every_decisions": SEARCH_EVERY, "successful_labels_limit_per_policy": TEACHER_LIMIT,
                           "event_gate": "upgrade offers OR max public pressure >=0.75 every eighth decision",
                           "warmup_episodes": WARMUP_EPISODES, "completed_episodes_at_checkpoint": completed,
                           "episode_ids": list(range(completed, completed + len(SEEDS))),
                           "exploration": exploration, "exploration_formula": "max(0.005, 0.05 * 0.999 ** checkpoint_completed_episodes), frozen across all sixteen episodes",
                           "policy_sampling": "stochastic, same exploration for real policy and teacher continuation",
                           "policy_seed_base": POLICY_SEED_BASE, "teacher_seed_base": TEACHER_SEED_BASE,
                           "particles": PARTICLES, "candidates": CANDIDATES, "horizons": list(HORIZONS),
                           "use_value": False, "gamma": gamma,
                           "total_training_budget_context": TOTAL_TRAINING_BUDGET,
                           "reserved_reanalysis_ticks_not_executed": REANALYSIS_RESERVE,
                           "single_shared_collection_budget_ticks": COLLECTION_BUDGET,
                           "nominal_six_candidate_cost_by_horizon": {str(h): CANDIDATES * PARTICLES * h for h in HORIZONS},
                           "minimum_two_candidate_cost_by_horizon": {str(h): 2 * PARTICLES * h for h in HORIZONS},
                           "calibration_initialization": "checkpoint prediction_calibration, or empty if absent",
                           "execution": {key: getattr(args, key) for key in
                                         ("threads", "simulation_workers", "scenario_workers", "catalog_workers")}},
              "identity": {"checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": checkpoint_hash,
                           "model_weights_before_sha256": frozen_hash, "source_sha256": sources,
                           "native_module": str(native), "native_sha256": binary_hash,
                           "git_head_at_start": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True).strip()},
              "calibration_initial_records": initial_calibration,
              "calibration_initial_confidence": initial_confidence,
              "attempts": [], "labels": [], "episode_gate_counters": states}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save(args.output, report)

    def callback_for(index, teacher):
        state = {"episode_index": index, "episode_id": completed + index, "decisions": 0,
                 "labels": 0, "gates": {}, "teacher_seed": TEACHER_SEED_BASE + completed + index}
        states.append(state)
        gates = Counter()

        def compare(observation, decision, _last_plan):
            teacher.observe(observation)
            state["decisions"] += 1
            count = state["decisions"]
            if completed + index < WARMUP_EPISODES:
                gates["warmup"] += 1
                state["gates"] = dict(gates)
                return None
            if state["labels"] >= TEACHER_LIMIT:
                gates["label_limit"] += 1
                state["gates"] = dict(gates)
                return None
            pressure = max((station.get("pressure", 0) for station in observation.get("stations", [])), default=0)
            event = bool(observation.get("upgrade_offers")) or (pressure >= .75 and count % 8 == 0)
            if count % SEARCH_EVERY and not event:
                gates["schedule"] += 1
                state["gates"] = dict(gates)
                return None
            gates["eligible"] += 1
            state["gates"] = dict(gates)
            before_plan = signature(decision.plan)
            spent = budget.spent
            before = time.perf_counter()
            label = teacher.compare(observation, decision)
            if signature(decision.plan) != before_plan:
                raise RuntimeError("teacher changed the real sampled decision")
            summary = label_summary(label, observation, decision, index) if label is not None else None
            attempt = {"episode_index": index, "episode_id": completed + index,
                       "tick": int(observation["tick"]), "decision_count": count,
                       "event_gate": event, "scheduled_gate": count % SEARCH_EVERY == 0,
                       "public_pressure": pressure, "label_returned": label is not None,
                       "extra_executed_ticks": budget.spent - spent, "budget_remaining": budget.remaining,
                       "seconds": time.perf_counter() - before, "real_plan_unchanged": True}
            report["attempts"].append(attempt)
            if summary is not None:
                state["labels"] += 1
                report["labels"].append(summary)
            print(json.dumps({"teacher_attempt": attempt, "label": summary}), flush=True)
            return summary

        return compare

    started = time.perf_counter()
    metrics, traces = [], []
    try:
        for index in range(len(SEEDS)):
            teacher = CounterfactualTeacher(
                model, calibration=calibration, budget=budget,
                seed=TEACHER_SEED_BASE + completed + index, workers=args.scenario_workers,
                candidates=CANDIDATES, particles=PARTICLES, horizons=HORIZONS,
                decision_ticks=DECISION_TICKS, use_value=False, policy_version=completed,
                exploration=exploration, gamma=gamma, pool=pool, source="collection")
            teachers.append(teacher)
            callbacks.append(callback_for(index, teacher))
        metrics, traces, engine = play_batch(
            policies, seeds=list(SEEDS), episodes=list(range(completed, completed + len(SEEDS))),
            decision_ticks=DECISION_TICKS, max_ticks=args.max_ticks, callbacks=callbacks,
            simulation_workers=args.simulation_workers, catalog_workers=args.catalog_workers,
            deterministic=False, retain_inputs=False)
        final_states = engine.observe()
        for index, teacher in enumerate(teachers):
            teacher.observe(traces[index][-1]["next_observation"] if traces[index] else final_states[index])
        report["real_episode_metrics"] = metrics
        report["real_episodes_summary"] = {
            "mean_score": statistics.fmean(row["score"] for row in metrics),
            "median_score": statistics.median(row["score"] for row in metrics),
            "actual_ticks": sum(row["ticks"] for row in metrics),
            "decisions": sum(row["decisions"] for row in metrics),
            "rejected_decisions": sum(row["rejected_decisions"] for row in metrics),
            "truncated_episodes": sum(row["truncated"] for row in metrics),
            "whole_batch_wall_seconds": metrics[0]["wall_seconds"],
            "whole_batch_collection_timing": metrics[0]["collection_timing"]}
        report["identity"]["model_weights_after_sha256"] = weights_hash(model)
        report["identity"]["source_sha256_after"] = source_hashes()
        report["identity"]["checkpoint_sha256_after"] = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
        if report["identity"]["model_weights_after_sha256"] != frozen_hash:
            raise RuntimeError("frozen model weights changed")
        if report["identity"]["source_sha256_after"] != sources \
                or report["identity"]["checkpoint_sha256_after"] != checkpoint_hash \
                or hashlib.sha256(native.read_bytes()).hexdigest() != binary_hash:
            raise RuntimeError("sources, checkpoint or native binary changed during diagnosis")
        report["status"] = "complete"
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        for teacher in teachers:
            teacher.close()
        pool.close()
        if engine is not None:
            engine.close()
        report["teacher_budget"] = budget.diagnostics()
        report["calibration_final_records"] = calibration.state_dict()
        report["calibration_final_confidence"] = {str(h): calibration.confidence(h) for h in HORIZONS}
        report["labels_by_horizon"] = {
            str(h): {"labels": sum(row["horizon_ticks"] == h for row in report["labels"]),
                     "positive_weight_labels": sum(row["horizon_ticks"] == h and row["weight"] > 0 for row in report["labels"]),
                     "weight_sum": sum(row["weight"] for row in report["labels"] if row["horizon_ticks"] == h)}
            for h in HORIZONS}
        report["ledger"] = {"actual_collection_ticks": sum(row["ticks"] for row in metrics),
                            "teacher_extra_counterfactual_ticks": budget.spent,
                            "teacher_ticks_recorded_in_episode_metrics": sum(row["planning_ticks"] for row in metrics),
                            "remaining_collection_budget": budget.remaining,
                            "reanalysis_ticks": 0, "privileged_counterfactual_ticks": 0}
        report["wall_seconds"] = time.perf_counter() - started
        save(args.output, report)
    print(json.dumps({"output": str(args.output.resolve()), "status": report["status"],
                      "wall_seconds": report["wall_seconds"], "teacher_budget": report["teacher_budget"],
                      "labels_by_horizon": report["labels_by_horizon"],
                      "calibration_final_confidence": report["calibration_final_confidence"]}), flush=True)
    return report


if __name__ == "__main__":
    main()
