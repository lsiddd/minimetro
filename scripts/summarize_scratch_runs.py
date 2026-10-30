#!/usr/bin/env python3
"""Read live scratch-run logs and emit compact diagnostics, without inference.

Training-score windows are nonstationary and are not evidence of superiority.
Repeated per-episode batch health/timings are deduplicated before aggregation.
No checkpoint is loaded, no model is run, and no training file is modified.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys


PROJECT = Path(__file__).resolve().parents[1]
HEALTH_FIELDS = (
    "approx_kl", "clip_fraction", "entropy", "family_entropy", "object_conditional_entropy",
    "plan_conditional_entropy", "value_explained_variance", "frozen_value_bias",
    "gradient_norm_mean", "gradient_norm_max", "parameter_norm", "pooled_dormant_fraction",
    "representation_effective_rank", "representation_samples", "representation_width",
    "advantage_std", "return_target_mean", "return_scale", "loss", "policy_loss", "value_loss",
    "distillation_loss", "raw_reward_absolute_sum", "shaping_reward_absolute_sum",
    "epochs_completed", "auxiliary_steps", "teacher_samples", "counterfactual_ticks")


def read_input(path, files, issues, *, lines=False):
    if not path.exists():
        files[str(path)] = {"exists": False}
        return [] if lines else {}
    raw = path.read_bytes()
    info = {"exists": True, "bytes_read": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    files[str(path)] = info
    if not lines:
        try:
            return json.loads(raw)
        except (ValueError, UnicodeDecodeError) as error:
            issues.append({"file": str(path), "error": str(error)})
            return {}
    parts = raw.splitlines(keepends=True)
    rows = []
    for index, line in enumerate(parts):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError("record is not a JSON object")
            rows.append(value)
        except (ValueError, UnicodeDecodeError) as error:
            partial = index == len(parts) - 1 and not line.endswith(b"\n")
            issues.append({"file": str(path), "line": index + 1,
                           "partial_live_tail_ignored": partial, "error": str(error)})
    info["complete_records_read"] = len(rows)
    return rows


def unique_rows(rows, *, batches=False):
    by_identity = {}
    for index, row in enumerate(rows):
        identity = row.get("batch_start", row.get("episode", index)) if batches else row.get("episode", index)
        by_identity[identity] = row
    return sorted(by_identity.values(), key=lambda row: row.get("episode", -1))


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    return value


def iqm(values):
    """Exact middle-50% mean, including fractional weights for short windows."""
    ordered = sorted(values)
    count = len(ordered)
    if not count:
        return None
    low, high = count / 4, 3 * count / 4
    return sum(value * max(0.0, min(index + 1, high) - max(index, low))
               for index, value in enumerate(ordered)) / (high - low)


def score_window(rows, window):
    rows = [row for row in rows if finite(row.get("score"))][-window:]
    scores = [row["score"] for row in rows]
    terminal_rows = [row for row in rows if isinstance(row.get("terminal"), bool)]
    return {"n": len(rows), "requested_window": window,
            "episode_range": [rows[0]["episode"], rows[-1]["episode"]] if rows else None,
            "scores": scores, "mean": statistics.fmean(scores) if scores else None,
            "median": statistics.median(scores) if scores else None,
            "iqm": iqm(scores), "min": min(scores) if scores else None,
            "max": max(scores) if scores else None,
            "terminal_fraction": statistics.fmean(row["terminal"] for row in terminal_rows) if terminal_rows else None,
            "truncated_episodes": sum(bool(row.get("truncated")) for row in rows),
            "training_episodes_above_1000": sum(score > 1000 for score in scores),
            "scope": "descriptive scores of changing training policies; not heldout performance or a superiority claim"}


def validation_summary(row, run, completed):
    checkpoint_completed = int(row.get("episode", -1)) + 1
    checkpoint = run / "checkpoints" / f"episode-{checkpoint_completed:06d}.pt"
    fields = ("mean_score", "median_score", "score_std", "selection_score", "scores",
              "seeds", "evaluated_episodes", "terminal_episodes", "censored_episodes",
              "evaluation_complete", "deterministic", "score_horizon_ticks", "selection_metric",
              "purpose", "rejected_fraction", "rmse", "zero_predictor_rmse", "constant_predictor_rmse")
    def mode(value):
        return {**{key: value[key] for key in fields if key in value},
                "value_calibration_validated": value.get("validated")}
    result = {"training_completed_episodes": checkpoint_completed,
              "checkpoint_committed": checkpoint_completed <= completed,
              "expected_archive_path": str(checkpoint), "archive_currently_exists": checkpoint.exists(),
              "primary_mode": mode(row)}
    if isinstance(row.get("stochastic"), dict):
        result["stochastic_mode"] = mode(row["stochastic"])
    return result


def summarize_run(run, window):
    files, issues = {}, []
    # Retry once if an atomic manifest commit happens while reading the logs.
    for attempt in range(2):
        files, issues = {}, []
        manifest = read_input(run / "manifest.json", files, issues)
        before_hash = files[str(run / "manifest.json")].get("sha256")
        logs = {name: read_input(run / (name + ".jsonl"), files, issues, lines=True)
                for name in ("metrics", "learning", "performance", "validation")}
        progress = read_input(run / "progress.json", files, issues)
        after_hash = hashlib.sha256((run / "manifest.json").read_bytes()).hexdigest()
        if before_hash == after_hash:
            break
    completed = int(manifest.get("completed_episodes", 0))
    collected = unique_rows(logs["metrics"])
    committed = [row for row in collected if int(row.get("episode", -1)) < completed]
    learning = [row for row in unique_rows(logs["learning"]) if int(row.get("episode", -1)) < completed]
    performance = [row for row in unique_rows(logs["performance"], batches=True)
                   if int(row.get("episode", -1)) < completed]
    # Shared batch health is repeated in every episode record. Keep one copy,
    # preferring the row with the batch's optimizer-step count when available.
    grouped = {}
    for row in learning:
        identity = row.get("batch_start", row["episode"])
        if identity not in grouped or row.get("optimizer_steps", 0) > grouped[identity].get("optimizer_steps", 0):
            grouped[identity] = row
    health_batches = sorted(grouped.values(), key=lambda row: row.get("batch_start", row["episode"]))
    recent_batches = [row for row in health_batches
                      if row.get("batch_start", row["episode"]) + row.get("batch_size", 1) > max(0, completed - window)]
    latest = health_batches[-1] if health_batches else {}
    config = manifest.get("config", {})
    ledger = manifest.get("learning_ledger")
    ledger_source = "manifest cumulative learning_ledger"
    if not isinstance(ledger, dict):
        ledger = performance[-1].get("learning_ledger") if performance else None
        ledger_source = "last logged performance cumulative learning_ledger"
    if not isinstance(ledger, dict):
        ledger = {key: sum(row.get("learning_usage", {}).get(key, 0) for row in learning)
                  for key in ("consumed_ticks", "used_learning_ticks", "discarded_tail_ticks")}
        ledger_source = "sum of available committed per-episode learning_usage; prior missing history may be unknown"
    reconciles = (ledger.get("used_learning_ticks", 0) + ledger.get("discarded_tail_ticks", 0)
                  == ledger.get("consumed_ticks", 0))
    sums = {key: sum(row.get(key, 0) for row in performance) for key in
            ("collection_seconds", "learner_seconds", "validation_seconds", "batch_seconds",
             "checkpoint_seconds", "prefix_filter_seconds", "replay_write_seconds", "reanalysis_seconds")}
    validations = unique_rows(logs["validation"])
    initial_validation = any(row.get("episode") == -1 for row in validations)
    result = {
        "run": str(run), "training_seed": config.get("seed"), "status": manifest.get("status"),
        "phase": progress.get("phase"), "completed_episodes": completed,
        "progress_completed_episodes": progress.get("completed_episodes"),
        "collected_episode_records": len(collected), "committed_metric_records": len(committed),
        "uncommitted_collected_episode_records": len(collected) - len(committed),
        "training_scores_last_window_collected": score_window(collected, window),
        "training_scores_last_window_committed": score_window(committed, window),
        "learning_ledger": {"source": ledger_source, **ledger, "ticks_reconcile": reconciles},
        "wall_clock": {**sums,
                       "collection_plus_learner_seconds": sums["collection_seconds"] + sums["learner_seconds"],
                       "validation_seconds_scope": "periodic validation recorded in performance rows; initial validation is not timed there",
                       "initial_validation_present_but_seconds_unrecorded": initial_validation,
                       "completed_performance_batches": len(performance),
                       "performance_logging_lag_batches": max(0, ledger.get("collection_batches", len(performance)) - len(performance)),
                       "last_performance_completed_episodes": performance[-1]["episode"] + 1 if performance else 0,
                       "last_learning_elapsed_current_invocation_seconds": learning[-1].get("wall_seconds") if learning else None,
                       "scope": "sum each completed performance batch once; in-progress work is omitted; per-episode batch wall times are not summed"},
        "optimizer_health": {
            "latest_batch_start": latest.get("batch_start"),
            "latest": {key: latest.get(key) for key in HEALTH_FIELDS if key in latest},
            "latest_nonfinite_fields": [key for key in HEALTH_FIELDS
                                        if isinstance(latest.get(key), float) and not math.isfinite(latest[key])],
            "recent_distinct_batches": len(recent_batches),
            "recent_batch_means": {key: statistics.fmean(row[key] for row in recent_batches if finite(row.get(key)))
                                   for key in HEALTH_FIELDS if any(finite(row.get(key)) for row in recent_batches)},
            "recent_optimizer_steps": sum(row.get("batch_optimizer_steps", row.get("optimizer_steps", 0)) for row in recent_batches),
            "recent_kl_early_stop_batches": sum(bool(row.get("kl_early_stop")) for row in recent_batches),
            "diagnostics_stage": latest.get("diagnostics_stage"), "health_scope": latest.get("health_scope"),
            "scope": "one representative per collection batch; recent batches overlap the last committed episode window; no confidence intervals"},
        "validation_checkpoints": [validation_summary(row, run, completed) for row in validations],
        "checkpoint_pointers": {"latest": manifest.get("checkpoint"), "latest_sha256": manifest.get("checkpoint_sha256"),
                                "best": manifest.get("best_checkpoint"),
                                "best_training_completed_episodes": manifest.get("best_validation", {}).get("completed_episodes")},
        "configuration": {key: config.get(key) for key in
                          ("algorithm", "max_ticks", "decision_ticks", "workers", "width", "graph_layers",
                           "learning_rate", "ppo_epochs", "gamma", "shaping_coefficient", "search",
                           "teacher_coefficient", "auxiliary_updates", "initial_checkpoint", "replay_sources",
                           "validation_every", "validation_episodes", "validation_mode", "threads",
                           "simulation_workers", "scenario_workers", "catalog_workers")},
        "recorded_source_sha256": manifest.get("environment", {}).get("source_sha256"),
        "recorded_git_revision": manifest.get("environment", {}).get("git_revision"),
        "live_read": {"manifest_stable_during_read": before_hash == after_hash,
                      "manifest_updated_at": manifest.get("updated_at"), "progress_updated_at": progress.get("updated_at"),
                      "note": "JSONL files are independent live snapshots; fully written uncommitted collection rows are shown separately"},
        "input_files": files, "parse_issues": issues}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT / "artifacts/research/scratch-20261030")
    parser.add_argument("--window", type=int, default=64)
    parser.add_argument("--output", type=Path, help="also write this diagnostic JSON; default prints to stdout only")
    args = parser.parse_args(argv)
    if args.window < 1 or not args.root.is_dir():
        parser.error("root must exist and window must be positive")
    root = args.root.resolve()
    files, issues = {}, []
    protocol = read_input(root / "protocol.json", files, issues)
    processes = read_input(root / "active-processes.json", files, issues)
    runs = [summarize_run(path.parent, args.window) for path in sorted(root.glob("*/manifest.json"))]
    runs.sort(key=lambda row: (row["training_seed"] is None, row["training_seed"] or 0, row["run"]))
    sources = {row["recorded_source_sha256"] for row in runs if row["recorded_source_sha256"]}
    config_variation = {key: [row["configuration"].get(key) for row in runs]
                        for key in sorted({key for row in runs for key in row["configuration"]})
                        if len({json.dumps(row["configuration"].get(key), sort_keys=True) for row in runs}) > 1}
    report = {"schema_version": 1, "observed_at_utc": datetime.now(timezone.utc).isoformat(),
              "meta": {"purpose": "diagnostics only; not an algorithm-superiority or score>1000 success claim",
                       "training_score_inference": "nonstationary recent training windows; progress differs between seeds; no superiority inference",
                       "confidence_intervals": None,
                       "confidence_interval_omission_reason": "recent training trajectories are changing policies, not a fixed independent heldout estimator",
                       "wall_clock_comparability": protocol.get("wall_clock_scope", "shared host; concurrency may change"),
                       "declared_concurrent_runs": protocol.get("concurrent_runs"),
                       "process_snapshot_is_historical_not_a_liveness_probe": True,
                       "wall_clock_warning": "Three processes share CPU and start at different times. Stage wall times include contention, are not isolated algorithm timings, and cannot be summed into machine elapsed time. Initial validation and ongoing work may be unmetered.",
                       "validation_scope": "monitoring/selection seeds, not independent final test; checkpoint age derives from episode+1, not calibration completed_episodes",
                       "input_root": str(root), "run_count": len(runs), "window": args.window},
              "protocol": protocol, "process_snapshot": processes,
              "comparability": {"same_recorded_source_sha256": len(sources) == 1,
                                "recorded_source_hashes": sorted(sources), "configuration_variation": config_variation,
                                "note": "matching configuration/source does not make concurrent wall times isolated or unequal-progress training scores comparable"},
              "runs": runs, "input_files": files, "parse_issues": issues}
    report = json_safe(report)
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(encoded)
        temporary.replace(args.output)
    sys.stdout.write(encoded)
    return report


if __name__ == "__main__":
    main()
