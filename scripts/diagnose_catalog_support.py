#!/usr/bin/env python3
"""Exhaust both generated duration-one catalogs in a privileged realized future.

The maximum is over generated root commands followed by the original public
heuristic, not a global optimum or an expected-value oracle. No particles,
training or policy modification occur. Exact branches restore the root after
each bounded chunk on the same native owner.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "python"))

from diagnose_planning import exact_branches, signature
from minimetro_agent.contracts import plan, public_observation
from minimetro_agent.native import NativeBatch, native_module
from minimetro_agent.plans import key, plan_catalog
from minimetro_agent.policies import HeuristicPolicy


SEEDS = (55001, 55002, 55003, 55004)
ROOT_TICK = 3600
MAX_STATIONS = 8
DECISION_TICKS = 60
CHUNK_SIZE = 128
CATALOG_LIMITS = (192, 768)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--roots", type=int, default=4, help="first 1..4 fixed seeds")
    parser.add_argument("--horizons", default="720,1800", help="future ticks; use 60 for the cost smoke")
    parser.add_argument("--max-wall-seconds", type=float, default=180,
                        help="soft limit checked between roots; zero disables")
    args = parser.parse_args(argv)
    try:
        args.horizons = sorted(set(int(value) for value in args.horizons.split(",")))
    except ValueError:
        parser.error("horizons require comma-separated integers")
    if not 1 <= args.roots <= len(SEEDS) or not args.horizons or min(args.horizons) < 1 \
            or max(args.horizons) > 1_000_000 or any(value % DECISION_TICKS for value in args.horizons):
        parser.error("need 1..4 roots and horizons in 1..1000000 divisible by 60")
    if args.max_wall_seconds < 0:
        parser.error("max-wall-seconds must be non-negative")
    if args.output.exists():
        parser.error("refusing to overwrite an existing diagnostic report")
    return args


def source_hashes():
    paths = [Path(__file__).resolve(), PROJECT / "scripts/diagnose_planning.py",
             *(PROJECT / "python/minimetro_agent" / name for name in
               ("plans.py", "policies.py", "native.py", "contracts.py"))]
    return {str(path.relative_to(PROJECT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths}


def save(path, report):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def collect_root(engine):
    """Only slot zero follows the original public heuristic to the fixed root."""
    observation = engine.observe()[0]
    policy = HeuristicPolicy()
    ticks = calls = 0
    while not observation.get("terminal") and int(observation["tick"]) < ROOT_TICK:
        requested = min(DECISION_TICKS, ROOT_TICK - int(observation["tick"]))
        result = engine.step([policy.act(observation).plan] + [plan()] * (CHUNK_SIZE - 1),
                             [requested] + [0] * (CHUNK_SIZE - 1))
        ticks += result["executed_ticks"][0]
        calls += 1
        observation = result["observations"][0]
        if calls > ROOT_TICK // DECISION_TICKS + 32:
            raise RuntimeError("public root trajectory failed to make progress")
    return observation, {"actual_trajectory_ticks": ticks, "trajectory_calls": calls}


def measure_root(engine, observation, horizons):
    started = time.perf_counter()
    public = public_observation(observation)
    before_hash = signature(public)
    before = time.perf_counter()
    full_pools = [plan_catalog(public, limit=limit) for limit in CATALOG_LIMITS]
    pools = [[candidate for candidate in values if candidate.get("duration", 1) == 1]
             for values in full_pools]
    memberships = [set(map(key, pool)) for pool in pools]
    unique = {key(candidate): candidate for pool in pools for candidate in pool}
    candidates = list(unique.values())
    identities = list(unique)
    if not candidates:
        raise RuntimeError("both public catalogs were empty")
    catalog_seconds = time.perf_counter() - before
    actual = {horizon: [] for horizon in horizons}
    chunks = []
    executed_ticks = 0
    for offset in range(0, len(candidates), CHUNK_SIZE):
        chunk = candidates[offset:offset + CHUNK_SIZE]
        before = time.perf_counter()
        snapshots, ledger = exact_branches(engine, chunk, horizons, DECISION_TICKS)
        seconds = time.perf_counter() - before
        if signature(engine.observe()[0]) != before_hash:
            raise RuntimeError("a privileged chunk contaminated the public root")
        for horizon in horizons:
            actual[horizon].extend(snapshots[horizon])
        executed_ticks += ledger["executed_ticks"]
        chunks.append({"candidate_start": offset, "candidate_count": len(chunk),
                       "seconds_including_restore": seconds, "ledger": ledger})
        print(json.dumps({"chunk": len(chunks), "candidate_start": offset,
                          "count": len(chunk), "union_size": len(candidates),
                          "seconds": round(seconds, 4), "ticks": ledger["executed_ticks"]}), flush=True)
    rows = []
    score = float(public["score"])
    for horizon in horizons:
        outcomes = actual[horizon]
        returns = [row["score"] - score for row in outcomes]
        best = max(returns)
        winners = [index for index, value in enumerate(returns) if value == best]
        arms = []
        for limit, members in zip(CATALOG_LIMITS, memberships):
            indices = [index for index, identity in enumerate(identities) if identity in members]
            arm_best = max(returns[index] for index in indices)
            arms.append({"catalog_limit": limit, "unique_duration_one_candidates": len(indices),
                         "max_realized_return_under_heuristic_continuation": arm_best,
                         "gap_to_generated_union_best": best - arm_best,
                         "contains_any_union_winner": any(index in winners for index in indices),
                         "rejected_root_candidates": sum(outcomes[index]["root_plan_rejected"] for index in indices),
                         "requested_ticks": len(indices) * horizon,
                         "executed_ticks": sum(outcomes[index]["executed_ticks"] for index in indices)})
        outside = [index for index in winners if identities[index] not in memberships[0]]
        rows.append({"horizon_ticks": horizon, "union_best_realized_return": best,
                     "union_winner_count": len(winners), "winner_indices": winners,
                     "winner_indices_outside_current_192": outside,
                     "winner_count_outside_current_192": len(outside),
                     "current_192_contains_any_union_winner": any(identities[index] in memberships[0] for index in winners),
                     "all_union_winners_in_current_192": not outside,
                     "union_rejected_root_candidates": sum(row["root_plan_rejected"] for row in outcomes),
                     "catalogs_current_expanded": arms,
                     "candidate_outcomes": [{"index": index, "realized_return": returns[index], **row}
                                             for index, row in enumerate(outcomes)]})
    return {"public_observation": public, "public_observation_sha256": before_hash,
            "catalogs": {"limits": list(CATALOG_LIMITS),
                         "full_candidate_counts": list(map(len, full_pools)),
                         "duration_one_candidate_counts": list(map(len, pools)),
                         "unique_union_count": len(candidates),
                         "intersection": len(memberships[0] & memberships[1]),
                         "expanded_novel_outside_current": len(memberships[1] - memberships[0]),
                         "complete_generated_support_evaluated": True},
            "candidates": [{"index": index, "identity": identity,
                            "in_current_192": identity in memberships[0],
                            "in_expanded_768": identity in memberships[1], "candidate": value}
                           for index, (identity, value) in enumerate(zip(identities, candidates))],
            "horizons": rows, "chunks": chunks,
            "ledger": {"privileged_counterfactual_ticks": executed_ticks,
                       "requested_unique_ticks_to_longest_horizon": len(candidates) * max(horizons),
                       "public_counterfactual_ticks": 0, "particles": 0,
                       "note": "horizon snapshots share prefixes; do not sum cumulative per-horizon arm counts"},
            "timing": {"catalog_seconds": catalog_seconds,
                       "exact_seconds_including_restore": sum(row["seconds_including_restore"] for row in chunks),
                       "root_total_seconds": time.perf_counter() - started},
            "restored_public_root_after_every_chunk": True}


def main(argv=None):
    args = parse_args(argv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sources = source_hashes()
    native = Path(native_module().__file__)
    binary_hash = hashlib.sha256(native.read_bytes()).hexdigest()
    report = {"schema_version": 1, "status": "running",
              "scope": "exhaustive support of two generated root-command catalogs in one privileged realized future per root",
              "limitations": ["Not a global optimum: only the two generated catalogs are exhausted.",
                              "Continuation is the original public heuristic, not an optimal continuation or neural teacher.",
                              "One realized hidden future per root is not expected return or an unbiased expected-value oracle.",
                              "Catalogs can be non-nested; expanded support and sampling mechanisms both differ.",
                              "Duration=1 only; no temporal abstraction, particles, training or performance-improvement claim.",
                              "Four roots are descriptive diagnostics; there is no statistical significance claim."],
              "protocol": {"seeds": list(SEEDS[:args.roots]), "root_tick": ROOT_TICK,
                           "max_stations": MAX_STATIONS, "decision_ticks": DECISION_TICKS,
                           "horizons": args.horizons, "catalog_limits": list(CATALOG_LIMITS),
                           "native_owner_capacity_and_chunk_size": CHUNK_SIZE,
                           "max_wall_seconds_soft_between_roots": args.max_wall_seconds,
                           "root_policy": "original memoryless public HeuristicPolicy"},
              "identity": {"source_sha256": sources, "native_sha256": binary_hash,
                           "native_module": str(native),
                           "git_head_at_start": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True).strip()},
              "roots": [], "skipped": []}
    save(args.output, report)
    started = time.perf_counter()
    try:
        report["stop_reason"] = "requested_roots_processed"
        for seed in SEEDS[:args.roots]:
            if args.max_wall_seconds and time.perf_counter() - started >= args.max_wall_seconds:
                report["stop_reason"] = "soft_wall_clock_limit"
                break
            before = time.perf_counter()
            with NativeBatch([seed] * CHUNK_SIZE) as engine:
                construction_seconds = time.perf_counter() - before
                before = time.perf_counter()
                observation, ledger = collect_root(engine)
                trajectory_seconds = time.perf_counter() - before
                if observation.get("terminal") or int(observation["tick"]) != ROOT_TICK \
                        or len(observation.get("stations", [])) > MAX_STATIONS or observation.get("upgrade_offers"):
                    report["skipped"].append({"environment_seed_manifest_only": seed,
                                               "tick": observation["tick"], "terminal": observation.get("terminal"),
                                               "station_count": len(observation.get("stations", [])),
                                               "trajectory_ledger": ledger, "reason": "root_outside_fixed_eligibility"})
                    continue
                row = measure_root(engine, observation, args.horizons)
                row.update(environment_seed_manifest_only=seed, trajectory_ledger=ledger,
                           native_owner_construction_seconds=construction_seconds,
                           real_trajectory_seconds=trajectory_seconds)
                report["roots"].append(row)
                save(args.output, report)
        report["source_sha256_after"] = source_hashes()
        if report["source_sha256_after"] != sources or hashlib.sha256(native.read_bytes()).hexdigest() != binary_hash:
            raise RuntimeError("diagnostic sources or native binary changed during execution")
        report["ledger"] = {"actual_trajectory_ticks": sum(row["trajectory_ledger"]["actual_trajectory_ticks"] for row in report["roots"])
                            + sum(row["trajectory_ledger"]["actual_trajectory_ticks"] for row in report["skipped"]),
                            "privileged_counterfactual_ticks": sum(row["ledger"]["privileged_counterfactual_ticks"] for row in report["roots"]),
                            "public_counterfactual_ticks": 0}
        report["completed_roots"] = len(report["roots"])
        report["status"] = "complete"
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        report["wall_seconds"] = time.perf_counter() - started
        save(args.output, report)
    print(json.dumps({"output": str(args.output.resolve()), "completed_roots": report["completed_roots"],
                      "wall_seconds": report["wall_seconds"], "ledger": report["ledger"]}), flush=True)
    return report


if __name__ == "__main__":
    main()
