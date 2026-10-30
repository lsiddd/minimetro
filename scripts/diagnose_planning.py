#!/usr/bin/env python3
"""Bounded public-catalog/scenario diagnostics, with a privileged reference arm.

No training occurs. Exact checkpoint branches expose a single realized hidden
future for diagnosis only; neither tokens nor private fields enter proposals.
This is not an optimal oracle, a policy comparison, or a neural-teacher audit.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "python"))

from minimetro_agent.contracts import plan, public_observation
from minimetro_agent.native import NativeBatch, native_module
from minimetro_agent.planner import rejected
from minimetro_agent.plans import as_plan, key, plan_catalog
from minimetro_agent.policies import HeuristicPolicy


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def source_hashes():
    files = [Path(__file__), Path(native_module().__file__)]
    files += [PROJECT / "python/minimetro_agent" / name for name in
              ("contracts.py", "native.py", "plans.py", "actions.py", "policies.py", "planner.py")]
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--roots", type=int, default=8)
    parser.add_argument("--seeds", default="1001,1002,1003,1004")
    parser.add_argument("--seed", type=int, default=71, help="public proposal/scenario RNG, not an engine feature")
    parser.add_argument("--candidates", type=int, default=6, help="equal count per catalog arm, including common baselines")
    parser.add_argument("--particles", type=int, default=2)
    parser.add_argument("--horizons", default="240,720", help="comma-separated future ticks")
    parser.add_argument("--catalog-limit", type=int, default=192)
    parser.add_argument("--expanded-limit", type=int, default=768)
    parser.add_argument("--decision-ticks", type=int, default=60)
    parser.add_argument("--root-min-tick", type=int, default=600)
    parser.add_argument("--root-stride", type=int, default=1200)
    parser.add_argument("--max-trajectory-ticks", type=int, default=12000)
    parser.add_argument("--min-stations", type=int, default=3)
    parser.add_argument("--max-stations", type=int, default=8)
    parser.add_argument("--max-wall-seconds", type=float, default=180,
                        help="soft limit checked between roots; zero disables")
    args = parser.parse_args(argv)
    try:
        args.seeds = [int(value) for value in args.seeds.split(",")]
        args.horizons = sorted(set(int(value) for value in args.horizons.split(",")))
    except ValueError:
        parser.error("--seeds and --horizons need comma-separated integers")
    if not args.seeds or any(not 0 <= value < 2**64 for value in args.seeds):
        parser.error("--seeds must contain unsigned 64-bit integers")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must be distinct")
    if min(args.roots, args.particles, args.decision_ticks, args.root_stride,
           args.max_trajectory_ticks, args.min_stations) < 1 or args.root_min_tick < 0:
        parser.error("root, particle, trajectory and decision budgets must be positive")
    if args.candidates < 2 or 2 * args.candidates * args.particles > 256:
        parser.error("need >=2 candidates and 2*candidates*particles <=256")
    if not args.horizons or min(args.horizons) < 1 or max(args.horizons) > 1_000_000:
        parser.error("horizons must be in 1..1000000")
    if any(value % args.decision_ticks for value in args.horizons):
        parser.error("horizons must be multiples of decision-ticks so checkpoints do not change the continuation schedule")
    if args.catalog_limit < 3 or args.expanded_limit < args.catalog_limit:
        parser.error("need 3 <= catalog-limit <= expanded-limit")
    if args.max_stations < args.min_stations or args.max_wall_seconds < 0:
        parser.error("invalid station range or wall-clock limit")
    if args.output.exists():
        parser.error("refusing to overwrite an existing diagnostic report")
    return args


def candidate(actions, family="baseline"):
    return {"type": "plan", "actions": actions, "family": family, "duration": 1}


def sample_arm(pool, common, count, rng):
    """Same public family-stratified sampler for both catalog budgets."""
    selected = {key(value): value for value in common}
    groups = defaultdict(list)
    for value in pool:
        if key(value) not in selected:
            groups[value.get("family", "unknown")].append(value)
    for values in groups.values():
        rng.shuffle(values)
    while groups and len(selected) < count:
        families = list(groups)
        rng.shuffle(families)
        for family in families:
            value = groups[family].pop()
            selected[key(value)] = value
            if not groups[family]:
                del groups[family]
            if len(selected) >= count:
                break
    return list(selected.values())


def proposal_sets(observation, args, rng):
    started = time.perf_counter()
    pools = [plan_catalog(observation, limit=limit)
             for limit in (args.catalog_limit, args.expanded_limit)]
    # Hold-time optimization is a separate intervention. Here each root command
    # gets one decision interval, then the same public heuristic continuation.
    pools = [[value for value in values if value.get("duration", 1) == 1] for values in pools]
    common = [candidate(plan()["actions"], "wait"),
              candidate(HeuristicPolicy().act(observation).plan["actions"], "heuristic")]
    common = list({key(value): value for value in common}.values())
    arms = [sample_arm(pool, common, args.candidates, rng) for pool in pools]
    # Small pools can exhaust. Trim both arms to the same affordable count.
    count = min(map(len, arms))
    arms = [values[:count] for values in arms]
    unique = {key(value): value for values in arms for value in values}
    union = list(unique.values())
    indices = {key(value): index for index, value in enumerate(union)}
    memberships = [[indices[key(value)] for value in values] for values in arms]
    pool_keys = [set(map(key, pool)) for pool in pools]
    common_keys = set(map(key, common))
    return union, memberships, {
        "catalog_seconds": time.perf_counter() - started,
        "duration_one_catalog_sizes": list(map(len, pools)),
        "full_catalog_intersection": len(pool_keys[0] & pool_keys[1]),
        "expanded_catalog_novel": len(pool_keys[1] - pool_keys[0]),
        "equal_candidates_per_arm": count,
        "evaluated_unique_candidates": len(union),
        "sampled_expanded_nonbaseline_outside_current": sum(key(value) not in pool_keys[0] and key(value) not in common_keys
                                                           for value in arms[1]),
        "candidate_membership": [{"index": index, "common_baseline": key(value) in common_keys,
                                  "in_current_catalog": key(value) in pool_keys[0],
                                  "in_expanded_catalog": key(value) in pool_keys[1]}
                                 for index, value in enumerate(union)],
        "proposal_sampler": "public common wait/heuristic, then family-stratified uniform without replacement",
    }


def rollout(engine, observations, first_plans, horizons, decision_ticks, *, active_count=None):
    """Apply root once, then a memoryless public heuristic, at exact horizons.

    Upgrade pauses can consume zero ticks; they trigger another public decision
    and are bounded by an explicit no-progress guard. Inactive padding never
    advances. Terminal slots retain their terminal snapshot at later horizons.
    """
    size = len(observations)
    active_count = size if active_count is None else active_count
    starts = [int(value["tick"]) for value in observations]
    first = [True] * size
    root_rejected = [False] * size
    totals = {"executed_ticks": 0, "calls": 0, "rejected_root_plans": 0, "zero_tick_active_calls": 0}
    states = observations
    snapshots = {}
    stalls = 0
    policy = HeuristicPolicy()
    for horizon in horizons:
        while True:
            remaining = [max(0, horizon - (int(value["tick"]) - start))
                         if index < active_count and not value.get("terminal") else 0
                         for index, (value, start) in enumerate(zip(states, starts))]
            if not any(remaining):
                break
            plans = [first_plans[index] if first[index] else policy.act(value).plan
                     if remaining[index] else plan() for index, value in enumerate(states)]
            # Inactive padding has no first plan and must remain unchanged.
            plans = [value if remaining[index] else plan() for index, value in enumerate(plans)]
            result = engine.step(plans, [min(decision_ticks, value) for value in remaining])
            advanced = sum(result["executed_ticks"])
            totals["executed_ticks"] += advanced
            totals["calls"] += 1
            if not advanced:
                totals["zero_tick_active_calls"] += 1
            for index in range(active_count):
                if remaining[index] and first[index]:
                    root_rejected[index] = rejected(result["outcomes"][index])
                    totals["rejected_root_plans"] += int(root_rejected[index])
                    first[index] = False
            stalls = stalls + 1 if not advanced else 0
            if stalls > 32:
                raise RuntimeError("branch made no progress for 32 public decisions")
            states = result["observations"]
        snapshots[horizon] = [{"score": float(value.get("score", 0)),
                               "terminal": bool(value.get("terminal")),
                               "root_plan_rejected": root_rejected[index],
                               "executed_ticks": int(value["tick"]) - starts[index],
                               "station_count": len(value.get("stations", [])),
                               "queue_total": sum(len(row.get("queue", [])) for row in value.get("stations", []))}
                              for index, value in enumerate(states[:active_count])]
    return snapshots, totals


def exact_branches(engine, candidates, horizons, decision_ticks):
    """Restore even when evaluation fails, preserving the real trajectory."""
    original = engine.checkpoint()
    try:
        states = engine.restore([original[0]] * len(original))
        plans = [as_plan(value) for value in candidates] + [plan()] * (len(original) - len(candidates))
        return rollout(engine, states, plans, horizons, decision_ticks, active_count=len(candidates))
    finally:
        engine.restore(original)


def rank_diagnostics(actual, predicted, wait_index):
    """Rank on score increments; ties are explicit, never arbitrary successes."""
    concordant = discordant = actual_ties = predicted_ties = joint_ties = 0
    for first in range(len(actual)):
        for second in range(first + 1, len(actual)):
            a = actual[first] - actual[second]
            b = predicted[first] - predicted[second]
            if a == 0 and b == 0:
                joint_ties += 1
            elif a == 0:
                actual_ties += 1
            elif b == 0:
                predicted_ties += 1
            elif a * b > 0:
                concordant += 1
            else:
                discordant += 1
    denominator = math.sqrt((concordant + discordant + actual_ties)
                            * (concordant + discordant + predicted_ties))
    selected = [index for index, value in enumerate(predicted) if value == max(predicted)]
    regrets = [max(actual) - actual[index] for index in selected]
    return {
        "kendall_tau_b": (concordant - discordant) / denominator if denominator else None,
        "strict_comparable_pairs": concordant + discordant,
        "strict_pairwise_agreement": concordant / (concordant + discordant) if concordant + discordant else None,
        "actual_only_ties": actual_ties, "predicted_only_ties": predicted_ties, "joint_ties": joint_ties,
        "predicted_top_tie_count": len(selected),
        "predicted_top_uniform_tie_regret": statistics.fmean(regrets),
        "predicted_top_regret_range": [min(regrets), max(regrets)],
        "predicted_top_optimal_fraction": sum(value == 0 for value in regrets) / len(regrets),
        "actual_score_range": max(actual) - min(actual),
        "action_effect_mae_vs_wait": statistics.fmean(abs((a - actual[wait_index]) - (b - predicted[wait_index]))
                                                     for a, b in zip(actual, predicted)),
    }


def measure_root(engine, observation, args, rng):
    started = time.perf_counter()
    public = public_observation(observation)
    before_hash = signature(public)
    candidates, arms, catalog_metrics = proposal_sets(public, args, rng)
    particle_seeds = [rng.randrange(1, 2**63) for _ in range(args.particles)]
    before = time.perf_counter()
    exact, exact_ledger = exact_branches(engine, candidates, args.horizons, args.decision_ticks)
    exact_seconds = time.perf_counter() - before
    if signature(engine.observe()[0]) != before_hash:
        raise RuntimeError("privileged evaluation contaminated the real trajectory")
    before = time.perf_counter()
    with NativeBatch.scenarios(public, particle_seeds * len(candidates)) as scenarios:
        construction_seconds = time.perf_counter() - before
        before = time.perf_counter()
        reconstructed = scenarios.observe()
        initial_public_fields_equal = {name: all(value.get(name) == public.get(name) for value in reconstructed)
                                       for name in ("tick", "score", "stations", "lines", "trains", "stock", "upgrade_offers")}
        predicted, scenario_ledger = rollout(scenarios, reconstructed,
                                             [as_plan(value) for value in candidates for _ in particle_seeds],
                                             args.horizons, args.decision_ticks)
        scenario_seconds = time.perf_counter() - before
    wait_key = key(candidate(plan()["actions"]))
    wait_index = next(index for index, value in enumerate(candidates) if key(value) == wait_key)
    rows = []
    root_score = float(public.get("score", 0))
    for horizon in args.horizons:
        truth = exact[horizon]
        particles = [predicted[horizon][index * args.particles:(index + 1) * args.particles]
                     for index in range(len(candidates))]
        means = [statistics.fmean(value["score"] for value in values) for values in particles]
        returns = [value["score"] - root_score for value in truth]
        forecasts = [value - root_score for value in means]
        terminals = [statistics.fmean(value["terminal"] for value in values) for values in particles]
        rejection_probabilities = [statistics.fmean(value["root_plan_rejected"] for value in values) for values in particles]
        stats = rank_diagnostics(returns, forecasts, wait_index)
        arm_stats = []
        for indices in arms:
            best_forecast = max(forecasts[index] for index in indices)
            top = [index for index in indices if forecasts[index] == best_forecast]
            arm_stats.append({"candidate_count": len(indices),
                              "requested_ticks_exact": len(indices) * horizon,
                              "requested_ticks_public": len(indices) * horizon * args.particles,
                              "executed_ticks_exact": sum(truth[index]["executed_ticks"] for index in indices),
                              "executed_ticks_public": sum(value["executed_ticks"] for index in indices for value in particles[index]),
                              "privileged_best_realized_return": max(returns[index] for index in indices),
                              "public_selected_realized_return_uniform_ties": statistics.fmean(returns[index] for index in top),
                              "public_top_tie_count": len(top),
                              "public_selection_realized_regret_uniform_ties": max(returns[index] for index in indices)
                                  - statistics.fmean(returns[index] for index in top)})
        rows.append({"horizon_ticks": horizon,
                     "score_increment_mae": statistics.fmean(abs(a - b) for a, b in zip(returns, forecasts)),
                     "terminal_brier": statistics.fmean((p - float(value["terminal"]))**2 for p, value in zip(terminals, truth)),
                     "root_rejection_brier": statistics.fmean((p - float(value["root_plan_rejected"]))**2
                                                               for p, value in zip(rejection_probabilities, truth)),
                     "actual_terminal_fraction": statistics.fmean(value["terminal"] for value in truth),
                     "predicted_terminal_fraction": statistics.fmean(terminals),
                     "actual_return_mean": statistics.fmean(returns),
                     "actual_return_unique_values": len(set(returns)),
                     "sampled_union_privileged_gain_over_current": max(returns) - arm_stats[0]["privileged_best_realized_return"],
                     "expanded_minus_current_privileged_best_equal_candidates": arm_stats[1]["privileged_best_realized_return"]
                         - arm_stats[0]["privileged_best_realized_return"],
                     "arms_current_expanded": arm_stats,
                     **stats,
                     "candidate_outcomes": [{"index": index, "actual": truth[index],
                                              "actual_return": returns[index], "public_mean_return": forecasts[index],
                                              "public_terminal_probability": terminals[index],
                                              "public_root_rejection_probability": rejection_probabilities[index],
                                              "public_particles": particles[index]}
                                             for index in range(len(candidates))]})
    return {"public_observation": public, "public_observation_sha256": before_hash,
            "candidates": candidates, "arm_indices_current_expanded": arms,
            "reconstructed_initial_public_fields_equal": initial_public_fields_equal,
            "scenario_seeds": particle_seeds, "scenario_seed_sha256": signature(particle_seeds),
            "catalog": catalog_metrics, "horizons": rows,
            "ledger": {"privileged_counterfactual_ticks": exact_ledger["executed_ticks"],
                       "public_counterfactual_ticks": scenario_ledger["executed_ticks"],
                       "exact": exact_ledger, "public": scenario_ledger},
            "timing": {"exact_seconds_including_restore": exact_seconds,
                       "public_construction_seconds": construction_seconds,
                       "public_rollout_seconds": scenario_seconds,
                       "root_total_seconds": time.perf_counter() - started}}


def summary(roots, horizons):
    results = []
    for horizon in horizons:
        rows = [next(value for value in root["horizons"] if value["horizon_ticks"] == horizon) for root in roots]
        if not rows:
            continue
        selected = [row for row in rows if row["actual_score_range"] > 0]
        names = ("score_increment_mae", "terminal_brier", "predicted_top_uniform_tie_regret",
                 "actual_return_mean", "sampled_union_privileged_gain_over_current",
                 "expanded_minus_current_privileged_best_equal_candidates")
        results.append({"horizon_ticks": horizon, "roots": len(rows),
                        "roots_with_nonconstant_actual_returns": len(selected),
                        "roots_with_defined_tau_b": sum(row["kendall_tau_b"] is not None for row in selected),
                        "means": {name: statistics.fmean(row[name] for row in rows) for name in names},
                        "mean_kendall_tau_b_informative_roots": statistics.fmean(row["kendall_tau_b"] for row in selected
                                if row["kendall_tau_b"] is not None)
                            if any(row["kendall_tau_b"] is not None for row in selected) else None,
                        "note": "descriptive diagnostics only; roots within a trajectory are correlated; no training claim or significance test"})
    return results


def main(argv=None):
    args = parse_args(argv)
    started = time.perf_counter()
    hashes_before = source_hashes()
    rng = random.Random(args.seed)
    roots, trajectories = [], []
    total_ticks = 0
    stop_reason = "requested_roots_reached"
    capacity = 2 * args.candidates
    for seed_index, environment_seed in enumerate(args.seeds):
        if len(roots) >= args.roots:
            break
        quota = math.ceil((args.roots - len(roots)) / (len(args.seeds) - seed_index))
        collected, stalls = 0, 0
        trajectory = {"environment_seed_manifest_only": environment_seed, "roots": 0,
                      "actual_ticks": 0, "public_policy": "heuristic"}
        with NativeBatch([environment_seed] * capacity) as engine:
            observation = engine.observe()[0]
            if str(observation.get("map", "")).lower() != "london":
                raise RuntimeError("this diagnostic expects real London trajectories")
            next_root_tick = args.root_min_tick
            while not observation.get("terminal") and int(observation["tick"]) <= args.max_trajectory_ticks:
                if args.max_wall_seconds and time.perf_counter() - started >= args.max_wall_seconds:
                    stop_reason = "soft_wall_clock_limit"
                    break
                count = len(observation.get("stations", []))
                if count > args.max_stations:
                    break
                if int(observation["tick"]) >= next_root_tick and count >= args.min_stations \
                        and not observation.get("upgrade_offers"):
                    row = measure_root(engine, observation, args, rng)
                    row.update(trajectory_index=seed_index, root_index=len(roots))
                    roots.append(row)
                    collected += 1
                    trajectory["roots"] += 1
                    next_root_tick = int(observation["tick"]) + args.root_stride
                    print(json.dumps({"root": len(roots), "tick": observation["tick"], "stations": count,
                                      "seconds": round(row["timing"]["root_total_seconds"], 3),
                                      "counterfactual_ticks": sum(row["ledger"][name] for name in
                                          ("privileged_counterfactual_ticks", "public_counterfactual_ticks"))}), flush=True)
                    if collected >= quota or len(roots) >= args.roots:
                        break
                remaining = args.max_trajectory_ticks - int(observation["tick"])
                if remaining <= 0:
                    break
                action = HeuristicPolicy().act(observation).plan
                result = engine.step([action] + [plan()] * (capacity - 1),
                                     [min(args.decision_ticks, remaining)] + [0] * (capacity - 1))
                advanced = result["executed_ticks"][0]
                total_ticks += advanced
                trajectory["actual_ticks"] += advanced
                stalls = stalls + 1 if not advanced else 0
                if stalls > 32:
                    raise RuntimeError("trajectory made no progress for 32 public decisions")
                observation = result["observations"][0]
            trajectory.update(final_tick=observation["tick"], terminal=bool(observation.get("terminal")))
        trajectories.append(trajectory)
        if stop_reason == "soft_wall_clock_limit":
            break
    if len(roots) < args.roots and stop_reason != "soft_wall_clock_limit":
        stop_reason = "eligible_trajectory_states_exhausted"
    native = Path(native_module().__file__)
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT, capture_output=True, text=True, check=False)
    report = {
        "schema_version": 1,
        "scope": "public catalog proposal coverage and public reconstruction fidelity under heuristic continuation; privileged reference only",
        "limitations": ["No neural policy or current neural teacher is evaluated.",
                        "Exact branches share one realized hidden future, not an expected-value oracle or optimum.",
                        "Catalog arms use equal candidate counts; the reported union opportunity costs additional evaluations.",
                        "Only duration=1 plans are compared; temporal abstraction is not assessed.",
                        "Two or few particles give noisy forecasts; realized ranking disagreement conflates stochastic noise and reconstruction bias.",
                        "Candidate arms share common wait/heuristic baselines and reused computations; arm compute is conceptually matched, not an end-to-end latency race.",
                        "Roots within each heuristic trajectory are correlated; descriptive summaries do not establish improvement."],
        "config": {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()},
        "identity": {"git_head": git.stdout.strip(), "native_module": str(native),
                     "native_sha256": hashlib.sha256(native.read_bytes()).hexdigest(),
                     "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                     "environment_seed_sha256": signature(args.seeds),
                     "source_hashes": hashes_before,
                     "sources_unchanged_during_run": hashes_before == source_hashes()},
        "completed_roots": len(roots), "stop_reason": stop_reason,
        "wall_seconds": time.perf_counter() - started,
        "ledger": {"actual_trajectory_ticks": total_ticks,
                   **{name: sum(root["ledger"][name] for root in roots) for name in
                      ("privileged_counterfactual_ticks", "public_counterfactual_ticks")}},
        "summary": summary(roots, args.horizons), "trajectories": trajectories, "roots": roots,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"output": str(args.output.resolve()), "completed_roots": len(roots),
                      "wall_seconds": report["wall_seconds"], "stop_reason": stop_reason,
                      "ledger": report["ledger"], "summary": report["summary"]}), flush=True)
    return report


if __name__ == "__main__":
    main()
