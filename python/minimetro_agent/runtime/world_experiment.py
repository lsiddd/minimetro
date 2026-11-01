"""Bounded, reproducible quality pilot for the new world-model agent.

The experiment fixes a PPO reference, profiles the full collection/update cycle,
trains a fresh agent and an imagination-off ablation, then evaluates frozen
policies on disjoint paired seeds. Incomplete or censored tests cannot pass.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import resource
import signal
import subprocess
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from minimetro_agent.artifacts.store import atomic_json
from minimetro_agent.engine.native import NativeBatch
from minimetro_agent.learning.world import WorldLearner
from minimetro_agent.learning.world_config import WorldTrainConfig
from minimetro_agent.policy.loading import (
    build_model,
    load_policy,
    model_payload,
    training_model_config,
)
from minimetro_agent.runtime.collection import Collector, option_safe_prefixes
from minimetro_agent.runtime.evaluation import compare_runs


def device_profile():
    """Numerical gate plus the actual graph/catalog/engine/learner path."""
    torch.set_num_threads(1)
    config = WorldTrainConfig(
        workers=8, max_ticks=2400, validation_every=0, imagination_warmup=0, imagination_ramp=1
    )
    reports = {}
    for device in ("cpu", "mps"):
        try:
            if device == "mps":
                if not torch.backends.mps.is_available():
                    reports[device] = {"available": False}
                    continue
                torch.manual_seed(731)
                cpu = build_model(training_model_config(config))
                metal = copy.deepcopy(cpu).to("mps")
                with NativeBatch([314159]) as engine:
                    observations = engine.observe()
                actions = [cpu.candidates(observations[0])]
                outputs = []
                for model in (cpu, metal):
                    logits, values, hidden = model.forward_batch(observations, actions)
                    loss = (
                        logits[0].square().mean() + values.square().mean() + hidden.square().mean()
                    )
                    loss.backward()
                    outputs.append(
                        (logits[0].detach().cpu(), values.detach().cpu(), hidden.detach().cpu())
                    )
                for a, b in zip(*outputs):
                    torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-5)
                for a, b in zip(cpu.parameters(), metal.parameters()):
                    if a.grad is not None:
                        torch.testing.assert_close(a.grad, b.grad.cpu(), rtol=3e-3, atol=3e-5)
                del cpu, metal
            torch.manual_seed(config.seed)
            if device == "mps":
                torch.mps.manual_seed(config.seed)
            model = build_model(training_model_config(config)).to(device)
            learner = WorldLearner(model, replace(config, device=device))
            collector = Collector(model, config, np.random.default_rng(config.seed))
            started = time.monotonic()
            try:
                metrics, traces = collector.collect(
                    list(range(config.workers)), config.max_ticks, None
                )
            finally:
                collector.close()
            traces, metrics, usage = option_safe_prefixes(
                traces, metrics, cap=config.max_ticks, decision_ticks=60, model=model
            )
            update = learner.fit(traces, metrics)
            if device == "mps":
                torch.mps.synchronize()
            if not update["optimizer_steps"]:
                raise RuntimeError("device profile did not exercise an optimizer update")
            reports[device] = {
                "available": True,
                "numerics_passed": True,
                "cycle_seconds": time.monotonic() - started,
                "ticks": usage["consumed_ticks"],
                "optimizer_steps": update["optimizer_steps"],
                "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                * (1 if sys.platform == "darwin" else 1024),
            }
            del learner, collector, model, traces
        except (RuntimeError, NotImplementedError, AssertionError) as error:
            if device == "cpu":
                raise
            reports[device] = {
                "available": torch.backends.mps.is_available(),
                "numerics_passed": False,
                "reason": str(error),
            }
    mps = reports.get("mps", {})
    selected = (
        "mps"
        if (
            mps.get("numerics_passed")
            and mps["cycle_seconds"] <= 0.8 * reports["cpu"]["cycle_seconds"]
        )
        else "cpu"
    )
    return {
        "devices": reports,
        "selected_device": selected,
        "selection_rule": "MPS requires numerical agreement and at least 20% shorter full cycle",
        "profile_config": asdict(config),
    }


def freeze_policy(source, destination):
    source = Path(source)
    if source.is_dir():
        source = source / ("best.pt" if (source / "best.pt").exists() else "checkpoint.pt")
    raw = source.read_bytes()
    import io

    policy, payload = load_policy(io.BytesIO(raw))
    frozen = {
        "schema_version": 2,
        **model_payload(policy.model),
        "train_config": payload.get("train_config"),
        "completed_episodes": payload.get("completed_episodes"),
        "value_calibration": payload.get("value_calibration", {"validated": False}),
    }
    torch.save(frozen, destination)
    return {
        "source": str(source.resolve()),
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "checkpoint": str(Path(destination).resolve()),
        "sha256": hashlib.sha256(Path(destination).read_bytes()).hexdigest(),
        "completed_episodes": payload.get("completed_episodes"),
        "training_elapsed_seconds": payload.get("elapsed_training_seconds"),
        "training_ticks": payload.get("learning_ledger", {}).get("consumed_ticks"),
    }


def run_logged(arguments, log, timeout):
    """Bound every child; a second interrupt preserves the last committed batch."""
    with Path(log).open("w") as stream:
        process = subprocess.Popen(
            [sys.executable, *arguments],
            stdout=stream,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
        started = time.monotonic()
        timed_out = False
        try:
            try:
                code = process.wait(timeout=max(0.01, timeout))
            except subprocess.TimeoutExpired:
                timed_out = True
                process.send_signal(signal.SIGINT)
                try:
                    code = process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.send_signal(signal.SIGINT)
                    try:
                        code = process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        code = process.wait()
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    if code and not timed_out:
        raise RuntimeError(f"experiment command failed ({code}); see {log}")
    return {
        "returncode": code,
        "timed_out": timed_out,
        "wall_seconds": time.monotonic() - started,
        "log": str(log),
    }


def meets_goal(report, reference_mean, candidate_mean, expected_seeds=64):
    return (
        report["conclusion"] == "improved"
        and not report["truncated"]
        and report["paired_seeds"] == expected_seeds
        and reference_mean > 0
        and candidate_mean >= 1.5 * reference_mean
    )


def run_experiment(*, baseline, directory, budget_seconds=14400):
    if not 60 <= budget_seconds <= 14400:
        raise ValueError("pilot budget must be between 60 and 14400 seconds")
    directory = Path(directory).resolve()
    if directory.exists() and any(directory.iterdir()):
        raise ValueError("experiment directory must be empty")
    directory.mkdir(parents=True, exist_ok=True)
    snapshots = directory / "snapshots"
    snapshots.mkdir()
    report = {
        "status": "running",
        "budget_seconds": budget_seconds,
        "phases": {},
        "scope": "one training seed; not training-seed robustness",
        "test_seeds": list(range(10001, 10065)),
        "validation_seeds": list(range(910001, 910017)),
    }
    started = time.monotonic()
    deadline = started + budget_seconds
    report["baseline"] = freeze_policy(baseline, snapshots / "ppo.pt")

    def publish(phase):
        report["phase"] = phase
        report["elapsed_seconds"] = time.monotonic() - started
        atomic_json(directory / "experiment.json", report)
        print(f"world experiment: {phase}", flush=True)

    def child(name, arguments, limit):
        publish(name)
        result = run_logged(
            arguments,
            directory / f"{name}.log",
            min(limit, max(0.01, deadline - time.monotonic() - 15)),
        )
        report["phases"][name] = result
        return result

    try:
        child(
            "profile",
            [
                "-m",
                "minimetro_agent.runtime.world_experiment",
                "--profile-output",
                str(directory / "profile.json"),
            ],
            budget_seconds / 16,
        )
        profile_path = directory / "profile.json"
        if not profile_path.exists():
            raise RuntimeError("device profiling did not finish within its budget")
        profile = json.loads(profile_path.read_text())
        report["profile"] = profile
        device = profile["selected_device"]
        matched = budget_seconds * 30 / 240
        total_train = budget_seconds * 150 / 240
        common = [
            "-m",
            "minimetro_agent",
            "train",
            "--algorithm",
            "world_model",
            "--device",
            device,
            "--forever",
            "--validation-every",
            "64",
            "--validation-episodes",
            "16",
            "--checkpoint-retention",
            "2",
            "--episode-retention",
            "8",
        ]
        child(
            "world_30",
            [*common, "--run-dir", str(directory / "world"), "--wall-seconds", str(matched)],
            matched + 30,
        )
        report["world_matched"] = freeze_policy(directory / "world", snapshots / "world_matched.pt")
        child(
            "world_final",
            [*common, "--resume", str(directory / "world"), "--wall-seconds", str(total_train)],
            total_train - matched + 30,
        )
        report["world_final"] = freeze_policy(directory / "world", snapshots / "world_final.pt")
        child(
            "ablation",
            [
                *common,
                "--run-dir",
                str(directory / "ablation"),
                "--wall-seconds",
                str(matched),
                "--imagination-weight",
                "0",
            ],
            matched + 30,
        )
        report["ablation"] = freeze_policy(directory / "ablation", snapshots / "ablation.pt")
        evaluations = {}
        for name in ("ppo", "world_final", "world_matched", "ablation", "feasible_heuristic"):
            if time.monotonic() >= deadline - 15:
                break
            args = [
                "-m",
                "minimetro_agent",
                "evaluate",
                "--seeds",
                "10001:10065",
                "--run-dir",
                str(directory / f"eval_{name}"),
                "--threads",
                "1",
                "--max-ticks",
                "36000",
            ]
            args += (
                ["--agent", "feasible_heuristic"]
                if name == "feasible_heuristic"
                else ["--checkpoint", str(snapshots / f"{name}.pt")]
            )
            result = child(f"eval_{name}", args, deadline - time.monotonic() - 15)
            summary = directory / f"eval_{name}" / "summary.json"
            if summary.exists() and not result["timed_out"]:
                evaluations[name] = json.loads(summary.read_text())
        report["evaluations"] = evaluations
        if "ppo" in evaluations and "world_final" in evaluations:
            comparison = compare_runs(directory / "eval_ppo", directory / "eval_world_final")
            report["comparison"] = comparison
            report["goal_met"] = meets_goal(
                comparison,
                evaluations["ppo"]["mean_score"],
                evaluations["world_final"]["mean_score"],
            )
            report["score_gain_fraction"] = (
                evaluations["world_final"]["mean_score"] / evaluations["ppo"]["mean_score"] - 1
                if evaluations["ppo"]["mean_score"]
                else None
            )
        else:
            report.update(
                goal_met=False,
                comparison={"conclusion": "inconclusive", "reason": "evaluation_budget_exhausted"},
            )
        if "ablation" in evaluations and "world_matched" in evaluations:
            report["imagination_comparison"] = compare_runs(
                directory / "eval_ablation", directory / "eval_world_matched"
            )
        report["status"] = "completed" if len(evaluations) == 5 else "incomplete"
        publish(report["status"])
    except BaseException as error:
        report.update(status="failed", error=str(error))
        publish("failed")
        raise
    return directory


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile-output", required=True)
    args = parser.parse_args()
    atomic_json(args.profile_output, device_profile())
