"""Time and verify one pass through the London river workloads in a fresh process."""

import argparse
import gzip
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "docs/experiments/london-river-simd-v6"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def measure_mask(native, report):
    blob = (FIXTURE / "cases.jsonl.gz").read_bytes()
    if hashlib.sha256(blob).hexdigest() != report["input_gzip_sha256"]:
        raise ValueError("geometry fixture changed")
    cases = [json.loads(line) for line in gzip.decompress(blob).splitlines()]
    start = time.process_time()
    answers = [
        native.public_route_choices(obs, plans, fast=False, occupied=True) for obs, plans in cases
    ]
    elapsed = time.process_time() - start
    digest = hashlib.sha256(canonical(answers)).hexdigest()
    if digest != report["allowed_indices_sha256"]:
        raise ValueError("a legal action or its order changed")
    return elapsed, digest


def measure_games(native, report):
    import torch
    from minimetro_agent.policy.loading import load_policy

    checkpoint = ROOT / report["checkpoint"]
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != report["checkpoint_sha256"]:
        raise ValueError("checkpoint changed")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start = time.process_time()
    episodes = []
    for case in report["episodes"]:
        seed = case["seed"]
        agent, _ = load_policy(checkpoint)
        agent.reset_for_interval(agent.decision_ticks)
        env = native.SimBatch([seed], 1, "London")
        digest = hashlib.sha256()
        try:
            obs = env.observe_objects()[0]
            decisions = 0
            while not obs["terminal"]:
                decision = agent.act_batch([agent], [obs])[0]
                step = env.step_active([0], [decision.plan], [agent.decision_ticks])
                after, outcome = step["observations"][0], step["outcomes"][0]
                if step["truncated"][0]:
                    raise ValueError("game truncated")
                agent.observe_transition(obs, decision, after, outcome, step["executed_ticks"][0])
                digest.update(
                    canonical([decision.plan, outcome["accepted"], after["tick"], after["score"]])
                )
                obs = after
                decisions += 1
            episodes.append(
                dict(
                    seed=seed,
                    score=obs["score"],
                    ticks=obs["tick"],
                    decisions=decisions,
                    trace=digest.hexdigest(),
                )
            )
        finally:
            env.close()
    elapsed = time.process_time() - start
    if episodes != report["unchanged_actions"]:
        raise ValueError("a complete-game trajectory changed")
    return elapsed, episodes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", choices=["games", "mask"])
    parser.add_argument("extension", type=Path, help="release Python extension for this run")
    args = parser.parse_args()
    name = "minimetro_agent.minimetro_native"
    spec = importlib.util.spec_from_file_location(name, args.extension.resolve())
    native = importlib.util.module_from_spec(spec)
    sys.modules[name] = native
    spec.loader.exec_module(native)
    report = json.loads((FIXTURE / "result.json").read_text())
    if native.RULES_VERSION != report["rules_version"]:
        raise ValueError("incompatible rules")
    measure = measure_mask if args.workload == "mask" else measure_games
    elapsed, result = measure(native, report)
    print(json.dumps({"process_time": elapsed, "result": result}))


if __name__ == "__main__":
    main()
