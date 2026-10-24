#!/usr/bin/env python3
"""Exercise the actual Rust/Python learning loop and keep its evidence together."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--python", type=Path, default=root / ".venv/bin/python")
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args()
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    directory = (args.artifacts or root / "artifacts/agents" / f"smoke-{stamp}").resolve()
    directory.mkdir(parents=True, exist_ok=False)
    env = {**os.environ, "PYTHONPATH": str(root / "python")}
    # Resolving the venv executable's symlink selects its base interpreter and
    # silently loses the virtual environment's installed dependencies.
    python = str(args.python.absolute())
    commands = []

    def run(command):
        commands.append(command)
        (directory / "commands.json").write_text(json.dumps(commands, indent=2) + "\n")
        print("Running:", " ".join(command), flush=True)
        subprocess.run(command, cwd=root, env=env, check=True)

    def agent(*arguments):
        run([python, "-m", "minimetro_agent", *map(str, arguments)])

    try:
        if not args.skip_tests:
            run(["cargo", "test", "--locked", "--lib", "agent"])
            run(["cargo", "test", "--locked", "--test", "agent_runtime"])
            run([python, "-m", "pytest", "-q", "python/tests"])
        agent("benchmark", "--ticks", "1200", "--output", directory / "benchmark.json")
        training = directory / "train"
        common = ["--max-ticks", "36000", "--no-search", "--validation-every", "0"]
        agent("train", "--run-dir", training, "--episodes", "2", *common)
        agent("train", "--resume", training, "--episodes", "4", *common)
        learning = [json.loads(line) for line in (training / "learning.jsonl").read_text().splitlines()]
        if not any(row.get("optimizer_steps", 0) > 0 for row in learning):
            raise RuntimeError("smoke collected no complete episode with an optimizer update")
        checkpoint = training / "checkpoint.pt"
        for name in ("heuristic", "policy"):
            arguments = ["evaluate", "--agent", name, "--seeds", "700001:700009",
                         "--run-dir", directory / name, "--max-ticks", "12000"]
            if name == "policy":
                arguments += ["--checkpoint", checkpoint]
            agent(*arguments)
        agent("compare", directory / "heuristic", directory / "policy", "--output", directory / "comparison.json")
        summary = {"status": "passed", "scope": "functional_smoke_not_learning_improvement_evidence",
                   "optimizer_updates": sum(row.get("optimizer_steps", 0) for row in learning),
                   "training_episodes": len(learning)}
        (directory / "smoke.json").write_text(json.dumps(summary, indent=2) + "\n")
    except BaseException as error:
        (directory / "smoke.json").write_text(json.dumps({"status": "failed", "error": str(error)}, indent=2) + "\n")
        raise
    print(f"Verified functional learning loop: {directory}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
