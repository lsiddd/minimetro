"""Local experiment commands. Use --help on any command for its full interface."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys


def seed_list(value):
    try:
        if ":" in value:
            first, last = map(int, value.split(":"))
            values = list(range(first, last))
        else:
            values = [int(part) for part in value.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError("use comma-separated seeds or start:stop") from error
    if not values or len(values) > 10000 or any(value < 0 or value >= 2**64 for value in values):
        raise argparse.ArgumentTypeError("provide 1–10000 unsigned 64-bit seeds")
    return values


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def parser():
    root = argparse.ArgumentParser(prog="minimetro-agent")
    sub = root.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train", help="collect real episodes, fit policy/value, save resumable checkpoints")
    train.add_argument("--run-dir")
    train.add_argument("--resume", metavar="RUN_DIR")
    train.add_argument("--episodes", type=positive, default=50)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--decision-ticks", type=positive, default=60)
    train.add_argument("--max-ticks", type=positive, default=36000)
    train.add_argument("--learning-rate", type=float, default=0.0003)
    train.add_argument("--warmup-episodes", type=int, default=10)
    train.add_argument("--search", action=argparse.BooleanOptionalAction, default=True)
    train.add_argument("--search-every", type=positive, default=8)
    train.add_argument("--teacher-limit", type=positive, default=3)
    train.add_argument("--width", type=positive, default=64)
    train.add_argument("--threads", type=positive, default=1)
    train.add_argument("--workers", type=positive, default=2)
    train.add_argument("--validation-every", type=int, default=10)
    evaluate = sub.add_parser("evaluate", help="evaluate on explicit, held-out game seeds")
    evaluate.add_argument("--agent", choices=("random", "heuristic", "policy", "planner"), default="policy")
    evaluate.add_argument("--checkpoint")
    evaluate.add_argument("--seeds", type=seed_list, default=list(range(10001, 10011)))
    evaluate.add_argument("--run-dir")
    evaluate.add_argument("--decision-ticks", type=positive, default=60)
    evaluate.add_argument("--max-ticks", type=positive, default=36000)
    evaluate.add_argument("--budget-ms", type=float, default=None,
                          help="wall-clock planner cap; omit for fixed simulated-compute comparisons")
    evaluate.add_argument("--value", action=argparse.BooleanOptionalAction, default=True,
                          help="use value only when its checkpoint passed held-out calibration")
    evaluate.add_argument("--threads", type=positive, default=1)
    evaluate.add_argument("--realtime", action="store_true",
                          help="advance the city at 60 Hz while the agent plans asynchronously")
    compare = sub.add_parser("compare", help="paired seed bootstrap; insufficient evidence stays inconclusive")
    compare.add_argument("first")
    compare.add_argument("second")
    compare.add_argument("--output")
    replay = sub.add_parser("replay", help="open a recorded episode in the Bevy game")
    replay.add_argument("episode")
    replay.add_argument("--debug", action="store_true")
    benchmark = sub.add_parser("benchmark", help="measure the actual accelerated Rust engine")
    benchmark.add_argument("--ticks", type=positive, default=1200)
    benchmark.add_argument("--environments", type=positive, default=2)
    benchmark.add_argument("--seed", type=int, default=42)
    benchmark.add_argument("--output")
    dashboard = sub.add_parser("dashboard", help="browse local run artifacts with Streamlit/Plotly")
    dashboard.add_argument("--runs-dir", default="artifacts/agents/runs")
    dashboard.add_argument("--port", type=positive, default=8501)
    serve = sub.add_parser("serve", help="serve public-observation decisions over a local UNIX socket")
    serve.add_argument("--socket", required=True)
    serve.add_argument("--checkpoint")
    serve.add_argument("--agent", choices=("random", "heuristic", "policy", "planner"), default="planner")
    serve.add_argument("--threads", type=positive, default=1)
    return root


def main(argv=None):
    arguments = vars(parser().parse_args(argv))
    command = arguments.pop("command")
    try:
        if command == "train":
            from .training import TrainConfig, train
            directory = arguments.pop("run_dir")
            resume = arguments.pop("resume")
            if arguments["learning_rate"] <= 0 or arguments["warmup_episodes"] < 0 or arguments["validation_every"] < 0:
                raise ValueError("learning rate must be positive; warmup/validation intervals cannot be negative")
            print(train(TrainConfig(**arguments), directory=directory, resume=resume))
        elif command == "evaluate":
            from .evaluation import evaluate
            if arguments["agent"] in {"policy", "planner"}:
                import torch
                torch.set_num_threads(arguments.pop("threads"))
            else:
                arguments.pop("threads")
            arguments["directory"] = arguments.pop("run_dir")
            arguments["use_value"] = arguments.pop("value")
            print(evaluate(**arguments))
        elif command == "compare":
            from .evaluation import compare_runs
            print(json.dumps(compare_runs(**arguments), indent=2))
        elif command == "replay":
            from .runs import read_jsonl
            episode = Path(arguments["episode"]).resolve()
            rows = read_jsonl(episode)
            if not rows or rows[0].get("type") != "episode":
                raise ValueError("not an episode JSONL file")
            cmd = ["cargo", "run"] + ([] if arguments["debug"] else ["--release"]) + ["--", "--replay", str(episode)]
            return subprocess.run(cmd, cwd=Path(__file__).resolve().parents[2], check=False).returncode
        elif command == "benchmark":
            from .evaluation import benchmark
            from .runs import atomic_json
            output = arguments.pop("output")
            result = benchmark(**arguments)
            if output:
                atomic_json(output, result)
            print(json.dumps(result, indent=2))
        elif command == "dashboard":
            try:
                import streamlit  # noqa: F401
            except ImportError as error:
                raise RuntimeError("install the dashboard extra: pip install -e '.[dashboard]'") from error
            script = Path(__file__).with_name("dashboard.py")
            cmd = [sys.executable, "-m", "streamlit", "run", str(script),
                   "--server.address=127.0.0.1", f"--server.port={arguments['port']}", "--",
                   "--runs-dir", str(Path(arguments["runs_dir"]).resolve())]
            return subprocess.run(cmd, check=False).returncode
        elif command == "serve":
            from .service import serve
            arguments["socket_path"] = arguments.pop("socket")
            serve(**arguments)
        return 0
    except KeyboardInterrupt:
        print("Interrupted; completed checkpoints and partial artifacts were preserved.", file=sys.stderr)
        return 130
    except (ValueError, RuntimeError, OSError, ImportError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
