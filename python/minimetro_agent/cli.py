"""Local experiment commands. Use --help on any command for its full interface."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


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
    if len(values) != len(set(values)):
        raise argparse.ArgumentTypeError("duplicate seeds are not allowed")
    return values


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def worker_count(value):
    if value == "auto":
        from minimetro_agent.engine.native import default_worker_count

        return default_worker_count()
    return positive(value)


def training_arguments(command):
    from dataclasses import asdict

    from minimetro_agent.learning.config import TrainConfig
    from minimetro_agent.learning.world_config import WorldTrainConfig

    destination = command.add_mutually_exclusive_group()
    destination.add_argument("--run-dir")
    destination.add_argument("--resume", metavar="RUN_DIR")
    command.add_argument("--allow-source-change", action="store_true")
    command.add_argument(
        "--print-config", action="store_true", help="print resolved configuration and exit"
    )
    duration = command.add_mutually_exclusive_group()
    defaults = {**asdict(WorldTrainConfig()), **asdict(TrainConfig())}
    for name, value in defaults.items():
        flag = "--" + name.replace("_", "-")
        group = duration if name in {"episodes", "forever", "training_tick_budget"} else command
        options = {"default": argparse.SUPPRESS}
        if isinstance(value, bool):
            options["action"] = argparse.BooleanOptionalAction
        elif name in {"workers", "simulation_workers", "catalog_workers"}:
            options["type"] = worker_count
        else:
            options["type"] = (
                int
                if name == "training_tick_budget"
                else float
                if name == "wall_seconds"
                else str
                if value is None
                else type(value)
            )
        if name == "validation_mode":
            options["choices"] = ("deterministic", "stochastic", "both")
        if name == "algorithm":
            options["choices"] = ("recurrent_ppo", "world_model")
        if name == "device":
            options["choices"] = ("cpu", "mps")
        group.add_argument(flag, **options)


def resolve_training_config(overrides, resume=None, continuous_default=False):
    from minimetro_agent.runtime.configuration import resolve_config

    return resolve_config(overrides, resume=resume, continuous_default=continuous_default)


def parser():
    root = argparse.ArgumentParser(prog="minimetro-agent")
    sub = root.add_subparsers(dest="command", required=True)
    train = sub.add_parser(
        "train", help="collect real episodes, fit policy/value, save resumable checkpoints"
    )
    training_arguments(train)
    pilot = sub.add_parser(
        "world-experiment", help="bounded world-model quality pilot with a frozen PPO reference"
    )
    pilot.add_argument("--baseline", required=True)
    pilot.add_argument("--run-dir", required=True)
    pilot.add_argument("--budget-seconds", type=positive, default=14400)
    start = sub.add_parser(
        "start", help="continuous training + live dashboard + automatic browser opening"
    )
    training_arguments(start)
    start.add_argument(
        "--port",
        type=positive,
        default=8501,
        help="preferred dashboard port; choose the next free port if occupied",
    )
    start.add_argument(
        "--browser",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="open the ready dashboard in the default browser",
    )
    evaluate = sub.add_parser("evaluate", help="evaluate on explicit, held-out game seeds")
    evaluate.add_argument(
        "--agent", choices=("random", "heuristic", "feasible_heuristic", "policy"), default="policy"
    )
    evaluate.add_argument("--checkpoint")
    evaluate.add_argument("--seeds", type=seed_list, default=list(range(10001, 10011)))
    evaluate.add_argument("--run-dir")
    evaluate.add_argument("--decision-ticks", type=positive, default=60)
    evaluate.add_argument("--max-ticks", type=positive, default=36000)
    evaluate.add_argument(
        "--budget-ms",
        type=float,
        default=None,
        help="wall-clock planner cap; omit for fixed simulated-compute comparisons",
    )
    evaluate.add_argument(
        "--value",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="use value only when its checkpoint passed held-out calibration",
    )
    evaluate.add_argument("--threads", type=positive, default=1)
    evaluate.add_argument(
        "--realtime",
        action="store_true",
        help="advance the city at 60 Hz while the agent plans asynchronously",
    )
    evaluate.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="match the deployed policy; disable to evaluate policy sampling",
    )
    evaluate.add_argument(
        "--lazy-inference",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="score only the selected hierarchical group; disable for the original sampling layout",
    )
    compare = sub.add_parser(
        "compare", help="paired seed bootstrap; insufficient evidence stays inconclusive"
    )
    compare.add_argument("first")
    compare.add_argument("second")
    compare.add_argument("--output")
    compare.add_argument(
        "--objective",
        choices=("score_until_terminal", "score_at_horizon"),
        default="score_until_terminal",
        help="choose lifetime score or an explicit common evaluation horizon",
    )
    replay = sub.add_parser("replay", help="open a recorded episode in the Bevy game")
    replay.add_argument("episode")
    replay.add_argument("--debug", action="store_true")
    benchmark = sub.add_parser("benchmark", help="measure the actual accelerated Rust engine")
    benchmark.add_argument("--ticks", type=positive, default=1200)
    benchmark.add_argument("--environments", type=positive, default=2)
    benchmark.add_argument("--seed", type=int, default=42)
    benchmark.add_argument("--workers", type=worker_count, default=None)
    benchmark.add_argument("--output")
    dashboard = sub.add_parser("dashboard", help="browse local run artifacts with Streamlit/Plotly")
    dashboard.add_argument("--runs-dir", default="artifacts/agents/runs")
    dashboard.add_argument("--port", type=positive, default=8501)
    serve = sub.add_parser(
        "serve", help="serve public-observation decisions over a local UNIX socket"
    )
    serve.add_argument("--socket", required=True)
    serve.add_argument("--checkpoint")
    serve.add_argument(
        "--agent", choices=("random", "heuristic", "feasible_heuristic", "policy"), default="policy"
    )
    serve.add_argument("--threads", type=positive, default=1)
    serve.add_argument(
        "--lazy-inference",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="score only the selected hierarchical group; disable for the original sampling layout",
    )
    return root


def main(argv=None):
    arguments = vars(parser().parse_args(argv))
    command = arguments.pop("command")
    try:
        if command == "world-experiment":
            from minimetro_agent.runtime.world_experiment import run_experiment

            arguments["directory"] = arguments.pop("run_dir")
            print(run_experiment(**arguments))
            return 0
        if command in {"train", "start"}:
            directory = arguments.pop("run_dir")
            resume = arguments.pop("resume")
            allow_source_change = arguments.pop("allow_source_change")
            print_config = arguments.pop("print_config")
            if print_config:
                from dataclasses import asdict

                options = {
                    key: value for key, value in arguments.items() if key not in {"port", "browser"}
                }
                print(
                    json.dumps(
                        asdict(resolve_training_config(options, resume, command == "start")),
                        indent=2,
                    )
                )
                return 0
            if allow_source_change and not resume:
                raise ValueError("--allow-source-change requires --resume")
            if command == "start":
                from minimetro_agent.runtime.session import launch

                port = arguments.pop("port")
                browser = arguments.pop("browser")
                config = resolve_training_config(arguments, resume, continuous_default=True)
                print(
                    launch(
                        config,
                        directory=directory,
                        resume=resume,
                        port=port,
                        open_browser=browser,
                        allow_source_change=allow_source_change,
                    )
                )
            else:
                from minimetro_agent.runtime.training import train

                print(
                    train(
                        resolve_training_config(arguments, resume),
                        directory=directory,
                        resume=resume,
                        allow_source_change=allow_source_change,
                    )
                )
        elif command == "evaluate":
            from minimetro_agent.runtime.evaluation import evaluate

            if arguments["agent"] in {"policy", "planner"}:
                import torch

                torch.set_num_threads(arguments.pop("threads"))
            else:
                arguments.pop("threads")
            arguments["directory"] = arguments.pop("run_dir")
            arguments["use_value"] = arguments.pop("value")
            print(evaluate(**arguments))
        elif command == "compare":
            from minimetro_agent.runtime.evaluation import compare_runs

            print(json.dumps(compare_runs(**arguments), indent=2))
        elif command == "replay":
            from minimetro_agent.artifacts.store import read_jsonl

            episode = Path(arguments["episode"]).resolve()
            rows = read_jsonl(episode)
            if not rows or rows[0].get("type") != "episode":
                raise ValueError("not an episode JSONL file")
            cmd = (
                ["cargo", "run"]
                + ([] if arguments["debug"] else ["--release"])
                + ["--", "--replay", str(episode)]
            )
            return subprocess.run(
                cmd, cwd=Path(__file__).resolve().parents[2], check=False
            ).returncode
        elif command == "benchmark":
            from minimetro_agent.artifacts.store import atomic_json
            from minimetro_agent.runtime.evaluation import benchmark

            output = arguments.pop("output")
            result = benchmark(**arguments)
            if output:
                atomic_json(output, result)
            print(json.dumps(result, indent=2))
        elif command == "dashboard":
            try:
                import streamlit  # noqa: F401
            except ImportError as error:
                raise RuntimeError(
                    "install the dashboard extra: pip install -e '.[dashboard]'"
                ) from error
            script = Path(__file__).with_name("dashboard.py")
            cmd = [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                str(script),
                "--server.address=127.0.0.1",
                f"--server.port={arguments['port']}",
                "--",
                "--runs-dir",
                str(Path(arguments["runs_dir"]).resolve()),
            ]
            return subprocess.run(cmd, check=False).returncode
        elif command == "serve":
            from minimetro_agent.runtime.service import serve

            arguments["socket_path"] = arguments.pop("socket")
            serve(**arguments)
        return 0
    except KeyboardInterrupt:
        print(
            "Interrupted; completed checkpoints and partial artifacts were preserved.",
            file=sys.stderr,
        )
        return 130
    except (ValueError, RuntimeError, OSError, ImportError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
