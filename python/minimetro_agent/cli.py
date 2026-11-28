"""Local experiment commands. Use --help on any command for its full interface."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from minimetro_agent.contracts import CITIES


def seed_list(value):
    try:
        if ":" in value:
            first, last = map(int, value.split(":"))
            if not 0 <= first < last <= 2**64 or last - first > 10000:
                raise argparse.ArgumentTypeError("provide 1–10000 unsigned 64-bit seeds")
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

    from minimetro_agent.learning.afterstate import AfterstateTrainConfig
    from minimetro_agent.learning.cem import CemTrainConfig
    from minimetro_agent.learning.config import TrainConfig
    from minimetro_agent.learning.dispatch import DispatchTrainConfig
    from minimetro_agent.learning.world_config import WorldTrainConfig

    destination = command.add_mutually_exclusive_group()
    destination.add_argument("--run-dir")
    destination.add_argument("--resume", metavar="RUN_DIR")
    command.add_argument(
        "--print-config", action="store_true", help="print resolved configuration and exit"
    )
    duration = command.add_mutually_exclusive_group()
    defaults = {
        **asdict(DispatchTrainConfig()),
        **asdict(AfterstateTrainConfig()),
        **asdict(CemTrainConfig()),
        **asdict(WorldTrainConfig()),
        **asdict(TrainConfig()),
    }
    for name, value in defaults.items():
        flag = "--" + name.replace("_", "-")
        group = duration if name in {"episodes", "forever", "training_tick_budget"} else command
        options: dict[str, Any] = {"default": argparse.SUPPRESS}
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
        if name == "city":
            options["choices"] = CITIES
        if name == "validation_mode":
            options["choices"] = ("deterministic", "stochastic", "both")
        if name == "algorithm":
            options["choices"] = ("recurrent_ppo", "world_model", "cem", "afterstate", "dispatch")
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
    evaluate.add_argument("--city", choices=CITIES, help="override the checkpoint training city")
    evaluate.add_argument("--seeds", type=seed_list, default=list(range(10001, 10011)))
    evaluate.add_argument("--run-dir")
    evaluate.add_argument(
        "--decision-ticks",
        type=positive,
        help="override the checkpoint interval (baselines use 60)",
    )
    evaluate.add_argument("--max-ticks", type=positive, default=36000)
    evaluate.add_argument(
        "--budget-ms",
        type=float,
        default=None,
        help="response deadline in milliseconds for --realtime (default 200)",
    )
    evaluate.add_argument("--threads", type=positive, default=1)
    evaluate.add_argument(
        "--record-behavior",
        action="store_true",
        help="include full policy inputs and action catalogs in accelerated recordings",
    )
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
    export = sub.add_parser(
        "export-policy", help="save a standalone checkpoint for playing the game"
    )
    export.add_argument("checkpoint", help="training run, best.pt or checkpoint file")
    export.add_argument("output", help="new .pt file")
    replay = sub.add_parser("replay", help="open a recorded episode in the Bevy game")
    replay.add_argument("episode")
    replay.add_argument(
        "--debug", action="store_true", help="use a debug build in a source checkout"
    )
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
        if command in {"train", "start"}:
            directory = arguments.pop("run_dir")
            resume = arguments.pop("resume")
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
                    )
                )
            else:
                from minimetro_agent.runtime.training import train

                print(
                    train(
                        resolve_training_config(arguments, resume),
                        directory=directory,
                        resume=resume,
                    )
                )
        elif command == "evaluate":
            from minimetro_agent.runtime.evaluation import evaluate

            if arguments["agent"] == "policy":
                import torch

                torch.set_num_threads(arguments.pop("threads"))
            else:
                arguments.pop("threads")
            arguments["directory"] = arguments.pop("run_dir")
            print(evaluate(**arguments))
        elif command == "compare":
            from minimetro_agent.runtime.evaluation import compare_runs

            print(json.dumps(compare_runs(**arguments), indent=2))
        elif command == "export-policy":
            from minimetro_agent.policy.loading import export_policy

            print(export_policy(arguments["checkpoint"], arguments["output"]))
        elif command == "replay":
            episode = Path(arguments["episode"]).resolve()
            with episode.open(encoding="utf-8") as stream:
                header = next((json.loads(line) for line in stream if line.strip()), None)
            if not isinstance(header, dict) or header.get("type") != "episode":
                raise ValueError("not an episode JSONL file")
            module = Path(__file__).resolve()
            project = module.parents[2]
            if (
                module == project / "python/minimetro_agent/cli.py"
                and (project / "Cargo.toml").is_file()
            ):
                cmd = ["cargo", "run", "--locked"]
                if not arguments["debug"]:
                    cmd.append("--release")
                return subprocess.run(
                    [*cmd, "--", "--replay", str(episode)], cwd=project
                ).returncode
            binary = shutil.which("mini-metro")
            if binary is None:
                raise ValueError("replay requires the mini-metro desktop executable on PATH")
            return subprocess.run([binary, "--replay", str(episode)]).returncode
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
