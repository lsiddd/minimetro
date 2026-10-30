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


def worker_count(value):
    if value == "auto":
        from .native import default_worker_count
        return default_worker_count()
    return positive(value)


def training_arguments(command):
    destination = command.add_mutually_exclusive_group()
    destination.add_argument("--run-dir")
    destination.add_argument("--resume", metavar="RUN_DIR")
    command.add_argument("--allow-source-change", action="store_true",
                         help="explicitly resume after code changes, recording provenance and keeping optimizer/RNG/replay")
    duration = command.add_mutually_exclusive_group()
    duration.add_argument("--episodes", type=positive, default=argparse.SUPPRESS)
    duration.add_argument("--forever", action="store_true", default=argparse.SUPPRESS,
                          help="keep learning until Ctrl+C; do not change the game's Normal mode")
    duration.add_argument("--training-tick-budget", type=positive, default=argparse.SUPPRESS,
                          help="stop at this exact cumulative consumed collection-tick budget; excludes validation/planning")
    for name, kind in (("seed", int), ("decision-ticks", positive), ("max-ticks", positive),
                       ("learning-rate", float), ("warmup-episodes", int), ("search-every", positive),
                       ("teacher-limit", positive), ("width", positive), ("threads", positive),
                       ("workers", worker_count), ("simulation-workers", worker_count),
                       ("scenario-workers", worker_count), ("catalog-workers", worker_count), ("validation-every", int),
                       ("checkpoint-retention", positive), ("episode-retention", positive),
                       ("ppo-epochs", positive), ("sequence-length", positive), ("minibatch-size", positive),
                       ("burn-in", int), ("gamma", float), ("gae-lambda", float),
                       ("clip-ratio", float), ("target-kl", float), ("value-coefficient", float),
                       ("entropy-coefficient", float), ("teacher-coefficient", float),
                       ("graph-layers", int), ("replay-capacity", positive),
                       ("auxiliary-updates", int), ("auxiliary-batch-size", positive),
                       ("prediction-coefficient", float), ("shaping-coefficient", float), ("teacher-budget-ticks", int),
                       ("teacher-candidates", positive), ("teacher-particles", positive),
                       ("reanalysis-roots", int), ("validation-episodes", positive)):
        command.add_argument(f"--{name}", type=kind, default=argparse.SUPPRESS)
    for name, kind in (("q-lambda", float), ("q-epochs", positive), ("q-epsilon-start", float),
                       ("q-epsilon-end", float), ("q-epsilon-decay-decisions", positive),
                       ("q-weight-decay", float)):
        command.add_argument(f"--{name}", type=kind, default=argparse.SUPPRESS)
    command.add_argument("--q-trace", choices=("peng", "watkins"), default=argparse.SUPPRESS)
    command.add_argument("--search", action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS)
    command.add_argument("--compile-model", action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS,
                         help="compile hybrid tensor kernels; incurs startup cost and uses extra memory")
    command.add_argument("--lazy-inference", action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS,
                         help="score only the selected hierarchical plan group during collection")
    command.add_argument("--algorithm", choices=("hybrid", "ppo", "legacy", "pqn"), default=argparse.SUPPRESS)
    command.add_argument("--architecture-version", type=int, choices=(2, 3, 4, 5, 6), default=argparse.SUPPRESS,
                         help="explicit model architecture; v5 is hybrid without search/auxiliary updates; v6 is PQN only")
    command.add_argument("--actor-distribution", choices=("hierarchical", "joint"), default=argparse.SUPPRESS,
                         help="v4/v5 actor normalization; joint requires --no-lazy-inference and scores every plan")
    command.add_argument("--validation-mode", choices=("both", "deterministic", "stochastic"), default=argparse.SUPPRESS)
    command.add_argument("--replay-source", dest="replay_sources", action="append", default=argparse.SUPPRESS,
                         help="import public historical trajectories for auxiliary learning only")
    command.add_argument("--initial-checkpoint", default=argparse.SUPPRESS,
                         help="start a new run from these weights, with a fresh optimizer and RNG")


def resolve_training_config(overrides, resume=None, continuous_default=False):
    """Resume the recorded settings, then apply only explicitly supplied flags."""
    from dataclasses import asdict
    from .training import TrainConfig
    values = asdict(TrainConfig())
    if not resume and overrides.get("algorithm", "hybrid") == "hybrid":
        from .native import default_worker_count
        values.update(algorithm="hybrid", width=128, graph_layers=4, learning_rate=.0002,
                      threads=min(2, default_worker_count()),
                      catalog_workers=default_worker_count(),
                      ppo_epochs=2, sequence_length=64, burn_in=16, search=True,
                      search_every=32, teacher_limit=2, warmup_episodes=16,
                      teacher_budget_ticks=45000,
                      # Monitoring must not consume more games than training.
                      # Broad paired evaluation remains available via evaluate.
                      validation_every=128, validation_mode="deterministic",
                      validation_episodes=8)
    if not resume and overrides.get("algorithm") == "pqn":
        values.update(algorithm="pqn", gamma=1.0, shaping_coefficient=0.0, search=False,
                      auxiliary_updates=0, teacher_coefficient=0.0, replay_sources=[])
    if resume:
        import torch
        payload = torch.load(Path(resume) / "checkpoint.pt", map_location="cpu", weights_only=True)
        if payload.get("schema_version") != 1 or not isinstance(payload.get("train_config"), dict):
            raise ValueError("unsupported training checkpoint")
        values.update({key: value for key, value in payload["train_config"].items() if key in values})
        values["lazy_inference"] = payload["train_config"].get("lazy_inference", False)
        if "algorithm" not in payload["train_config"]:
            values["algorithm"] = "legacy"
    values.update(overrides)
    if "training_tick_budget" in overrides:
        values["forever"] = False
    elif "episodes" in overrides:
        values["training_tick_budget"] = None
        values["forever"] = False
    elif "forever" in overrides:
        values["training_tick_budget"] = None
    elif continuous_default and values["training_tick_budget"] is None:
        values["forever"] = True
    if values["learning_rate"] <= 0 or values["warmup_episodes"] < 0 or values["validation_every"] < 0:
        raise ValueError("learning rate must be positive; warmup/validation intervals cannot be negative")
    return TrainConfig(**values)


def parser():
    root = argparse.ArgumentParser(prog="minimetro-agent")
    sub = root.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train", help="collect real episodes, fit policy/value, save resumable checkpoints")
    training_arguments(train)
    start = sub.add_parser("start", help="continuous training + live dashboard + automatic browser opening")
    training_arguments(start)
    start.add_argument("--port", type=positive, default=8501,
                       help="preferred dashboard port; choose the next free port if occupied")
    start.add_argument("--browser", action=argparse.BooleanOptionalAction, default=True,
                       help="open the ready dashboard in the default browser")
    evaluate = sub.add_parser("evaluate", help="evaluate on explicit, held-out game seeds")
    evaluate.add_argument("--agent", choices=("random", "heuristic", "feasible_heuristic", "policy", "planner"), default="policy")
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
    evaluate.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True,
                          help="match the deployed policy; disable to evaluate policy sampling")
    evaluate.add_argument("--lazy-inference", action=argparse.BooleanOptionalAction, default=True,
                          help="score only the selected hierarchical group; disable for the original sampling layout")
    evaluate.add_argument("--planner-mode", choices=("sampled", "one-option"), default="sampled",
                          help="opt-in complete-option public-belief evaluation; legacy planner remains the default")
    evaluate.add_argument("--one-option-candidates", type=positive, default=4)
    evaluate.add_argument("--one-option-particles", type=positive, default=2)
    evaluate.add_argument("--one-option-workers", type=positive, default=1)
    compare = sub.add_parser("compare", help="paired seed bootstrap; insufficient evidence stays inconclusive")
    compare.add_argument("first")
    compare.add_argument("second")
    compare.add_argument("--output")
    compare.add_argument("--objective", choices=("score_until_terminal", "score_at_horizon"),
                         default="score_until_terminal",
                         help="choose lifetime score or an explicit common evaluation horizon")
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
    serve = sub.add_parser("serve", help="serve public-observation decisions over a local UNIX socket")
    serve.add_argument("--socket", required=True)
    serve.add_argument("--checkpoint")
    serve.add_argument("--agent", choices=("random", "heuristic", "feasible_heuristic", "policy", "planner"), default="planner")
    serve.add_argument("--threads", type=positive, default=1)
    serve.add_argument("--lazy-inference", action=argparse.BooleanOptionalAction, default=True,
                       help="score only the selected hierarchical group; disable for the original sampling layout")
    return root


def main(argv=None):
    arguments = vars(parser().parse_args(argv))
    command = arguments.pop("command")
    try:
        if command in {"train", "start"}:
            directory = arguments.pop("run_dir")
            resume = arguments.pop("resume")
            allow_source_change = arguments.pop("allow_source_change")
            if allow_source_change and not resume:
                raise ValueError("--allow-source-change requires --resume")
            if command == "start":
                from .session import launch
                port = arguments.pop("port")
                browser = arguments.pop("browser")
                config = resolve_training_config(arguments, resume, continuous_default=True)
                print(launch(config, directory=directory, resume=resume, port=port, open_browser=browser,
                             allow_source_change=allow_source_change))
            else:
                from .training import train
                print(train(resolve_training_config(arguments, resume), directory=directory, resume=resume,
                            allow_source_change=allow_source_change))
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
