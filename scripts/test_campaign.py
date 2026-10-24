#!/usr/bin/env python3
"""The same bounded test suite locally and in CI; artifacts survive every failure."""
import argparse
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import tempfile
import time

from graphics_smoke import stop
from graphical_cases import cases
from campaign_sources import completed_simulation, simulation_directory, simulation_log, simulation_sources

PROJECT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("short", "nightly"), default="short")
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--skip-checks", action="store_true", help="Run campaigns with previously verified sources")
    parser.add_argument("--bounded-builds", action="store_true",
                        help="Discard this package's build artifacts between scenario groups; keep dependencies")
    parser.add_argument("--completed-simulations", type=Path,
                        help="Reuse successful simulations with identical source hashes and duration")
    args = parser.parse_args()
    root = (args.artifacts or Path(tempfile.mkdtemp(prefix="minimetro-suite-"))).resolve()
    root.mkdir(parents=True, exist_ok=True)
    print(f"Suite artifacts: {root}", flush=True)
    results = []
    started = time.monotonic()
    env = os.environ.copy()
    env["RUST_BACKTRACE"] = "1"
    env["MINIMETRO_DISABLE_AUDIO"] = "1"
    (root / "sources.json").write_text(json.dumps(simulation_sources(PROJECT), indent=2) + "\n")

    def record():
        (root / "suite.json").write_text(json.dumps({"profile": args.profile,
            "bounded_builds": args.bounded_builds, "incremental": env.get("CARGO_INCREMENTAL"),
            "target_directory": env.get("CARGO_TARGET_DIR", str(PROJECT / "target")),
            "seconds": time.monotonic() - started, "results": results}, indent=2) + "\n")

    def run(name, command, timeout=1800):
        entry = {"name": name, "command": command,
                 "disk_before": shutil.disk_usage(PROJECT)._asdict()}
        results.append(entry)
        record()
        print(f"Running {name}", flush=True)
        then = time.monotonic()
        with (root / f"{name}.log").open("w") as log:
            try:
                process = subprocess.Popen(command, cwd=PROJECT, env=env, stdout=log,
                                           stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    result = process.wait(timeout=timeout)
                    if result:
                        raise subprocess.CalledProcessError(result, command)
                finally:
                    stop(process, group=True)
                entry["success"] = True
            except BaseException as error:
                entry["success"] = False
                entry["error"] = str(error)
                log.flush()
                print((root / f"{name}.log").read_text(errors="replace")[-15000:], flush=True)
                raise
            finally:
                entry["seconds"] = time.monotonic() - then
                entry["disk_after"] = shutil.disk_usage(PROJECT)._asdict()
                if not entry.get("success"):
                    print(f"Disk free after {name}: {entry['disk_after']['free']} bytes", flush=True)
                record()

    def clean_app(name):
        if args.bounded_builds:
            run(f"clean-app-{name}", ["cargo", "clean", "--package", "mini-metro", "--profile", "dev"])

    if not args.skip_checks:
        run("format", ["cargo", "fmt", "--check"])
        run("architecture", ["python3", "scripts/check_architecture.py"])
        run("python", ["python3", "-B", "-m", "unittest", "discover", "-s", "scripts", "-p", "test_*.py"])
        run("clippy", ["cargo", "clippy", "--locked", "--all-targets", "--", "-D", "warnings"])
        # An unqualified cargo test also links every graphical example. Clippy
        # checks all targets; only actual tests and selected scenarios need binaries.
        run("rust-tests", ["cargo", "test", "--locked", "--tests", "--", "--test-threads=2"])
        run("rust-docs", ["cargo", "test", "--locked", "--doc"])
    graphical = cases(args.profile)
    def run_simulations():
        steps = "1000000" if args.profile == "nightly" else "12000"
        for seed in (42, 7):
            if args.completed_simulations:
                directory = args.completed_simulations.resolve()
                entry = completed_simulation(PROJECT, directory, seed, int(steps))
                shutil.copytree(simulation_directory(directory, seed), root / f"simulation-{seed}", dirs_exist_ok=True)
                shutil.copyfile(simulation_log(directory, seed), root / f"simulation-{seed}.log")
                results.append({**entry, "name": f"simulation-{seed}", "reused_from": str(directory),
                                "source_hashes_verified": True})
                record()
                (root / f"{seed}.json").write_text(json.dumps(entry, indent=2) + "\n")
                print(f"Verified completed simulation-{seed}: identical sources and {steps} updates", flush=True)
                continue
            run(f"simulation-{seed}", ["cargo", "run", "--locked", "--example", "simulation_campaign", "--",
                "--seed", str(seed), "--steps", steps, "--artifacts", str(root / f"simulation-{seed}")], timeout=5400)
            entry = {**results[-1], "seed": seed, "steps": int(steps)}
            (root / f"{seed}.json").write_text(json.dumps(entry, indent=2) + "\n")

    if not args.completed_simulations:
        clean_app("before-simulation")
        run("build-simulation", ["cargo", "build", "--locked", "--example", "simulation_campaign"])
        run_simulations()
    clean_app("before-graphics")
    # Keep all variants of an example together (including write/read pairs),
    # so a full nightly run needs only one graphical executable at a time.
    groups = {}
    for case in graphical:
        groups.setdefault(case.example, []).append(case)
    for example, group in groups.items():
        run(f"build-{example}", ["cargo", "build", "--locked", "--example", example])
        for case in group:
            command = ["python3", "scripts/graphics_smoke.py", "--no-build", "--timeout", "240",
                       "--artifacts", str(root / (case.directory or case.name))]
            if case.fail_exports:
                command.append("--fail-exports")
            run(case.name, [*command, case.example, "--", *case.arguments], timeout=270)
        clean_app(example)
    run("build-render", ["cargo", "build", "--locked", "--example", "render_campaign"])
    timeout = 7200 if args.profile == "nightly" else 240
    run("render_campaign", ["python3", "scripts/graphics_smoke.py", "--no-build", "--timeout", str(timeout),
        "--artifacts", str(root / "render_campaign"), "render_campaign", "--",
        "36000" if args.profile == "nightly" else "1800"], timeout=timeout + 30)
    clean_app("render")
    if args.completed_simulations:
        run_simulations()
    print(f"Suite {args.profile} passed in {time.monotonic() - started:.1f}s; {root}", flush=True)


if __name__ == "__main__":
    def interrupted(_signum, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    main()
