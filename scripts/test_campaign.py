#!/usr/bin/env python3
"""The same bounded test suite locally and in CI; artifacts survive every failure."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time

from graphics_smoke import stop

PROJECT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("short", "nightly"), default="short")
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--skip-checks", action="store_true", help="Run campaigns with previously verified sources")
    args = parser.parse_args()
    root = (args.artifacts or Path(tempfile.mkdtemp(prefix="minimetro-suite-"))).resolve()
    root.mkdir(parents=True, exist_ok=True)
    print(f"Suite artifacts: {root}", flush=True)
    results = []
    started = time.monotonic()
    env = os.environ.copy()
    env["RUST_BACKTRACE"] = "1"
    env["MINIMETRO_DISABLE_AUDIO"] = "1"

    def run(name, command, timeout=1800):
        entry = {"name": name, "command": command}
        results.append(entry)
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
                (root / "suite.json").write_text(json.dumps({"profile": args.profile,
                    "seconds": time.monotonic() - started, "results": results}, indent=2) + "\n")

    if not args.skip_checks:
        run("format", ["cargo", "fmt", "--check"])
        run("architecture", ["python3", "scripts/check_architecture.py"])
        run("python", ["python3", "-B", "-m", "unittest", "discover", "-s", "scripts", "-p", "test_*.py"])
        run("clippy", ["cargo", "clippy", "--locked", "--all-targets", "--", "-D", "warnings"])
        run("rust-tests", ["cargo", "test", "--locked", "--", "--test-threads=2"])
    graphical = ["smoke", "render_campaign", "vehicle_drag_smoke", "weekly_smoke", "resume_smoke"]
    build = ["cargo", "build", "--locked", "--example", "simulation_campaign"]
    for example in graphical:
        build += ["--example", example]
    run("build-campaigns", build)
    steps = "1000000" if args.profile == "nightly" else "12000"
    for seed in (42, 7):
        run(f"simulation-{seed}", ["cargo", "run", "--locked", "--example", "simulation_campaign", "--",
            "--seed", str(seed), "--steps", steps, "--artifacts", str(root / f"simulation-{seed}")], timeout=5400)
    for example in graphical:
        arguments = ["--", "36000" if args.profile == "nightly" else "1800"] if example == "render_campaign" else []
        if example == "resume_smoke":
            for phase in ("write", "read"):
                run(f"resume-{phase}", ["python3", "scripts/graphics_smoke.py", "--no-build", "--artifacts",
                    str(root / "resume"), example, "--", phase], timeout=240)
        else:
            timeout = 7200 if args.profile == "nightly" and example == "render_campaign" else 240
            run(example, ["python3", "scripts/graphics_smoke.py", "--no-build", "--timeout", str(timeout),
                "--artifacts", str(root / example), example, *arguments], timeout=timeout + 30)
    print(f"Suite {args.profile} passed in {time.monotonic() - started:.1f}s; {root}", flush=True)


if __name__ == "__main__":
    def interrupted(_signum, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    main()
