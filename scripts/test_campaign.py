#!/usr/bin/env python3
"""Run seeded simulation and graphical scenarios on Linux."""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from graphical_cases import cases

PROJECT = Path(__file__).resolve().parents[1]


def run_campaign(profile, output):
    environment = dict(os.environ, MINIMETRO_DISABLE_AUDIO="1")

    def run(command):
        subprocess.run(command, cwd=PROJECT, env=environment, check=True)

    run(["cargo", "build", "--locked", "--example", "runner"])
    nightly = profile == "nightly"
    for seed in (42, 7):
        run(
            [
                "cargo",
                "run",
                "--locked",
                "--example",
                "runner",
                "--",
                "simulation_campaign",
                "--seed",
                str(seed),
                "--steps",
                "1000000" if nightly else "12000",
                "--artifacts",
                str(output / f"simulation-{seed}"),
            ]
        )

    graphics = [sys.executable, "scripts/graphics_smoke.py", "--no-build"]
    for case in cases(profile):
        command = [
            *graphics,
            "--timeout",
            "240",
            "--artifacts",
            str(output / (case.directory or case.name)),
        ]
        if case.fail_exports:
            command.append("--fail-exports")
        run([*command, case.example, "--", *case.arguments])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("short", "nightly"), default="short")
    parser.add_argument("--artifacts", type=Path, help="Keep scenario output in this directory")
    args = parser.parse_args()
    if args.artifacts:
        run_campaign(args.profile, args.artifacts.resolve())
    else:
        with tempfile.TemporaryDirectory(prefix="minimetro-suite-") as temporary:
            run_campaign(args.profile, Path(temporary))


if __name__ == "__main__":
    main()
