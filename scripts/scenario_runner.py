"""Locate the workspace scenario binary, respecting Cargo's target directory."""

import json
import subprocess
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]


def scenario_runner(*, build=True):
    if build:
        subprocess.run(
            ["cargo", "build", "--locked", "--example", "runner"], cwd=PROJECT, check=True
        )
    metadata = subprocess.check_output(
        ["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"], cwd=PROJECT
    )
    return Path(json.loads(metadata)["target_directory"]) / "debug" / "examples" / "runner"
