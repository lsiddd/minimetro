#!/usr/bin/env python3
"""Reject desktop dependencies in the standalone simulation binding."""
from pathlib import Path
import subprocess


def main():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        ["cargo", "tree", "--locked", "-p", "minimetro-native", "-e", "normal", "--prefix", "none"],
        cwd=root, text=True, capture_output=True, check=True,
    )
    packages = {line.split()[0] for line in result.stdout.splitlines() if line.strip()}
    forbidden = packages & {"mini-metro", "bevy_render", "bevy_window", "bevy_winit", "bevy_audio",
                            "rodio", "wgpu", "alsa"}
    if forbidden:
        raise SystemExit(f"Native binding contains desktop dependencies: {sorted(forbidden)}")
    print("Native dependency graph contains no desktop rendering, window or audio crates")


if __name__ == "__main__":
    main()
