#!/usr/bin/env python3
"""Run the seeded graphical harness natively with private saves and evidence."""
import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

from campaign_sources import simulation_sources
from graphics_smoke import render_failures, stop


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=150.)
    parser.add_argument("--no-build", action="store_true")
    parser.add_argument("--offscreen", action="store_true", help="render to images without Winit or native windows (visual_fidelity only)")
    parser.add_argument("example")
    args = parser.parse_args()
    if args.offscreen and args.example != "visual_fidelity":
        parser.error("offscreen mode is supported only by visual_fidelity")
    if not 0 <= args.seed < 2**64 or not 0 < args.timeout <= 3600:
        parser.error("seed must be u64 and timeout must be in (0,3600]")
    project = Path(__file__).resolve().parents[1]
    output = args.artifacts.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if not args.no_build:
        subprocess.run(["cargo", "build", "--locked", "--example", "runner"], cwd=project, check=True)
    metadata = json.loads(subprocess.check_output(["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"], cwd=project))
    binary = Path(metadata["target_directory"]) / "debug/examples/runner"
    environment = os.environ.copy()
    environment.update(MINIMETRO_SEED=str(args.seed), MINIMETRO_ARTIFACT_DIR=str(output),
                       MINIMETRO_CONFIG_DIR=str(output / "config"),
                       MINIMETRO_PHOTO_DIR=str(output / "photos"), MINIMETRO_DISABLE_AUDIO="1")
    environment["MINIMETRO_OFFSCREEN"] = "1" if args.offscreen else "0"
    manifest = {"case": args.example, "seed": args.seed, "rules_version": 2,
                "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
                "sources": simulation_sources(project), "timeout_seconds": args.timeout,
                "backend": "offscreen" if args.offscreen else "native", "started_ns": time.time_ns()}
    manifest["harness_sources"] = {
        str(path.relative_to(project)): hashlib.sha256(path.read_bytes()).hexdigest()
        for directory in ("examples", "assets")
        for path in sorted((project / directory).rglob("*")) if path.is_file()
    }
    manifest["harness_sources"].update({
        str(path.relative_to(project)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted((project / "src").rglob("*.wesl"))
    })
    started = time.monotonic()
    success = False
    with (output / "game.log").open("w") as log:
        process = subprocess.Popen([str(binary), args.example], cwd=project, env=environment,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=args.timeout)
            manifest["exit_code"] = code
            success = code == 0
        except subprocess.TimeoutExpired:
            manifest["error"] = "scenario_timeout"
        finally:
            stop(process, group=True)
    log_text = (output / "game.log").read_text(errors="replace")
    manifest["hierarchy_warning"] = "B0004" in log_text
    manifest["render_failures"] = render_failures(log_text)
    success = success and not manifest["render_failures"]
    manifest.update(success=success, wall_seconds=time.monotonic()-started)
    (output / "run.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(json.dumps({"artifacts":str(output), "success":success,
                      "wall_seconds":manifest["wall_seconds"]}))
    raise SystemExit(0 if success else 1)


if __name__ == "__main__":
    main()
