#!/usr/bin/env python3
"""Run a graphical example on private X11 + CPU Vulkan with isolated artifacts."""
import argparse
import hashlib
import json
import math
import os
import re
from pathlib import Path
import select
import shutil
import shlex
import signal
import subprocess
import tempfile
import time


def stop(process, group=False):
    """Reap the child and terminate its descendants, including after a timeout."""
    if not group and process.poll() is not None:
        return
    try:
        if group:
            os.killpg(process.pid, signal.SIGTERM)
        else:
            process.terminate()
    except ProcessLookupError:
        process.wait()
        return
    try:
        process.wait(timeout=5.)
        if group:
            # The parent may exit before a descendant. Never leave that group alive.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    except subprocess.TimeoutExpired:
        if group:
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
        process.wait()


def isolated_environment(artifacts, driver, seed):
    env = os.environ.copy()
    for key in ("WAYLAND_DISPLAY", "WAYLAND_SOCKET", "DISPLAY", "VK_ICD_FILENAMES",
                "VK_ADD_DRIVER_FILES", "DRI_PRIME", "XAUTHORITY"):
        env.pop(key, None)
    runtime = artifacts / "runtime"
    runtime.mkdir(mode=0o700, exist_ok=True)
    runtime.chmod(0o700)
    env.update({
        "MINIMETRO_CONFIG_DIR": str(artifacts / "config"),
        "MINIMETRO_PHOTO_DIR": str(artifacts / "photos"),
        "MINIMETRO_ARTIFACT_DIR": str(artifacts),
        "MINIMETRO_DISABLE_AUDIO": "1",
        "MINIMETRO_SEED": str(seed),
        "XDG_CONFIG_HOME": str(artifacts / "xdg-config"),
        "XDG_CACHE_HOME": str(artifacts / "cache"),
        "XDG_DATA_HOME": str(artifacts / "data"),
        "XDG_RUNTIME_DIR": str(runtime),
        "TMPDIR": str(artifacts / "tmp"),
        "VK_DRIVER_FILES": str(driver),
        "WGPU_BACKEND": "vulkan",
        "WINIT_UNIX_BACKEND": "x11",
        "WINIT_X11_SCALE_FACTOR": "1",
        "LP_NUM_THREADS": "2",
        "RUST_BACKTRACE": "1",
    })
    (artifacts / "tmp").mkdir(exist_ok=True)
    return env


def render_failures(output):
    """Fail even a clean exit when the map shader/assets did not render."""
    return [line for line in output.splitlines() if "B0004" in line
            or ("ERROR" in line and re.search(r"bevy_(asset|render|shader)|wgpu", line))
            or "panicked at" in line or "Shader processing error" in line]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xvfb", default=os.environ.get("MINIMETRO_XVFB", "Xvfb"))
    parser.add_argument("--artifacts", type=Path, help="Output directory; reuse for resume write/read")
    parser.add_argument("--software-renderer", action="store_true", help="Compatibility flag; lavapipe is always used")
    parser.add_argument("--timeout", type=float, default=150., help="Execution timeout, excluding compilation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-build", action="store_true", help="Use an already compiled debug example")
    parser.add_argument("--fail-exports", action="store_true", help="Make the isolated photo path a regular file to test write errors")
    parser.add_argument("example", nargs="?", default="smoke")
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    executable = shutil.which(args.xvfb)
    if executable is None:
        parser.error("Xvfb is required; install it or pass --xvfb /path/to/Xvfb")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive and finite")
    if not 0 <= args.seed < 2**64:
        parser.error("--seed must be a u64")
    project = Path(__file__).resolve().parents[1]
    if Path(args.example).name != args.example or not (project / "examples" / (args.example + ".rs")).is_file():
        parser.error(f"Unknown example: {args.example}")
    drivers = sorted(Path("/usr/share/vulkan/icd.d").glob("lvp_icd*.json"))
    if not drivers:
        parser.error("Mesa lavapipe was not found; install mesa-vulkan-drivers")
    artifacts = (args.artifacts or Path(tempfile.mkdtemp(prefix="minimetro-graphics-"))).resolve()
    artifacts.mkdir(parents=True, exist_ok=True)
    logs = artifacts / "runs" / str(time.time_ns())
    logs.mkdir(parents=True)
    env = isolated_environment(artifacts, drivers[0], args.seed)
    if args.fail_exports:
        blocked = artifacts / "blocked-export"
        blocked.write_text("This regular file deliberately prevents creating an export directory.\n")
        env["MINIMETRO_PHOTO_DIR"] = str(blocked)
    arguments = args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments
    metadata = json.loads(subprocess.check_output(["cargo", "metadata", "--no-deps", "--format-version", "1", "--locked"], cwd=project))
    binary = Path(metadata["target_directory"]) / "debug" / "examples" / "runner"
    if not args.no_build:
        subprocess.run(["cargo", "build", "--locked", "--example", "runner"], cwd=project, check=True)
    manifest = {"example": args.example, "arguments": arguments, "seed": args.seed,
                "timeout": args.timeout, "driver": str(drivers[0]),
                "driver_sha256": hashlib.sha256(drivers[0].read_bytes()).hexdigest(),
                "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
                "git": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=project, text=True).strip(),
                "resolution": "1280x800", "scale": 1, "audio": False,
                "fail_exports": args.fail_exports}
    sources = [project / "Cargo.lock", project / "Cargo.toml", project / "rust-toolchain.toml",
               project / "examples" / (args.example + ".rs")]
    sources += sorted((project / "src").rglob("*.rs"))
    sources += sorted((project / "src").rglob("*.wesl"))
    sources += sorted((project / "crates").rglob("*.rs"))
    sources += sorted((project / "crates").rglob("Cargo.toml"))
    sources += sorted(path for path in (project / "assets").rglob("*") if path.is_file())
    sources += sorted((project / "examples/support").glob("*.rs"))
    digest = hashlib.sha256()
    for source in sources:
        digest.update(str(source.relative_to(project)).encode() + b"\0" + source.read_bytes())
    manifest["source_sha256"] = digest.hexdigest()
    manifest["git_dirty"] = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=project))
    (logs / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")
    replay = ["python3", "scripts/graphics_smoke.py", "--seed", str(args.seed),
              "--timeout", str(args.timeout)]
    if args.fail_exports:
        replay.append("--fail-exports")
    replay += [args.example, "--", *arguments]
    (logs / "reproduce.json").write_text(json.dumps(replay, indent=2) + "\n")
    (logs / "reproduce.sh").write_text(shlex.join(replay) + "\n")
    print(f"Artifacts: {artifacts}", flush=True)
    with (logs / "xvfb.log").open("w") as display_log, (logs / "game.log").open("w") as game_log:
        server = subprocess.Popen(
            [executable, "-displayfd", "1", "-screen", "0", "1280x800x24", "-dpi", "96", "-nolisten", "tcp", "-noreset"],
            stdout=subprocess.PIPE, stderr=display_log, text=True,
        )
        started = time.monotonic()
        try:
            if not select.select([server.stdout], [], [], 10.)[0]:
                raise RuntimeError(f"Xvfb startup timed out; see {logs / 'xvfb.log'}")
            display = server.stdout.readline().strip()
            if not display.isdigit():
                raise RuntimeError(f"Xvfb did not start; see {logs / 'xvfb.log'}")
            env["DISPLAY"] = ":" + display
            game = subprocess.Popen([str(binary), args.example, *arguments], cwd=project, env=env,
                                    stdout=game_log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                result = game.wait(timeout=args.timeout)
                manifest["exit_code"] = result
                if result:
                    raise subprocess.CalledProcessError(result, game.args)
                game_log.flush()
                diagnostics = render_failures((logs / "game.log").read_text(errors="replace"))
                manifest["render_failures"] = diagnostics
                if diagnostics:
                    raise RuntimeError("Render diagnostics failed: " + "\n".join(diagnostics[:8]))
            finally:
                stop(game, group=True)
        except BaseException as error:
            manifest["error"] = str(error)
            game_log.flush()
            output = (logs / "game.log").read_text(errors="replace")
            excerpt = output if len(output) <= 12000 else output[:4000] + "\n…\n" + output[-8000:]
            print(excerpt, flush=True)
            raise
        finally:
            stop(server)
            server.stdout.close()
            manifest["wall_seconds"] = time.monotonic() - started
            (logs / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Verified {args.example}; log: {logs / 'game.log'}", flush=True)


if __name__ == "__main__":
    def interrupted(_signum, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    main()
