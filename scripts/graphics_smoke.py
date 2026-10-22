#!/usr/bin/env python3
"""Run a graphical example on a private X11 display, without desktop windows."""
import argparse
import math
import os
from pathlib import Path
import select
import shutil
import signal
import subprocess
import tempfile


def stop(process, group=False):
    """Stop a display, or the complete cargo/game process group on interruption."""
    if process.poll() is not None:
        return
    try:
        if group:
            os.killpg(process.pid, signal.SIGTERM)
        else:
            process.terminate()
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=5.)
    except subprocess.TimeoutExpired:
        if group:
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
        process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xvfb", default=os.environ.get("MINIMETRO_XVFB", "Xvfb"))
    parser.add_argument("--artifacts", type=Path, help="Reuse this directory for resume write/read")
    parser.add_argument("--software-renderer", action="store_true", help="Use Mesa lavapipe")
    parser.add_argument("--timeout", type=float, default=150., help="Example timeout in seconds")
    parser.add_argument("example", nargs="?", default="smoke")
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    executable = shutil.which(args.xvfb)
    if executable is None:
        parser.error("Xvfb is required; install it or pass --xvfb /path/to/Xvfb")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive")
    project = Path(__file__).resolve().parents[1]
    if not (project / "examples" / (args.example + ".rs")).is_file():
        parser.error(f"Unknown example: {args.example}")
    env = os.environ.copy()
    if args.software_renderer:
        drivers = sorted(Path("/usr/share/vulkan/icd.d").glob("lvp_icd*.json"))
        if not drivers:
            parser.error("Mesa lavapipe was not found")
        env["VK_DRIVER_FILES"] = str(drivers[0])
    artifacts = (args.artifacts or Path(tempfile.mkdtemp(prefix="minimetro-graphics-"))).resolve()
    artifacts.mkdir(parents=True, exist_ok=True)
    env["MINIMETRO_CONFIG_DIR"] = str(artifacts / "config")
    env["MINIMETRO_PHOTO_DIR"] = str(artifacts / "photos")
    env.pop("WAYLAND_DISPLAY", None)
    env.pop("WAYLAND_SOCKET", None)
    arguments = args.arguments
    if arguments[:1] == ["--"]:
        arguments = arguments[1:]
    # Compile before starting the display so slow builds do not occupy its lifetime.
    subprocess.run(["cargo", "build", "--example", args.example], cwd=project, check=True)
    with (artifacts / "xvfb.log").open("w") as log:
        server = subprocess.Popen(
            [executable, "-displayfd", "1", "-screen", "0", "1280x800x24", "-nolisten", "tcp", "-noreset"],
            stdout=subprocess.PIPE, stderr=log, text=True,
        )
        try:
            if not select.select([server.stdout], [], [], 10.)[0]:
                raise RuntimeError(f"Xvfb startup timed out; see {artifacts / 'xvfb.log'}")
            display = server.stdout.readline().strip()
            if not display.isdigit():
                raise RuntimeError(f"Xvfb did not start; see {artifacts / 'xvfb.log'}")
            env["DISPLAY"] = ":" + display
            print(f"Private display {env['DISPLAY']}; artifacts: {artifacts}", flush=True)
            game = subprocess.Popen(
                ["cargo", "run", "--example", args.example, "--", *arguments],
                cwd=project, env=env, start_new_session=True,
            )
            try:
                result = game.wait(timeout=args.timeout)
                if result:
                    raise subprocess.CalledProcessError(result, game.args)
            finally:
                stop(game, group=True)
        finally:
            stop(server)
            server.stdout.close()


if __name__ == "__main__":
    main()
