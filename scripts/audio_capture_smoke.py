#!/usr/bin/env python3
"""Linux/PipeWire audio QA using a private virtual sink, never a microphone.

Requires pactl, parec, and the ALSA PulseAudio plugin.
The temporary sink/config affect only the child game process and are removed
on exit. No default device or user volume is changed.
"""

import array
import json
import math
import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path

from scenario_runner import PROJECT, scenario_runner

RATE = 48000


def run(*args):
    return subprocess.check_output(args, text=True).strip()


def main():
    binary = scenario_runner()
    name = f"mini_metro_audio_test_{os.getpid()}"
    module = run(
        "pactl", "load-module", "module-null-sink", f"sink_name={name}", "rate=48000", "channels=2"
    )
    recorder = None
    try:
        with tempfile.TemporaryDirectory(prefix="mini-metro-audio-") as directory:
            config = Path(directory) / "asound.conf"
            config.write_text(
                "</usr/share/alsa/alsa.conf>\npcm.!default { type pulse }\nctl.!default { type pulse }\n"
            )
            env = dict(
                os.environ,
                ALSA_CONFIG_PATH=str(config),
                PULSE_SINK=name,
                PIPEWIRE_NODE=name,
                MINIMETRO_SEED="42",
                MINIMETRO_CONFIG_DIR=directory,
            )
            env.pop("MINIMETRO_DISABLE_AUDIO", None)
            raw = Path(directory) / "capture.pcm"
            with raw.open("wb") as recording:
                started = time.time()
                recorder = subprocess.Popen(
                    [
                        "parec",
                        f"--device={name}.monitor",
                        "--format=s16le",
                        "--rate=48000",
                        "--channels=2",
                        "--latency-msec=10",
                    ],
                    stdout=recording,
                    stderr=None,
                )
                result = subprocess.run(
                    [binary, "audio_playback"],
                    cwd=PROJECT,
                    env=env,
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    timeout=90,
                )
                print(result.stdout)
                recorder.send_signal(signal.SIGINT)
                recorder.wait(timeout=5)
                recorder = None
            result.check_returncode()
            pcm = raw.read_bytes()
            pcm = pcm[: len(pcm) // 4 * 4]
            samples = array.array("h")
            samples.frombytes(pcm)
            if os.sys.byteorder != "little":
                samples.byteswap()
            phases = {}
            for line in result.stdout.splitlines():
                if line.startswith("AUDIO_PHASE "):
                    _, label, stamp = line.split()
                    phases[label] = float(stamp) - started

            def rms(start, end):
                a = max(0, int((phases[start] + 0.12) * RATE * 2))
                b = min(len(samples), int((phases[end] - 0.06) * RATE * 2))
                assert b > a, f"Missing capture interval: {start} to {end}"
                return math.sqrt(sum((value / 32768) ** 2 for value in samples[a:b]) / (b - a))

            levels = {
                "playing": rms("playing", "muted"),
                "muted": rms("muted", "unmute"),
                "unmuted": rms("unmute", "paused"),
                "paused": rms("paused", "resumed"),
            }
            assert levels["playing"] > 0.0001, levels
            assert levels["unmuted"] > 0.0001, levels
            assert levels["muted"] < 0.00001, levels
            assert levels["paused"] < 0.00001, levels
            assert max(map(abs, samples)) < 32760, "Clipping in recorded output"
            print(json.dumps({"rms": levels}, indent=2))
    finally:
        if recorder is not None:
            recorder.kill()
            recorder.wait()
        subprocess.run(["pactl", "unload-module", module], check=True)


if __name__ == "__main__":
    main()
