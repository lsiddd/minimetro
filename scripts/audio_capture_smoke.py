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
CHANNELS = 2
FRAME_BYTES = 2 * CHANNELS


def run(*args):
    return subprocess.check_output(args, text=True).strip()


def capture_origin(raw, recorder, timeout=10):
    # A new virtual sink can take seconds to deliver its first PCM. The scenario
    # prints Unix timestamps, so anchor that clock to frames actually recorded.
    deadline = time.monotonic() + timeout
    while True:
        if recorder.poll() is not None:
            raise RuntimeError(f"parec exited before recording (status {recorder.returncode})")
        frames = raw.stat().st_size // FRAME_BYTES
        if frames:
            return time.time() - frames / RATE
        if time.monotonic() >= deadline:
            raise TimeoutError("No PCM frames arrived from the virtual sink")
        time.sleep(0.005)


def playback_delay(samples, phases):
    # The scenario submits its first cue at "playing". Measure the output queue
    # once from that cue, independently of either interval required to be silent.
    start = phases["playing"]
    first = max(0, math.ceil(start * RATE)) * CHANNELS
    limit = int((start + phases["muted"]) / 2 * RATE) * CHANNELS
    for index in range(first, min(limit, len(samples))):
        if abs(samples[index]) > 32768 * 0.0001:
            return index // CHANNELS / RATE - start
    raise AssertionError("No first cue in the first half of the playing phase")


def phase_rms(samples, phases, start, end):
    a = int((phases[start] + 0.12) * RATE) * CHANNELS
    b = int((phases[end] - 0.06) * RATE) * CHANNELS
    if not 0 <= a < b <= len(samples):
        raise AssertionError(
            f"Incomplete capture interval {start} to {end}: "
            f"need samples [{a}, {b}), recorded {len(samples)}"
        )
    return math.sqrt(sum((value / 32768) ** 2 for value in samples[a:b]) / (b - a))


def main():
    binary = scenario_runner()
    name = f"mini_metro_audio_test_{os.getpid()}"
    module = run(
        "pactl",
        "load-module",
        "module-null-sink",
        f"sink_name={name}",
        f"rate={RATE}",
        f"channels={CHANNELS}",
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
                recorder = subprocess.Popen(
                    [
                        "parec",
                        f"--device={name}.monitor",
                        "--format=s16le",
                        f"--rate={RATE}",
                        f"--channels={CHANNELS}",
                        "--latency-msec=10",
                    ],
                    stdout=recording,
                    stderr=None,
                )
                started = capture_origin(raw, recorder)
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
            pcm = pcm[: len(pcm) // FRAME_BYTES * FRAME_BYTES]
            samples = array.array("h")
            samples.frombytes(pcm)
            if os.sys.byteorder != "little":
                samples.byteswap()
            phases = {}
            for line in result.stdout.splitlines():
                if line.startswith("AUDIO_PHASE "):
                    _, label, stamp = line.split()
                    phases[label] = float(stamp) - started

            delay = playback_delay(samples, phases)
            phases = {label: offset + delay for label, offset in phases.items()}
            levels = {
                "playing": phase_rms(samples, phases, "playing", "muted"),
                "muted": phase_rms(samples, phases, "muted", "unmute"),
                "unmuted": phase_rms(samples, phases, "unmute", "paused"),
                "paused": phase_rms(samples, phases, "paused", "resumed"),
            }
            assert levels["playing"] > 0.0001, levels
            assert levels["unmuted"] > 0.0001, levels
            assert levels["muted"] < 0.00001, levels
            assert levels["paused"] < 0.00001, levels
            assert max(map(abs, samples)) < 32760, "Clipping in recorded output"
            print(json.dumps({"playback_delay_seconds": delay, "rms": levels}, indent=2))
    finally:
        if recorder is not None:
            recorder.kill()
            recorder.wait()
        subprocess.run(["pactl", "unload-module", module], check=True)


if __name__ == "__main__":
    main()
