"""Check the clock and PCM boundaries used by the virtual-sink capture."""

import tempfile
import unittest
from array import array
from pathlib import Path
from unittest.mock import Mock, patch

from audio_capture_smoke import (
    CHANNELS,
    FRAME_BYTES,
    RATE,
    capture_origin,
    phase_rms,
    playback_delay,
)


class AudioCaptureTests(unittest.TestCase):
    def test_first_frames_anchor_the_clock_after_recorder_startup(self):
        with tempfile.TemporaryDirectory() as root:
            raw = Path(root) / "capture.pcm"
            raw.touch()
            first_batch = bytes(FRAME_BYTES * RATE // 4)
            recorder = Mock()
            recorder.poll.return_value = None
            with (
                patch(
                    "audio_capture_smoke.time.sleep",
                    side_effect=lambda _: raw.write_bytes(first_batch),
                ),
                patch("audio_capture_smoke.time.time", return_value=12.25),
            ):
                self.assertEqual(capture_origin(raw, recorder), 12.0)
            self.assertEqual(recorder.poll.call_count, 2)

    def test_stalled_monitor_fails_before_launching_the_scenario(self):
        with tempfile.TemporaryDirectory() as root:
            raw = Path(root) / "capture.pcm"
            raw.touch()
            recorder = Mock()
            recorder.poll.return_value = None
            with self.assertRaisesRegex(TimeoutError, "No PCM frames"):
                capture_origin(raw, recorder, timeout=0)

    def test_truncated_silence_cannot_pass_as_a_complete_muted_phase(self):
        samples = array("h", [0]) * (RATE * CHANNELS // 2)
        with self.assertRaisesRegex(AssertionError, "Incomplete capture interval muted to unmute"):
            phase_rms(samples, {"muted": 0.0, "unmute": 1.0}, "muted", "unmute")

    def test_first_cue_aligns_all_phases_and_a_later_leak_is_still_audible(self):
        second = RATE * CHANNELS
        phases = {"playing": 0.25, "muted": 1.25, "unmute": 2.25}
        samples = array("h", [0]) * (3 * second)
        with self.assertRaisesRegex(AssertionError, "No first cue"):
            playback_delay(samples, phases)
        # The fixture's playback queue delays every phase by a quarter second.
        samples[second // 2 : 3 * second // 2] = array("h", [2000]) * second
        delay = playback_delay(samples, phases)
        self.assertEqual(delay, 0.25)
        audible = {label: stamp + delay for label, stamp in phases.items()}
        self.assertGreater(phase_rms(samples, audible, "playing", "muted"), 0.0001)
        self.assertEqual(phase_rms(samples, audible, "muted", "unmute"), 0)
        samples[2 * second : 2 * second + 2] = array("h", [2000, 2000])
        self.assertGreater(phase_rms(samples, audible, "muted", "unmute"), 0.00001)


if __name__ == "__main__":
    unittest.main()
