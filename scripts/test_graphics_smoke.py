"""Test isolation and actual timeout cleanup without a display or a GPU."""
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from graphics_smoke import isolated_environment, render_failures, stop


class GraphicsHostTests(unittest.TestCase):
    def test_a_successful_process_does_not_hide_missing_map_assets_or_hierarchy(self):
        output = "INFO Ready\nERROR bevy_asset::server: Path not found: backdrop.wesl\nWARN warning[B0004]: parent lacks Visibility"
        self.assertEqual(len(render_failures(output)), 2)
        self.assertEqual(render_failures("INFO Capture saved\nWARN Mesh contains no vertices"), [])

    def test_isolation_overrides_host_paths_devices_and_scale(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {
            "WAYLAND_DISPLAY": "host", "DISPLAY": ":0", "VK_ICD_FILENAMES": "physical",
            "XAUTHORITY": "secret", "MINIMETRO_CONFIG_DIR": "user-save",
        }):
            directory = Path(root)
            env = isolated_environment(directory, Path("/lavapipe.json"), 7)
            self.assertNotIn("DISPLAY", env)
            self.assertNotIn("WAYLAND_DISPLAY", env)
            self.assertNotIn("VK_ICD_FILENAMES", env)
            self.assertNotIn("XAUTHORITY", env)
            self.assertEqual(env["MINIMETRO_DISABLE_AUDIO"], "1")
            self.assertEqual(env["VK_DRIVER_FILES"], "/lavapipe.json")
            self.assertEqual(env["MINIMETRO_CONFIG_DIR"], str(directory / "config"))
            self.assertEqual(env["MINIMETRO_SEED"], "7")
            self.assertEqual((directory / "runtime").stat().st_mode & 0o777, 0o700)

    def test_timeout_cleanup_reaps_process_group(self):
        process = subprocess.Popen(["python3", "-c", "import time; time.sleep(60)"], start_new_session=True)
        try:
            stop(process, group=True)
            self.assertIsNotNone(process.poll())
            with self.assertRaises(ProcessLookupError):
                os.killpg(process.pid, signal.SIGCONT)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()


if __name__ == "__main__":
    unittest.main()
