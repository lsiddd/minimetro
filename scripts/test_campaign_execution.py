"""Exercise campaign orchestration without compiling or launching graphical apps."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import test_campaign
from graphical_cases import cases


class CampaignExecutionTests(unittest.TestCase):
    def execute(self, root, profile, bounded, fail_example=None):
        commands = []

        def start(command, **_kwargs):
            commands.append(command)
            failed = command == ["cargo", "build", "--locked", "--example", fail_example]
            return SimpleNamespace(wait=lambda **_: 101 if failed else 0)

        arguments = ["test_campaign.py", "--profile", profile, "--artifacts", str(root)]
        if bounded:
            arguments.append("--bounded-builds")
        with (patch("sys.argv", arguments),
              patch.object(test_campaign.subprocess, "Popen", side_effect=start),
              patch.object(test_campaign, "stop"),
              patch.object(test_campaign, "simulation_sources", return_value={}),
              redirect_stdout(io.StringIO())):
            if fail_example:
                with self.assertRaises(subprocess.CalledProcessError):
                    test_campaign.main()
            else:
                test_campaign.main()
        return commands, json.loads((root / "suite.json").read_text())

    def test_profiles_preserve_every_scenario_with_explicit_tests_and_bounded_builds(self):
        for profile in ("short", "nightly"):
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as temporary:
                commands, report = self.execute(Path(temporary), profile, True)
                self.assertIn(["cargo", "test", "--locked", "--tests", "--", "--test-threads=2"], commands)
                self.assertIn(["cargo", "test", "--locked", "--doc"], commands)
                builds = [command for command in commands if command[:2] == ["cargo", "build"]]
                self.assertTrue(all(command.count("--example") == 1 for command in builds))
                expected = {case.example for case in cases(profile)} | {"simulation_campaign", "render_campaign"}
                self.assertEqual({command[-1] for command in builds}, expected)
                self.assertEqual(len(builds), len(expected))
                # Every graphical process must use the currently retained binary;
                # cleaning invalidates it until the next explicit build.
                retained = None
                graphical = []
                for command in commands:
                    if command[:2] == ["cargo", "clean"]:
                        retained = None
                    elif command[:2] == ["cargo", "build"]:
                        self.assertIsNone(retained)
                        retained = command[-1]
                    elif command[:2] == ["python3", "scripts/graphics_smoke.py"]:
                        self.assertEqual(command[command.index("--") - 1], retained)
                        graphical.append(command)
                self.assertEqual(len(graphical), len(cases(profile)) + 1)
                self.assertTrue(report["bounded_builds"])
                for result in report["results"]:
                    self.assertTrue(result["success"])
                    self.assertGreater(result["disk_before"]["free"], 0)
                    self.assertGreater(result["disk_after"]["free"], 0)
                names = [result["name"] for result in report["results"]]
                self.assertLess(names.index("resume-write"), names.index("resume-read"))
                if profile == "nightly":
                    self.assertLess(names.index("preferences-write"), names.index("preferences-read"))

    def test_failed_build_preserves_failure_resources_and_stops_the_plan(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            commands, report = self.execute(root, "short", False, fail_example="vehicle_drag_smoke")
            self.assertFalse(report["bounded_builds"])
            self.assertFalse(any(command[:2] == ["cargo", "clean"] for command in commands))
            failed = report["results"][-1]
            self.assertEqual(failed["name"], "build-vehicle_drag_smoke")
            self.assertFalse(failed["success"])
            self.assertIn("101", failed["error"])
            self.assertGreater(failed["disk_after"]["free"], 0)
            self.assertTrue((root / "build-vehicle_drag_smoke.log").is_file())
            self.assertNotIn("render_campaign", [result["name"] for result in report["results"]])
