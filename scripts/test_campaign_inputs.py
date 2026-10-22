"""Protect complete nightly coverage and reject stale/partial simulation results."""
import json
from pathlib import Path
import tempfile
import unittest

from campaign_sources import completed_simulation, simulation_sources
from graphical_cases import cases


class CampaignInputsTests(unittest.TestCase):
    def test_nightly_covers_every_legacy_example_and_export_failure_variant(self):
        project = Path(__file__).resolve().parents[1]
        expected = {path.stem for path in (project / "examples").glob("*smoke.rs")}
        matrix = cases("nightly")
        self.assertEqual(expected, {case.example for case in matrix})
        self.assertEqual(len(matrix), len({case.name for case in matrix}))
        for case in matrix:
            self.assertEqual("--expect-failure" in case.arguments, case.fail_exports)
        for example in ("resume_smoke", "preferences_smoke"):
            pair = [case for case in matrix if case.example == example]
            self.assertEqual([case.arguments for case in pair], [("write",), ("read",)])
            self.assertEqual(pair[0].directory, pair[1].directory)

    def test_completed_campaign_rejects_changed_sources_and_incomplete_reports(self):
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary) / "project"
            for name in ("Cargo.lock", "Cargo.toml", "rust-toolchain.toml",
                         "tests/support/campaign.rs", "examples/simulation_campaign.rs", "src/main.rs"):
                path = project / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("original\n")
            directory = Path(temporary) / "completed"
            (directory / "42").mkdir(parents=True)
            (directory / "sources.json").write_text(json.dumps(simulation_sources(project)))
            metadata = {"seed": 42, "steps": 1000, "success": True}
            (directory / "42.json").write_text(json.dumps(metadata))
            report = directory / "42/report.ron"
            report.write_text("(\n    seed: 42,\n    updates: 1000,\n)\n")
            self.assertEqual(completed_simulation(project, directory, 42, 1000), metadata)
            (project / "src/main.rs").write_text("changed\n")
            with self.assertRaisesRegex(ValueError, "different sources.*src/main.rs"):
                completed_simulation(project, directory, 42, 1000)
            (project / "src/main.rs").write_text("original\n")
            report.write_text("(\n    seed: 42,\n    updates: 999,\n)\n")
            with self.assertRaisesRegex(ValueError, "Incomplete report"):
                completed_simulation(project, directory, 42, 1000)
            metadata["success"] = False
            (directory / "42.json").write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, "No successful"):
                completed_simulation(project, directory, 42, 1000)
