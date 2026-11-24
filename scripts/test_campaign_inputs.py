"""Check scenario coverage and save/load pairing."""
from pathlib import Path
import unittest

from graphical_cases import cases


class CampaignInputsTests(unittest.TestCase):
    def test_nightly_covers_every_smoke_scenario_and_export_failure_variant(self):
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
