"""Reproducibility and input protection for the frozen collection benchmark."""
from contextlib import redirect_stderr
from copy import deepcopy
import io
import os
from pathlib import Path
import tempfile
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from benchmark_collection import collection_seeds, parse_args, trajectory_sha256
from minimetro_agent.contracts import Decision, plan


class BenchmarkCollectionTests(unittest.TestCase):
    def test_seed_stream_matches_the_first_train_batch(self):
        seeds = collection_seeds(71, 3)
        self.assertEqual([(row["environment"], row["policy"]) for row in seeds],
                         [(1168664313115876905, 2024295645),
                          (3509431073200563925, 2265762046),
                          (2927318717162313681, 2776352285)])
        self.assertEqual([row["exploration"] for row in seeds], [.05, .04995, .04990005])

    def test_output_cannot_overwrite_checkpoint_through_any_alias(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "best.pt"
            checkpoint.write_bytes(b"original checkpoint")
            symbolic = Path(directory) / "symbolic.pt"
            symbolic.symlink_to(checkpoint)
            linked = Path(directory) / "linked.pt"
            os.link(checkpoint, linked)
            for output in (checkpoint, symbolic, linked):
                with self.subTest(output=output), redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as caught:
                        parse_args(["--checkpoint", str(checkpoint), "--output", str(output)])
                    self.assertEqual(caught.exception.code, 2)
            self.assertEqual(checkpoint.read_bytes(), b"original checkpoint")

    def test_signature_tracks_behavior_without_timing_metadata(self):
        traces = [[{"observation": {"tick": 60}, "decision": Decision(plan(), {"latency": 1}),
                    "outcomes": {"accepted": True}, "executed_ticks": 60}]]
        signature = trajectory_sha256(traces)
        changed = deepcopy(traces)
        changed[0][0]["decision"].diagnostics["latency"] = 100
        self.assertEqual(signature, trajectory_sha256(changed))
        changed[0][0]["outcomes"]["accepted"] = False
        self.assertNotEqual(signature, trajectory_sha256(changed))


if __name__ == "__main__":
    unittest.main()
