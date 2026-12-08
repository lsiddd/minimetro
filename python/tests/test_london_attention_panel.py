import importlib.util
import json
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "local_london_benchmark", ROOT / "scripts/score_london.py"
)
VERIFY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(VERIFY)
SOURCE = ROOT / "docs/experiments/london-attention-cert-v6/g008-65"
WEIGHTS = ROOT / "models/london-attention-g008-65-v6.pt"


def test_32_games_are_scored_by_their_mean_and_checkpoint_digest(tmp_path):
    r = VERIFY.attention_panel(SOURCE, WEIGHTS)
    assert r["n"] == 32 and r["mean"] == 901.34375 and r["maximum"] == 1299
    assert r["milestones_reached"] == []
    wrong = tmp_path / "weights.pt"
    wrong.write_bytes(b"wrong checkpoint")
    with pytest.raises(ValueError, match="checkpoint digest"):
        VERIFY.attention_panel(SOURCE, wrong)
    with pytest.raises(ValueError, match="complete ordered"):
        VERIFY.attention_panel(SOURCE, WEIGHTS, confirmation=True)


def test_a_missing_city_or_an_illegal_return_invalidates_the_whole_panel(tmp_path):
    out = tmp_path / "copy"
    shutil.copytree(SOURCE, out)
    p = out / "summary.json"
    s = json.loads(p.read_text())
    s["episodes"][5]["return_with_passengers"] = 1
    p.write_text(json.dumps(s))
    with pytest.raises(ValueError, match="fleet audit"):
        VERIFY.attention_panel(out, WEIGHTS)
    s["episodes"].pop()
    p.write_text(json.dumps(s))
    with pytest.raises(ValueError, match="complete ordered"):
        VERIFY.attention_panel(out, WEIGHTS)
