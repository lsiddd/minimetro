import json
from pathlib import Path

import pytest
from score_london import audited_panel

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "docs/experiments/london-attention-cadence65-v6"
MODEL = ROOT / "models/london-attention-swa160-mask65-v6.pt"


def test_diagnostic_panel_reads_the_exact_frozen_weights_and_seed_order():
    seeds = json.loads((PANEL / "protocol.json").read_text())["seeds"]
    actual = audited_panel(PANEL / "candidate", MODEL, seeds, "diagnostic")
    assert actual == json.loads((PANEL / "candidate/panel.json").read_text())
    for invalid in (seeds[::-1], seeds[:-1], seeds + seeds[:1]):
        with pytest.raises(ValueError):
            audited_panel(PANEL / "candidate", MODEL, invalid, "diagnostic")
    with pytest.raises(ValueError):
        audited_panel(PANEL / "base", MODEL, seeds, "diagnostic")
