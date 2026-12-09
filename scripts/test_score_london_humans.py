"""Synthetic participant fixtures for first-attempt accounting."""

import json

import pytest
from score_london_humans import SEEDS, compare

PANEL = dict(
    panel="official",
    rules=6,
    seeds=list(SEEDS),
    scores=[100] * len(SEEDS),
    checkpoint_sha256="synthetic",
)


def fixture(root, seed, events, participant="p001"):
    folder = root / participant
    folder.mkdir(exist_ok=True)
    header = dict(
        event="reserved",
        participant=participant,
        seed=seed,
        map="London",
        mode="Normal",
        rules=6,
        schema=1,
        input="manual_desktop",
    )
    path = folder / f"{seed}.jsonl"
    path.write_text("".join(json.dumps(v) + "\n" for v in [header, *events]))
    return path


def terminal(score):
    return [
        dict(event="started"),
        dict(event="terminal", cause="overcrowding", score=score, elapsed_seconds=500),
    ]


def test_all_32_first_attempts_and_only_complete_people_contribute(tmp_path):
    for i, seed in enumerate(SEEDS):
        fixture(tmp_path, seed, terminal(99 if i < 16 else 100))
    fixture(tmp_path, SEEDS[0], terminal(12), "p002")
    fixture(tmp_path, SEEDS[1], [dict(event="started"), dict(event="restarted")], "p002")
    fixture(tmp_path, SEEDS[2], [dict(event="started"), dict(event="interrupted")], "p002")
    early = fixture(tmp_path, SEEDS[3], [dict(event="started")], "p002")
    with early.open("ab") as f:
        f.write(b'{"event":"terminal","score":500')
    report = compare(tmp_path, PANEL)
    full = report["participants"]["p001"]
    assert [
        full[k]
        for k in ("completed", "human_mean", "paired_mean", "agent_wins", "ties", "human_wins")
    ] == [32, 99.5, 0.5, 16, 16, 0]
    partial = report["participants"]["p002"]
    assert [r["status"] for r in partial["attempts"][:5]] == [
        "terminal",
        "restarted",
        "interrupted",
        "incomplete",
        "unattempted",
    ]
    assert "paired_mean" not in partial and partial["completed"] == 1
    assert report["complete_participant_mean_agent_minus_human"] == 0.5


@pytest.mark.parametrize(
    "bad",
    [
        "input",
        "map",
        "mode",
        "rules",
        "seed",
        "participant",
        "double",
        "missing-start",
        "negative",
        "nonterminal",
    ],
)
def test_wrong_human_or_terminal_evidence_is_rejected(tmp_path, bad):
    events = terminal(17)
    if bad == "double":
        events += terminal(55)
    if bad == "missing-start":
        events.pop(0)
    if bad == "negative":
        events[1]["score"] = -1
    if bad == "nonterminal":
        events[1]["cause"] = "quit"
    path = fixture(tmp_path, SEEDS[0], events)
    rows = list(map(json.loads, path.read_text().splitlines()))
    if bad in rows[0]:
        rows[0][bad] = "automated"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError):
        compare(tmp_path, PANEL)
