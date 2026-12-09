"""Compare first attempts from the graphical client to the frozen, audited London panel."""

import argparse
import json
import math
import re
import statistics
from pathlib import Path

from score_london import SEEDS, attention_panel

ROOT = Path(__file__).resolve().parents[1]
PSEUDONYM = re.compile(r"p[0-9]{3,6}")


def attempt(path, participant, seed):
    """A missing or torn last record cannot establish a terminal result."""
    if not path.exists():
        return {"status": "unattempted"}
    raw = path.read_bytes()
    complete_lines = raw.split(b"\n")[:-1]
    if not complete_lines:
        return {"status": "incomplete"}
    events = [json.loads(line) for line in complete_lines]
    expected = {
        "event": "reserved",
        "participant": participant,
        "seed": seed,
        "map": "London",
        "mode": "Normal",
        "rules": 6,
        "schema": 1,
        "input": "manual_desktop",
    }
    if events[0] != expected or any(
        type(events[0][k]) is not int for k in ("schema", "rules", "seed")
    ):
        raise ValueError(f"{path}: participant, seed, rules, city, mode or input mismatch")
    if any(not isinstance(row, dict) for row in events):
        raise ValueError(f"{path}: invalid event")
    sequence = [row.get("event") for row in events[1:]]
    if sequence in ([], ["started"]):
        return {"status": "incomplete"}
    if sequence in (
        ["interrupted"],
        ["started", "interrupted"],
        ["started", "restarted"],
        ["invalid_conditions"],
        ["started", "invalid_conditions"],
    ):
        return {"status": sequence[-1]}
    if sequence != ["started", "terminal"] or not raw.endswith(b"\n"):
        raise ValueError(f"{path}: malformed or repeated attempt")
    result = events[-1]
    score, elapsed = result.get("score"), result.get("elapsed_seconds")
    if (
        result.get("cause") != "overcrowding"
        or type(score) is not int
        or score < 0
        or type(elapsed) not in (int, float)
        or not math.isfinite(elapsed)
        or elapsed <= 0
    ):
        raise ValueError(f"{path}: invalid terminal result")
    return {"status": "terminal", "score": score, "elapsed_seconds": elapsed}


def compare(root, agent):
    if agent["panel"] != "official" or agent["rules"] != 6 or agent["seeds"] != list(SEEDS):
        raise ValueError("expected the 32 official London v6 seeds")
    by_seed = dict(zip(SEEDS, agent["scores"], strict=True))
    participants = {}
    completed = []
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or not PSEUDONYM.fullmatch(folder.name):
            raise ValueError(
                f"{folder}: expected a participant directory named p followed by 3–6 digits"
            )
        unknown = {file.name for file in folder.glob("*.jsonl")} - {
            f"{seed}.jsonl" for seed in SEEDS
        }
        if unknown:
            raise ValueError(f"{folder}: unassigned seed files {sorted(unknown)}")
        attempts = []
        for seed in SEEDS:
            r = attempt(folder / f"{seed}.jsonl", folder.name, seed)
            row = {"seed": seed, **r}
            if r["status"] == "terminal":
                row.update(agent_score=by_seed[seed], agent_minus_human=by_seed[seed] - r["score"])
            attempts.append(row)
        finished = [r for r in attempts if r["status"] == "terminal"]
        person = {"completed": len(finished), "attempts": attempts}
        if len(finished) == len(SEEDS):
            differences = [r["agent_minus_human"] for r in finished]
            person.update(
                human_mean=statistics.mean(r["score"] for r in finished),
                paired_mean=statistics.mean(differences),
                agent_wins=sum(d > 0 for d in differences),
                ties=differences.count(0),
                human_wins=sum(d < 0 for d in differences),
            )
            completed.append(person)
        participants[folder.name] = person
    return {
        "rules": 6,
        "seeds": list(SEEDS),
        "agent_sha256": agent["checkpoint_sha256"],
        "agent_mean": statistics.mean(by_seed.values()),
        "participants": participants,
        "complete_participants": len(completed),
        "complete_participant_mean_agent_minus_human": (
            statistics.mean(p["paired_mean"] for p in completed) if completed else None
        ),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("human_panel", type=Path, help="directory created with --human-panel")
    p.add_argument(
        "--agent-run", type=Path, default=ROOT / "docs/experiments/london-attention-cert-v6/ppo120"
    )
    p.add_argument("--checkpoint", type=Path, default=ROOT / "models/london-attention-1000-v6.pt")
    args = p.parse_args()
    # Check the frozen model, transcripts, matched scores, and physical audit for every seed.
    scores = attention_panel(args.agent_run, args.checkpoint)
    print(json.dumps(compare(args.human_panel, scores), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
