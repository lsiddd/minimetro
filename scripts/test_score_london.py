import hashlib
import json

import pytest
from score_london import HORIZON, SEEDS, benchmark_result


@pytest.fixture
def run(tmp_path):
    (tmp_path / "episodes").mkdir()
    (tmp_path / "model.pt").write_bytes(b"frozen checkpoint")
    config = {
        "agent": "policy",
        "city": "London",
        "seeds": list(SEEDS),
        "deterministic": True,
        "evaluation_mode": "headless_fixed_ticks",
        "max_ticks": HORIZON,
        "decision_ticks": 180,
        "rules_version": 3,
        "checkpoint_sha256": hashlib.sha256(b"frozen checkpoint").hexdigest(),
    }
    (tmp_path / "manifest.json").write_text(
        json.dumps({"kind": "evaluate", "status": "completed", "config": config})
    )
    with (tmp_path / "metrics.jsonl").open("w") as metrics:
        for index, seed in enumerate(SEEDS):
            header = {"type": "episode", "mode": "Normal", "map": "London", "seed": seed}
            if index:
                header["rules_version"] = 3
            initial = {"type": "decision", "observation": {"rules_version": 3}}
            (tmp_path / "episodes" / f"{index:06d}.jsonl").write_text(
                json.dumps(header) + "\n" + json.dumps(initial) + "\n"
            )
            print(
                json.dumps(
                    {
                        "seed": seed,
                        "map": "London",
                        "terminal": True,
                        "truncated": False,
                        "score": 1000,
                    }
                ),
                file=metrics,
            )
    return tmp_path


def test_every_uncensored_episode_contributes_to_versioned_mean(run):
    result = benchmark_result(run)
    assert result["rules_version"] == 3
    assert result["milestones_reached"] == [1000]
    assert result["scores"] == [1000] * len(SEEDS)


@pytest.mark.parametrize("location", ["observation", "header", "checkpoint", "seed", "truncation"])
def test_inconsistent_evidence_invalidates_score(run, location):
    if location == "checkpoint":
        (run / "model.pt").write_bytes(b"replacement")
    elif location in {"header", "observation"}:
        path = run / "episodes/000005.jsonl"
        header, decision = map(json.loads, path.read_text().splitlines())
        target = header if location == "header" else decision["observation"]
        target["rules_version"] = 2
        path.write_text(json.dumps(header) + "\n" + json.dumps(decision))
    else:
        path = run / "metrics.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if location == "truncation":
            rows[7]["truncated"] = True
        else:
            rows[-1]["seed"] = rows[0]["seed"]
        path.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError):
        benchmark_result(run)
