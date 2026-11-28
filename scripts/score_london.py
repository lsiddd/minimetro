"""Run or audit the fixed London Normal lifetime-score benchmark."""

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

SEEDS = tuple(range(890001, 890033))
MILESTONES = (1000, 1500, 2000)
HORIZON = 1_000_000


def benchmark_result(run: Path) -> dict:
    manifest = json.loads((run / "manifest.json").read_text())
    config = manifest["config"]
    required = {
        "city": "London",
        "agent": "policy",
        "seeds": list(SEEDS),
        "deterministic": True,
        "evaluation_mode": "headless_fixed_ticks",
        "max_ticks": HORIZON,
    }
    if manifest["kind"] != "evaluate" or manifest["status"] != "completed":
        raise ValueError("a completed evaluation is required")
    if any(config.get(k) != v for k, v in required.items()):
        raise ValueError("evaluation settings differ from the London protocol")
    rules = config.get("rules_version")
    if type(rules) is not int or rules < 1:
        raise ValueError("the evaluation must identify its simulation rules")
    digest = hashlib.sha256((run / "model.pt").read_bytes()).hexdigest()
    if digest != config["checkpoint_sha256"]:
        raise ValueError("the evaluated checkpoint digest differs from the stored copy")

    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    if [row["seed"] for row in rows] != list(SEEDS):
        raise ValueError("every benchmark seed must appear once in the declared order")
    scores = []
    for index, row in enumerate(rows):
        with (run / "episodes" / f"{index:06d}.jsonl").open() as stream:
            header = json.loads(next(stream))
            first = json.loads(next(stream))
        if (header["type"], header["map"], header["mode"], header["seed"]) != (
            "episode",
            "London",
            "Normal",
            row["seed"],
        ):
            raise ValueError(f"wrong game or seed at episode {index}")
        # Older collectors put the engine version on the observation alone.
        observed_rules = first.get("observation", {}).get("rules_version")
        if observed_rules != rules or header.get("rules_version", observed_rules) != rules:
            raise ValueError(f"simulation rules differ from the manifest in episode {index}")
        if row["map"] != "London" or row["terminal"] is not True or row["truncated"] is not False:
            raise ValueError(f"episode {index} did not reach game over in London")
        score = row["score"]
        if not math.isfinite(score) or score < 0 or int(score) != score:
            raise ValueError(f"invalid passenger count in episode {index}")
        scores.append(int(score))
    mean = statistics.fmean(scores)
    return {
        "rules_version": rules,
        "checkpoint_sha256": digest,
        "seeds": list(SEEDS),
        "scores": scores,
        "mean": mean,
        "median": statistics.median(scores),
        "minimum": min(scores),
        "maximum": max(scores),
        "decision_ticks": config["decision_ticks"],
        "milestones_reached": [threshold for threshold in MILESTONES if mean >= threshold],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="evaluation directory")
    parser.add_argument(
        "--evaluate",
        type=Path,
        metavar="CHECKPOINT",
        help="play every seed with this checkpoint before auditing the run",
    )
    args = parser.parse_args()
    if args.evaluate:
        from minimetro_agent.runtime.evaluation import evaluate

        evaluate(
            checkpoint=args.evaluate,
            agent="policy",
            seeds=list(SEEDS),
            city="London",
            max_ticks=HORIZON,
            directory=args.run,
            deterministic=True,
        )
    print(json.dumps(benchmark_result(args.run), indent=2))


if __name__ == "__main__":
    main()
