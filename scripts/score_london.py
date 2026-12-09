"""Run or audit the fixed London Normal lifetime-score benchmark."""

import argparse
import gzip
import hashlib
import json
import math
import statistics
import subprocess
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


def attention_panel(
    run: Path, checkpoint: Path, *, confirmation=False, auditor: Path | None = None
) -> dict:
    seeds = list(range(870001, 870033)) if confirmation else list(SEEDS)
    return audited_panel(
        run, checkpoint, seeds, "confirmation" if confirmation else "official", auditor
    )


def audited_panel(
    run: Path, checkpoint: Path, seeds: list[int], label: str, auditor: Path | None = None
) -> dict:
    """Match the frozen weights and all complete, physically audited games to an ordered seed list."""
    if (
        not seeds
        or any(type(s) is not int or s < 0 for s in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("a panel needs distinct nonnegative integer city seeds")
    s = json.loads((run / "summary.json").read_text())
    if s["rules"] != 6 or s["n"] != len(seeds) or [r["seed"] for r in s["episodes"]] != seeds:
        raise ValueError("the complete ordered London v6 panel is required")
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest != s["weights_sha256"]:
        raise ValueError("frozen checkpoint digest differs from the audit")
    required = (
        "boarded_off_active_edge",
        "boarded_off_service_rail",
        "boarded_at_wrong_origin",
        "boarded_during_withdrawal",
        "boarded_while_placement_pending",
        "passenger_balance_failures",
        "score_event_failures",
        "fleet_limit_failures",
        "fleet_grant_failures",
        "return_away_from_platform",
        "return_with_passengers",
    )
    scores = []
    for r in s["episodes"]:
        raw = gzip.decompress((run / f"{r['seed']}.json.gz").read_bytes())
        t = json.loads(raw)
        if hashlib.sha256(raw).hexdigest() != r["transcript_sha256"]:
            raise ValueError(f"transcript digest differs on seed {r['seed']}")
        if (t["seed"], t["interval"], len(t["steps"])) != (
            r["seed"],
            s["interval"],
            r["decisions"],
        ) or not t["steps"]:
            raise ValueError("wrong transcript seed, decision interval or number of actions")
        final = t["steps"][-1]
        if (final["tick"], final["score"]) != (r["ticks"], r["score"]) or not 0 < r[
            "ticks"
        ] < HORIZON:
            raise ValueError("invalid terminal score or duration")
        if (
            r["terminal"] is not True
            or r["rules_version"] != 6
            or type(r["score"]) is not int
            or r["score"] < 0
            or r["score"] != r["delivered"]
            or any(r.get(k) != 0 for k in required)
        ):
            raise ValueError("incomplete or failed service and fleet audit")
        if auditor is not None:
            checked = json.loads(
                subprocess.run(
                    [auditor.resolve()], input=raw, capture_output=True, check=True
                ).stdout
            )
            if any(checked.get(k) != value for k, value in r.items() if k != "transcript_sha256"):
                raise ValueError("independent replay differs from the recorded audit")
        scores.append(r["score"])
    mean = statistics.mean(scores)
    if mean != s["mean"] or statistics.median(scores) != s["median"]:
        raise ValueError("recorded panel statistics differ from the individual games")
    return dict(
        panel=label,
        rules=6,
        checkpoint_sha256=digest,
        decision_ticks=s["interval"],
        n=len(scores),
        seeds=seeds,
        scores=scores,
        mean=mean,
        median=statistics.median(scores),
        minimum=min(scores),
        maximum=max(scores),
        total_ticks=sum(r["ticks"] for r in s["episodes"]),
        total_boardings=sum(r["boarded"] for r in s["episodes"]),
        milestones_reached=[v for v in MILESTONES if mean >= v],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="evaluation directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--evaluate",
        type=Path,
        metavar="CHECKPOINT",
        help="play every seed with this checkpoint before auditing the run",
    )
    mode.add_argument(
        "--audited-attention",
        type=Path,
        metavar="CHECKPOINT",
        help="verify the weights and independently audited command transcripts",
    )
    panel = parser.add_mutually_exclusive_group()
    panel.add_argument(
        "--diagnostic-protocol",
        type=Path,
        help="verify diagnostic cities in the order listed under seeds in a JSON protocol",
    )
    panel.add_argument(
        "--confirmation", action="store_true", help="verify the separate 32 confirmation cities"
    )
    parser.add_argument(
        "--auditor",
        type=Path,
        help="rerun the native London service and fleet audit on every transcript",
    )
    args = parser.parse_args()
    if args.audited_attention:
        if args.diagnostic_protocol:
            seeds = json.loads(args.diagnostic_protocol.read_text())["seeds"]
            result = audited_panel(
                args.run, args.audited_attention, seeds, "diagnostic", args.auditor
            )
        else:
            result = attention_panel(
                args.run,
                args.audited_attention,
                confirmation=args.confirmation,
                auditor=args.auditor,
            )
        print(json.dumps(result, indent=2))
        return
    if args.confirmation or args.diagnostic_protocol or args.auditor:
        parser.error("panel selection and native replay require an audited attention checkpoint")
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
