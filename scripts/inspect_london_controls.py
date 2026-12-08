"""Describe the public controls actually used in a frozen, previously certified panel."""

import argparse
import gzip
import json
import statistics
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def inspect(record, runner):
    r = json.loads(gzip.decompress(record.read_bytes()))
    steps = r["steps"]
    plans = "".join(json.dumps(s["plan"], separators=(",", ":")) + "\n" for s in steps)
    raw = subprocess.check_output(
        [runner, str(r["seed"]), str(r["interval"])], input=plans.encode()
    )
    it = iter(raw.splitlines())
    o, first_ack = json.loads(next(it))
    if first_ack is not None or o["tick"] or o["score"] or o["terminal"] or o["rules_version"] != 6:
        raise ValueError("invalid initial observation")
    initial = owned = o["stock"]["tunnels"]
    accepted, prizes, offered, line_sizes, with_train, separate = (Counter() for _ in range(6))
    samples_using_tunnels = max_used = 0
    first_crossing = longest = None
    for step in steps:
        n, ack = json.loads(next(it))
        if (n["tick"], n["score"], ack["accepted"]) != (
            step["tick"],
            step["score"],
            step["accepted"],
        ):
            raise ValueError(f"public replay diverged at {r['seed']}:{o['tick']}")
        if ack["accepted"]:
            cmds = step["plan"]["actions"]
            fleet = any(c["type"] in ("move_train_to", "deploy_train_at") for c in cmds)
            for c in cmds:
                k = c["type"]
                accepted[k] += 1
                if k == "choose_upgrade":
                    offered.update(x.lower() for x in o["upgrade_offers"])
                    grant = o["upgrade_offers"][c["index"]].lower()
                    prizes[grant] += 1
                    owned += 2 * (grant == "tunnels")
                if k == "set_line":
                    size = len(c["stops"])
                    line_sizes[size] += 1
                    (with_train if fleet else separate)[size] += 1
                    if longest is None or len(longest["stops"]) < size:
                        longest = dict(
                            tick_before_command=o["tick"],
                            score=n["score"],
                            line=c["line"],
                            stops=c["stops"],
                        )
        free = n["stock"]["tunnels"]
        if not 0 <= free <= owned:
            raise ValueError("visible tunnel stock exceeds grants")
        used = owned - free
        if used:
            samples_using_tunnels += 1
            if first_crossing is None:
                first_crossing = dict(tick=n["tick"], granted=owned, available=free)
        max_used = max(used, max_used)
        o = n
    if not o["terminal"] or next(it, None) is not None:
        raise ValueError("incomplete or padded public replay")
    return dict(
        seed=r["seed"],
        score=o["score"],
        accepted=dict(accepted),
        weekly_choices=dict(prizes),
        presented_options=dict(offered),
        set_line_lengths=dict(line_sizes),
        set_line_with_train=dict(with_train),
        set_line_without_train=dict(separate),
        longest=longest,
        starting_tunnels=initial,
        largest_observed_tunnel_allocation=max_used,
        observations_with_allocated_tunnel=samples_using_tunnels,
        first_observed_tunnel_allocation=first_crossing,
    )


def report(panel, runner, workers):
    files = sorted(panel.glob("*.json.gz"))
    raw = json.loads((panel / "panel.json").read_text())
    if [int(f.name.split(".")[0]) for f in files] != raw["seeds"]:
        raise ValueError("missing or extra game transcripts")
    with ThreadPoolExecutor(workers) as ex:
        rows = list(ex.map(lambda f: inspect(f, runner), files))
    if [r["score"] for r in rows] != raw["scores"]:
        raise ValueError("score differs from certificate")

    def total(field):
        result = Counter()
        for row in rows:
            result.update(row[field])
        return dict(sorted(result.items()))

    return dict(
        source_panel=raw["panel"],
        weights_sha256=raw["checkpoint_sha256"],
        rules=6,
        method="Replay each published command through the public runner. Match every acceptance, score and tick. Read a weekly offer before applying the chosen index. Tunnel use is the granted capacity minus the displayed remaining stock at decision boundaries.",
        games=len(rows),
        mean_score=statistics.mean(r["score"] for r in rows),
        accepted=total("accepted"),
        weekly_choices=total("weekly_choices"),
        presented_options=total("presented_options"),
        accepted_line_lengths=total("set_line_lengths"),
        accepted_line_lengths_with_train=total("set_line_with_train"),
        accepted_line_lengths_without_train=total("set_line_without_train"),
        games_with_line_over_two=sum(max(r["set_line_lengths"], default=0) > 2 for r in rows),
        games_with_installed_interchange=sum(
            bool(r["accepted"].get("install_interchange")) for r in rows
        ),
        games_with_added_carriage=sum(bool(r["accepted"].get("attach_carriage")) for r in rows),
        games_with_allocated_tunnel=sum(
            bool(r["observations_with_allocated_tunnel"]) for r in rows
        ),
        largest_observed_tunnel_allocation=max(
            r["largest_observed_tunnel_allocation"] for r in rows
        ),
        episodes=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", type=Path)
    p.add_argument("runner", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", default=2, type=int)
    args = p.parse_args()
    result = report(args.panel, args.runner.resolve(), args.workers)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("method", "episodes")}))
