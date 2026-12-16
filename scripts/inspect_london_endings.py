"""Identify fatal stations offline, then describe only what the public replay exposed."""

import argparse
import gzip
import hashlib
import json
import statistics
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from score_london import audited_panel

WINDOW = 2700
THRESHOLD = 0.8
PLACEMENTS = {"deploy_train_at", "move_train_to"}


def public_station(observation, station_id):
    return next((s for s in observation["stations"] if s["id"] == station_id), None)


def sampled_suffix(samples):
    """Trace the terminal high suffix across all observed samples, including the terminal one."""
    # Multiple decisions can share a clock tick. Retain the last observed state at each tick.
    samples = list(dict(samples).items())
    end, final = samples[-1]
    if final is None or final < THRESHOLD:
        return {"boundary": "terminal_hidden" if final is None else "terminal_below", "samples": 0}
    i = len(samples) - 1
    while i > 0:
        previous = samples[i - 1][1]
        if previous is None or previous < THRESHOLD:
            break
        i -= 1
    start = samples[i][0]
    out = {
        "first_observed_high_tick": start,
        "observed_lead_ticks": end - start,
        "samples": len(samples) - i,
        "max_sample_gap_ticks": max(
            (samples[j][0] - samples[j - 1][0] for j in range(i + 1, len(samples))), default=0
        ),
    }
    if i == 0:
        return dict(out, boundary="record_start")
    tick, pressure = samples[i - 1]
    if pressure is None:
        return dict(out, boundary="prior_sample_hidden", prior_sample_tick=tick)
    return dict(
        out,
        boundary="prior_sample_below",
        prior_sample_tick=tick,
        prior_pressure=pressure,
        prior_below_lead_ticks=end - tick,
    )


def analyze_public(replay, fatal, observations):
    steps = replay["steps"]
    terminal_tick = steps[-1]["tick"]
    cutoff = terminal_tick - WINDOW
    sid = fatal["id"]
    rows = iter(observations)
    o, initial_ack = next(rows)
    if (
        initial_ack is not None
        or o["terminal"]
        or o["score"]
        or o["tick"]
        or o["rules_version"] != 6
    ):
        raise ValueError("invalid initial public observation")
    samples = []
    access = Counter()
    pickups = Counter()
    refused = Counter()
    installs = Counter()
    gaps = Counter()
    last_access = None
    for step in steps:
        n, ack = next(rows)
        if (
            o["terminal"]
            or n["rules_version"] != 6
            or n["tick"] < o["tick"]
            or (n["tick"], n["score"], ack["accepted"])
            != (step["tick"], step["score"], step["accepted"])
        ):
            raise ValueError(f"public replay diverged at seed {replay['seed']} tick {o['tick']}")
        tick = o["tick"]
        gaps[n["tick"] - tick] += 1
        s = public_station(o, sid)
        samples.append((tick, None if s is None else s["pressure"]))
        in_window = cutoff <= tick < terminal_tick
        if in_window:
            # Line stops expose known IDs independently of whether the station icon is visible.
            lines = {line["index"] for line in o["lines"] if sid in line["stops"]}
            with_train = any(train["line"] in lines for train in o["trains"])
            last_access = dict(
                tick=tick,
                visible=s is not None,
                on_line=bool(lines),
                visible_train_on_line=with_train,
            )
            access["decision_samples"] += 1
            access["visible_samples"] += int(s is not None)
            access["on_line_samples"] += int(bool(lines))
            access["visible_train_on_line_samples"] += int(with_train)
        for cmd in step["plan"]["actions"]:
            if cmd["type"] in PLACEMENTS and cmd["to"] == sid and cmd["fraction"] == 1.0:
                counts = pickups if ack["accepted"] else refused
                counts["lifetime"] += 1
                if in_window:
                    counts[cmd["type"]] += 1
            if ack["accepted"] and cmd["type"] == "install_interchange" and cmd["station"] == sid:
                installs["lifetime"] += 1
                installs["window"] += int(in_window)
        o = n
    if not o["terminal"] or next(rows, None) is not None:
        raise ValueError("terminal public frame or frame count differs")
    s = public_station(o, sid)
    if fatal["visible_at_game_over"] != (s is not None) or (s and s["shape"] != fatal["shape"]):
        raise ValueError(f"fatal station visibility or shape differs on seed {replay['seed']}")
    if s and len(s["queue"]) > fatal["waiting"]:
        raise ValueError("visible passenger count exceeds physical queue")
    samples.append((o["tick"], None if s is None else s["pressure"]))
    full = sorted(st["id"] for st in o["stations"] if st["pressure"] == 1.0)
    return {
        "seed": replay["seed"],
        "score": o["score"],
        "ticks": o["tick"],
        "decisions": len(steps),
        "fatal_station": fatal,
        "public_pressure_at_end": s["pressure"] if s else None,
        "public_queue_at_end": len(s["queue"]) if s else None,
        "public_interchange_at_end": s["interchange"] if s else None,
        "full_ring_ids_at_end": full,
        "fatal_has_full_ring": sid in full,
        "last_window": {
            **dict(access),
            "last_decision": last_access,
            "accepted_pickup_orders": sum(pickups[k] for k in PLACEMENTS),
            "accepted_pickup_by_command": {k: pickups[k] for k in sorted(PLACEMENTS)},
            "refused_pickup_orders": sum(refused[k] for k in PLACEMENTS),
            "accepted_interchange_installs": installs["window"],
        },
        "accepted_pickup_orders_lifetime": pickups["lifetime"],
        "refused_pickup_orders_lifetime": refused["lifetime"],
        "accepted_interchange_installs_lifetime": installs["lifetime"],
        "pressure_suffix": sampled_suffix(samples),
        "observation_gap_histogram": dict(sorted(gaps.items())),
    }


def inspect(panel, episode, runner, auditor):
    seed = episode["seed"]
    raw = gzip.decompress((panel / f"{seed}.json.gz").read_bytes())
    if hashlib.sha256(raw).hexdigest() != episode["transcript_sha256"]:
        raise ValueError(f"changed replay for seed {seed}")
    replay = json.loads(raw)
    ending = json.loads(
        subprocess.run([auditor, "--ending"], input=raw, check=True, capture_output=True).stdout
    )
    old_fields = {k: v for k, v in episode.items() if k != "transcript_sha256"}
    if ending.get("audit") != old_fields:
        raise ValueError(f"physical audit differs from the recorded episode on seed {seed}")
    plans = b"".join(
        json.dumps(s["plan"], separators=(",", ":")).encode() + b"\n" for s in replay["steps"]
    )
    frames = subprocess.run(
        [runner, str(seed), str(replay["interval"])], input=plans, check=True, capture_output=True
    ).stdout.splitlines()
    if len(frames) != len(replay["steps"]) + 1:
        raise ValueError(f"public frame count differs on seed {seed}")
    return analyze_public(replay, ending["overcrowded_station"], map(json.loads, frames))


def aggregate(rows):
    def hist(values):
        return dict(sorted(Counter(values).items()))

    def stats(values):
        return (
            {
                "n": len(values),
                "min": min(values),
                "median": statistics.median(values),
                "max": max(values),
            }
            if values
            else {"n": 0}
        )

    last = [r["last_window"] for r in rows]
    suffix = [r["pressure_suffix"] for r in rows]
    result = {
        "games": len(rows),
        "verified_public_commands": sum(r["decisions"] for r in rows),
        "fatal_visible_at_end": sum(r["fatal_station"]["visible_at_game_over"] for r in rows),
        "number_of_full_public_rings_at_end": hist(len(r["full_ring_ids_at_end"]) for r in rows),
        "fatal_among_tied_full_rings": sum(
            r["fatal_has_full_ring"] and len(r["full_ring_ids_at_end"]) > 1 for r in rows
        ),
        "fatal_unique_full_ring": sum(
            r["fatal_has_full_ring"] and len(r["full_ring_ids_at_end"]) == 1 for r in rows
        ),
        "fatal_shape": hist(r["fatal_station"]["shape"] for r in rows),
        "physical_waiting": hist(r["fatal_station"]["waiting"] for r in rows),
        "physical_capacity": hist(r["fatal_station"]["capacity"] for r in rows),
        "public_visible_queue": hist(
            r["public_queue_at_end"] for r in rows if r["public_queue_at_end"] is not None
        ),
        "pressure_boundary": hist(s["boundary"] for s in suffix),
        "sampled_high_lead_ticks": stats(
            [s["observed_lead_ticks"] for s in suffix if "observed_lead_ticks" in s]
        ),
        "lifetime_pickup_orders": sum(r["accepted_pickup_orders_lifetime"] for r in rows),
        "lifetime_refused_pickup_orders": sum(r["refused_pickup_orders_lifetime"] for r in rows),
        "lifetime_fatal_interchange_installs": sum(
            r["accepted_interchange_installs_lifetime"] for r in rows
        ),
        "games_with_lifetime_fatal_interchange_install": sum(
            r["accepted_interchange_installs_lifetime"] > 0 for r in rows
        ),
        "games_with_terminal_visible_fatal_interchange": sum(
            r["public_interchange_at_end"] is True for r in rows
        ),
    }
    gaps = Counter()
    for r in rows:
        gaps.update(r["observation_gap_histogram"])
    result["observation_gap_histogram"] = dict(sorted(gaps.items()))
    window = {}
    for field in (
        "decision_samples",
        "visible_samples",
        "on_line_samples",
        "visible_train_on_line_samples",
        "accepted_pickup_orders",
        "refused_pickup_orders",
        "accepted_interchange_installs",
    ):
        window[field] = sum(w.get(field, 0) for w in last)
        window["games_with_" + field] = sum(w.get(field, 0) > 0 for w in last)
    for field in ("visible", "on_line", "visible_train_on_line"):
        window["games_last_decision_" + field] = sum(
            bool(w["last_decision"] and w["last_decision"][field]) for w in last
        )
    window["accepted_pickup_by_command"] = {
        k: sum(w["accepted_pickup_by_command"][k] for w in last) for k in sorted(PLACEMENTS)
    }
    result["last_window"] = window
    return result


def report(panel, checkpoint, runner, auditor, workers):
    meta = json.loads((panel / "panel.json").read_text())
    checked = audited_panel(panel, checkpoint, meta["seeds"], "diagnostic")
    if meta != checked:
        raise ValueError("the saved panel differs from the verified individual episodes")
    if sorted(int(f.name.split(".")[0]) for f in panel.glob("*.json.gz")) != sorted(meta["seeds"]):
        raise ValueError("missing or unexpected transcript")
    records = json.loads((panel / "summary.json").read_text())["episodes"]
    rows = []
    with ThreadPoolExecutor(workers) as pool:
        pending = [pool.submit(inspect, panel, e, runner, auditor) for e in records]
        try:
            for f in as_completed(pending):
                row = f.result()
                rows.append(row)
                print(
                    f"Verified seed {row['seed']} and {row['decisions']} public commands",
                    file=sys.stderr,
                    flush=True,
                )
        except BaseException:
            for f in pending:
                f.cancel()
            raise
    rows.sort(key=lambda r: r["seed"])
    return {
        "panel": "diagnostic",
        "rules": meta["rules"],
        "checkpoint_sha256": meta["checkpoint_sha256"],
        "decision_ticks": meta["decision_ticks"],
        "window_ticks": WINDOW,
        "public_pressure_threshold": THRESHOLD,
        "aggregate": aggregate(rows),
        "episodes": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("runner", type=Path)
    p.add_argument("auditor", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    if a.workers < 1:
        p.error("--workers must be positive")
    result = report(a.panel, a.checkpoint, a.runner.resolve(), a.auditor.resolve(), a.workers)
    tmp = a.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    tmp.replace(a.output)
    print(json.dumps(result["aggregate"], indent=2))
