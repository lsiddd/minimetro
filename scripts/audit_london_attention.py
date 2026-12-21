"""Play frozen attention weights, then audit every tick of each recorded public game."""

import argparse
import gzip
import hashlib
import json
import statistics
import subprocess
from pathlib import Path

import torch
from minimetro_agent.engine.native import native_module
from minimetro_agent.learning.london_metrics import ControlMetrics, control_summary
from minimetro_agent.policy.loading import load_policy, policy_for_model
from minimetro_agent.policy.london_session import LondonAttentionSession


def audit(weights, output, seeds, workers, program):
    output.mkdir(parents=True, exist_ok=False)
    agent, _ = load_policy(weights)
    if not isinstance(agent, LondonAttentionSession):
        raise ValueError("a London attention checkpoint is required")
    histories = [policy_for_model(agent.model) for _ in seeds]
    for p in histories:
        p.reset_for_interval(agent.decision_ticks)
    env = native_module().SimBatch(seeds, workers, "London")
    controls = agent.event_clock
    obs = env.observe_objects(controls=controls)
    live = list(range(len(seeds)))
    steps = [[] for _ in seeds]
    metrics = [ControlMetrics() for _ in seeds] if controls else []
    try:
        while live:
            ds = LondonAttentionSession.act_batch(
                [histories[i] for i in live], [obs[i] for i in live]
            )
            ticks = [d.diagnostics.get("advance_ticks", agent.decision_ticks) for d in ds]
            res = env.step_active(
                live, [d.plan for d in ds], ticks, controls=controls, events=controls
            )
            keep = []
            for j, i in enumerate(live):
                n = res["observations"][j]
                ack = res["outcomes"][j]
                delta = res["executed_ticks"][j]
                if controls:
                    metrics[i].record(obs[i], ds[j].plan, ack["accepted"], n)
                histories[i].observe_transition(obs[i], ds[j], n, ack, delta)
                if res["truncated"][j] or n["tick"] >= 1_000_000:
                    raise ValueError("episode truncated")
                steps[i].append(
                    dict(
                        plan=ds[j].plan,
                        accepted=ack["accepted"],
                        tick=n["tick"],
                        score=n["score"],
                        **({"advance": ticks[j]} if controls else {}),
                    )
                )
                obs[i] = n
                if not n["terminal"]:
                    keep.append(i)
            live = keep
    finally:
        env.close()
    reports = []
    for i, s in enumerate(seeds):
        record = dict(seed=s, interval=agent.decision_ticks, steps=steps[i])
        content = json.dumps(record, separators=(",", ":")).encode() + b"\n"
        p = output / f"{s}.json.gz"
        p.write_bytes(gzip.compress(content, mtime=0))
        check = subprocess.run([program], input=content, capture_output=True)
        if check.stdout:
            row = json.loads(check.stdout)
            row["transcript_sha256"] = hashlib.sha256(content).hexdigest()
            reports.append(row)
        if check.returncode:
            (output / "failed.json").write_text(
                json.dumps(dict(seed=s, reports=reports, stderr=check.stderr.decode()), indent=2)
            )
            raise ValueError(
                f"replay or passenger invariant failed on seed {s}: {check.stderr.decode()}"
            )
        print(
            f"{s} score={row['score']} ticks={row['ticks']} boardings={row['boarded']}", flush=True
        )
    summary = dict(
        weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
        rules=6,
        interval=agent.decision_ticks,
        mean=statistics.mean(r["score"] for r in reports),
        median=statistics.median(r["score"] for r in reports),
        n=len(reports),
        episodes=reports,
    )
    # The certification verifier compares each episode field with Rust's output.
    if controls:
        summary.update(control_summary([{"controls": m.report()} for m in metrics]))
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("weights", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--seeds", required=True, help="comma-separated seeds or half-open start:end")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--auditor", type=Path, default=Path("target/release/examples/london_audit"))
    c = ap.parse_args()
    ss = (
        list(range(*map(int, c.seeds.split(":"))))
        if ":" in c.seeds
        else list(map(int, c.seeds.split(",")))
    )
    if not ss or len(set(ss)) != len(ss):
        ap.error("distinct seeds required")
    torch.set_num_threads(1)
    print("mean", audit(c.weights, c.output, ss, c.workers, c.auditor.resolve())["mean"])
