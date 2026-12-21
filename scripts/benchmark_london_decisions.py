"""Compare the full PPO decoder and the action-only path on recorded development games."""

import argparse
import gzip
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from minimetro_agent.engine.native import native_module
from minimetro_agent.policy.loading import load_policy
from minimetro_agent.policy.london_attention import History, frame, frozen_decisions, to_plan
from minimetro_agent.policy.london_control_actions import control_ticks


def compare(weights, transcripts):
    policy, _ = load_policy(weights)
    model = policy.model
    temperature = policy.temperature
    all_rows = []
    for index, path in enumerate(transcripts):
        t = json.loads(gzip.decompress(path.read_bytes()))
        batch = native_module().SimBatch([t["seed"]], 1, "London")
        if t["interval"] != policy.decision_ticks:
            raise ValueError("command interval differs from checkpoint")
        history = getattr(model, "new_history", History)()
        controls = policy.event_clock
        stream = np.random.default_rng(model.evaluation_rng)
        totals = [0.0, 0.0]
        kinds = Counter()
        try:
            o = batch.observe_objects(controls=controls)[0]
            for k, step in enumerate(t["steps"]):
                f = frame(o, history)
                u = stream.random((1, 6)) if temperature else None
                ans = [None, None]
                for m in ((0, 1), (1, 0))[(k + index) % 2]:
                    start = time.process_time()
                    ans[m] = frozen_decisions(model, [f], u, temperature, actions_only=bool(m))[0]
                    totals[m] += time.process_time() - start
                if not torch.equal(ans[0], ans[1]):
                    raise ValueError(f"action tensor differs on {t['seed']} at {o['tick']}")
                act = ans[0][0].tolist()
                plan = to_plan(o, act)
                if plan != step["plan"]:
                    raise ValueError(f"recording differs on {t['seed']} at {o['tick']}")
                ticks = control_ticks(act) if controls else t["interval"]
                if controls and ticks != step["advance"]:
                    raise ValueError("recorded advance differs from the policy clock")
                r = batch.step_active([0], [plan], [ticks], controls=controls, events=controls)
                n = r["observations"][0]
                ok = r["outcomes"][0]["accepted"]
                if (ok, n["tick"], n["score"]) != (step["accepted"], step["tick"], step["score"]):
                    raise ValueError("simulator replay diverged")
                history.observe(o["tick"], plan, ok)
                kinds[act[0]] += 1
                o = n
            if not o["terminal"]:
                raise ValueError("incomplete fixture")
        finally:
            batch.close()
        row = dict(
            seed=t["seed"],
            score=o["score"],
            decisions=len(t["steps"]),
            families=dict(kinds),
            full_cpu_seconds=totals[0],
            action_only_cpu_seconds=totals[1],
        )
        print(row, flush=True)
        all_rows.append(row)
    return all_rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("transcripts", type=Path, nargs="+")
    c = p.parse_args()
    torch.set_num_threads(1)
    rows = compare(c.checkpoint, c.transcripts)
    base = sum(r["full_cpu_seconds"] for r in rows)
    updated = sum(r["action_only_cpu_seconds"] for r in rows)
    c.output.write_text(
        json.dumps(
            dict(
                method="CPU process seconds per decoder, alternating measurement order; every action tensor and recorded public plan must agree",
                full_cpu_seconds=base,
                action_only_cpu_seconds=updated,
                reduction=1 - updated / base,
                episodes=rows,
            ),
            indent=2,
        )
        + "\n"
    )
