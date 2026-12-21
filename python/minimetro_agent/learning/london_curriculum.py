"""Start some training games at real prefixes from this policy's own experience."""

import gzip
import json
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

from minimetro_agent.policy.london_attention import frame, to_plan
from minimetro_agent.policy.london_control_actions import control_ticks


@dataclass(frozen=True)
class Root:
    seed: int
    length: int
    tick: int
    score: int
    path: Path


class PrefixArchive:
    def __init__(self, directory, bin_ticks=8000, per_bin=24):
        self.directory = directory
        directory.mkdir()
        self.bin_ticks = bin_ticks
        self.roots = defaultdict(lambda: deque(maxlen=per_bin))

    def add(self, seed, episode):
        if seed < 4_000_000:
            raise ValueError("archive requires training seeds")
        roots = []
        steps = []
        last = 1
        for (snapshot, action, *_), following in zip(episode, episode[1:]):
            nxt = following[0]
            o = nxt.public
            bucket = o["tick"] // self.bin_ticks
            steps.append(
                dict(
                    plan=to_plan(snapshot.public, action),
                    **(
                        {"advance": control_ticks(action)}
                        if snapshot.edits_left is not None
                        else {}
                    ),
                    accepted=not bool(nxt.x[0, 41]),
                    tick=o["tick"],
                    score=o["score"],
                )
            )
            if bucket > last:
                roots.append((bucket, len(steps), o["tick"], o["score"]))
                last = bucket
        if not roots:
            return
        path = self.directory / f"{seed}.json.gz"
        path.write_bytes(
            gzip.compress(
                json.dumps(steps[: roots[-1][1]], separators=(",", ":")).encode(), mtime=0
            )
        )
        for bucket, length, tick, score in roots:
            self.roots[bucket].append(Root(seed, length, tick, score, path))

    def sample(self, count, rng):
        chosen = []
        excluded = set()
        buckets = list(self.roots)
        for _ in range(count):
            buckets = [b for b in buckets if any(v.seed not in excluded for v in self.roots[b])]
            if not buckets:
                break
            b = int(rng.choice(buckets))
            v = [v for v in self.roots[b] if v.seed not in excluded]
            root = v[int(rng.integers(len(v)))]
            excluded.add(root.seed)
            chosen.append(root)
        return chosen


def replay_prefixes(batch, obs, histories, starts, interval, remember=None):
    if not starts:
        return obs
    # Recreate the complete engine, including its natural RNG, by using ordinary
    # public actions from the original fresh city. Queues and resources are never set.
    transcripts = {
        i: json.loads(gzip.decompress(root.path.read_bytes()))[: root.length]
        for i, root in enumerate(starts)
        if root is not None
    }
    for k in range(max((len(t) for t in transcripts.values()), default=0)):
        active = [i for i, t in transcripts.items() if k < len(t)]
        orders = [transcripts[i][k] for i in active]
        timed = "advance" in orders[0]
        result = batch.step_active(
            active,
            [r["plan"] for r in orders],
            [r.get("advance", interval) for r in orders],
            **({"events": True, "controls": True} if timed else {}),
        )
        for j, (i, expected) in enumerate(zip(active, orders)):
            n = result["observations"][j]
            ok = result["outcomes"][j]["accepted"]
            if n["terminal"] or (ok, n["tick"], n["score"]) != (
                expected["accepted"],
                expected["tick"],
                expected["score"],
            ):
                raise ValueError(f"archived game diverged at slot {i} step {k}")
            if remember is not None:
                remember(frame(obs[i], histories[i]))
            histories[i].observe(obs[i]["tick"], expected["plan"], ok)
            obs[i] = n
    return obs
