"""Bounded, episode-aligned public replay with checkpoint-owned compressed bytes.

Only complete real transitions are serialized. Recurrent states are rebuilt with
current parameters, never restored from behavior-policy hidden tensors. Catalogs
and behavior likelihoods survive exactly, including temporary rejection masks.
"""

import json
import random
import zlib
from collections import deque
from typing import TypedDict

from minimetro_agent.contracts import public_observation, rejected
from minimetro_agent.features.history import transition_context


def following_context(before, candidate, after, outcomes, ticks):
    return {
        "schema_version": 2,
        "transition": transition_context(before, candidate, after, outcomes, ticks),
        "previous_observation": before,
        "previous_candidate": candidate,
    }


class CompressedEpisode(TypedDict):
    data: bytes
    count: int
    raw_bytes: int


class EpisodeReplay:
    def __init__(self, *, capacity=50000, max_bytes=1024**3, ensemble_size=3, seed=0):
        self.capacity, self.max_bytes, self.ensemble_size = capacity, max_bytes, ensemble_size
        self.rng = random.Random(seed)
        self.episodes: deque[CompressedEpisode] = deque()
        self.transitions = self.bytes = self.seen = self.dropped = 0

    def append(self, trace, metric):
        if not trace:
            return 0
        observations = [public_observation(row["observation"]) for row in trace]
        observations.append(public_observation(trace[-1]["next_observation"]))
        # Collector prefixes always start at the episode boundary. A fragment
        # cannot supply an honest recurrent history and is explicitly rejected.
        first_context = trace[0]["decision"].training["context"]
        if (
            isinstance(first_context, dict)
            and first_context.get("previous_observation") is not None
        ):
            raise ValueError("replay requires a true episode boundary")
        records = []
        for index, row in enumerate(trace):
            if public_observation(row["next_observation"]) != observations[index + 1]:
                raise ValueError("noncontiguous replay trajectory")
            behavior = row["decision"].training
            catalog = behavior["catalog"]
            selected = behavior["action_index"]
            if not 0 <= selected < len(catalog):
                raise ValueError("replay action index is outside its behavior catalog")
            records.append(
                {
                    "catalog": catalog,
                    "action_index": selected,
                    "log_probability": float(behavior["log_probability"]),
                    "exploration": float(behavior.get("exploration", 0)),
                    "reward": float(row["reward"]),
                    "executed_ticks": int(row["executed_ticks"]),
                    "outcomes": row["outcomes"],
                    "terminal": bool(observations[index + 1].get("terminal")),
                    "truncated": bool(index == len(trace) - 1 and metric.get("truncated")),
                }
            )
        mask = [self.rng.random() < 0.8 for _ in range(self.ensemble_size)]
        if not any(mask):
            mask[self.rng.randrange(self.ensemble_size)] = True
        data = {"observations": observations, "records": records, "ensemble_mask": mask}
        raw = json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
        blob = zlib.compress(raw, level=1)
        count = len(records)
        self.seen += count
        if count > self.capacity or len(blob) > self.max_bytes:
            self.dropped += count
            return count
        self.episodes.append({"data": blob, "count": count, "raw_bytes": len(raw)})
        self.transitions += count
        self.bytes += len(blob)
        while self.transitions > self.capacity or self.bytes > self.max_bytes:
            old = self.episodes.popleft()
            self.transitions -= old["count"]
            self.bytes -= len(old["data"])
        return count

    @staticmethod
    def decode(episode):
        data = json.loads(zlib.decompress(episode["data"]))
        observations = data["observations"]
        rows, context = [], [0.0] * 32
        for index, record in enumerate(data["records"]):
            before, after = observations[index : index + 2]
            candidate = record["catalog"][record["action_index"]]
            next_context = following_context(
                before, candidate, after, record["outcomes"], record["executed_ticks"]
            )
            rows.append(
                {
                    **record,
                    "observation": before,
                    "next_observation": after,
                    "candidate": candidate,
                    "context": context,
                    "next_context": next_context,
                    "accepted": not rejected(record["outcomes"]),
                    "acceptance_known": record["outcomes"] is not None,
                    "ensemble_mask": data["ensemble_mask"],
                }
            )
            context = next_context
        return rows

    def sample(self, count, length):
        if not self.transitions:
            return []
        episodes = list(self.episodes)
        decoded, chunks = {}, []
        # Uniform over transition roots, not episodes or padded sequence positions.
        for _ in range(count):
            position = self.rng.randrange(self.transitions)
            for index, episode in enumerate(episodes):
                if position < episode["count"]:
                    break
                position -= episode["count"]
            if index not in decoded:
                decoded[index] = self.decode(episode)
            trace = decoded[index]
            chunks.append(
                {"trace": trace, "start": position, "items": trace[position : position + length]}
            )
        return chunks

    def state_dict(self):
        return {
            "schema_version": 1,
            "episodes": list(self.episodes),
            "seen": self.seen,
            "dropped": self.dropped,
            "rng": self.rng.getstate(),
            "capacity": self.capacity,
            "max_bytes": self.max_bytes,
            "ensemble_size": self.ensemble_size,
        }

    def load_state_dict(self, state):
        if state.get("schema_version") != 1:
            raise ValueError("unsupported replay schema")
        for name in ("capacity", "max_bytes", "ensemble_size"):
            if state[name] != getattr(self, name):
                raise ValueError(f"replay configuration differs at {name}")
        episodes = deque(state["episodes"])
        count = sum(row["count"] for row in episodes)
        size = sum(len(row["data"]) for row in episodes)
        if count > self.capacity or size > self.max_bytes:
            raise ValueError("checkpoint replay exceeds configured limits")
        self.episodes, self.transitions, self.bytes = episodes, count, size
        self.seen, self.dropped = state["seen"], state["dropped"]
        self.rng.setstate(state["rng"])
