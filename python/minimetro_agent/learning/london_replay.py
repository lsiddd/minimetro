"""Bounded self-play generations with one copy of each recurrent observation."""

import json
from base64 import b64decode, b64encode
from bisect import bisect_right
from dataclasses import dataclass

import numpy as np
import torch

from minimetro_agent.policy.london_attention import D, Frame
from minimetro_agent.policy.london_memory import CONTEXT, WINDOW, EntityStep
from minimetro_agent.policy.london_visible_routes import VisibleRoute


@dataclass(slots=True)
class Label:
    actions: np.ndarray
    policy: np.ndarray
    value_target: np.ndarray
    pressure_target: np.ndarray | None
    survival_target: float
    full: bool


def _encode(data):
    return b64encode(data).decode("ascii")


def _record(f, action, result):
    key = ("london-search", True)
    support = np.stack([f.legal[key][tuple(a)] for a in result.actions])
    return json.dumps(
        dict(
            ns=f.ns,
            nt=f.nt,
            routes=[r.positions for r in f.routes],
            closed=[line["closed"] for line in f.public["lines"]],
            cars=[(t["carriages"], t["passengers"]) for t in f.public.get("trains", ())],
            rail=[_encode(b) for b in f.rail_features],
            masks=_encode(np.packbits(support, axis=0)),
            width=support.shape[-1],
            action=list(map(int, action)),
            candidates=result.actions.tolist(),
            policy=result.policy.tolist(),
            value=result.value_target.tolist(),
            survival=result.survival_target,
            full=result.full,
            pressure=None if result.pressure_target is None else result.pressure_target.tolist(),
        ),
        separators=(",", ":"),
    ).encode()


class Episode:
    def __init__(self, state):
        self.state = state
        self.features = state["features"].numpy()
        self.offsets = state["offsets"].numpy()
        self.records = memoryview(state["records"].numpy())
        self.keys = [dict(zip(row, range(len(row)), strict=True)) for row in state["keys"]]
        self.nbytes = self.features.nbytes + self.offsets.nbytes + self.records.nbytes

    @classmethod
    def pack(cls, episode):
        keys: dict[tuple, int] = {}
        offsets, features = [], []
        records = bytearray()
        start = 0
        for f, action, result in episode:
            step = f.memory[-1]
            rows = tuple(step.rows)
            offsets.append((start, len(records), keys.setdefault(rows, len(keys))))
            features.append(np.concatenate((step.raw, step.feedback, step.hidden), axis=1))
            records.extend(_record(f, action, result))
            start += len(rows)
        offsets.append((start, len(records), 0))
        return cls(
            dict(
                features=torch.from_numpy(np.concatenate(features)),
                keys=list(keys),
                offsets=torch.tensor(offsets, dtype=torch.long),
                records=torch.frombuffer(records, dtype=torch.uint8),
            )
        )

    def __len__(self):
        return len(self.offsets) - 1

    def __getitem__(self, i):
        memory = []
        for j in range(max(0, i - WINDOW), i + 1):
            start, _, k = self.offsets[j]
            x = self.features[start : self.offsets[j + 1, 0]]
            memory.append(
                EntityStep(self.keys[k], x[:, :D], x[:, D : D + CONTEXT], x[:, D + CONTEXT :])
            )
        item = json.loads(bytes(self.records[self.offsets[i, 1] : self.offsets[i + 1, 1]]))
        routes = [
            VisibleRoute(
                r, [v for v in r if v is not None], [v for v in r[:1] + r[-1:] if v is not None]
            )
            for r in item["routes"]
        ]
        public = dict(
            lines=[dict(closed=v) for v in item["closed"]],
            trains=[dict(carriages=n, passengers=p) for n, p in item["cars"]],
        )
        candidates = np.asarray(item["candidates"], np.int64)
        packed = np.frombuffer(b64decode(item["masks"]), np.uint8).reshape(-1, 6, item["width"])
        masks = np.unpackbits(packed, axis=0, count=len(candidates)).view(bool)
        legal = {("london-search", True): dict(zip(map(tuple, candidates), masks, strict=True))}
        f = Frame(
            x=memory[-1].raw,
            ns=item["ns"],
            nl=len(routes),
            nt=item["nt"],
            routes=routes,
            sources=[],
            offers=[],
            locomotives=0,
            carriages=0,
            interchanges=0,
            upgraded=np.empty(0, bool),
            public=public,
            blocked=frozenset(),
            memory=tuple(memory),
            legal=legal,
            rail_features=(b64decode(item["rail"][0]), b64decode(item["rail"][1])),
        )
        return (
            f,
            item["action"],
            Label(
                candidates,
                np.asarray(item["policy"]),
                np.asarray(item["value"]),
                None if item["pressure"] is None else np.asarray(item["pressure"], np.float32),
                item["survival"],
                item["full"],
            ),
        )


class ReplayWindow:
    def __init__(self, state=(), limit=20, max_bytes=768 * 1024**2):
        self.limit, self.max_bytes = limit, max_bytes
        self.episodes = [(k, Episode(v)) for k, v in state]
        self._index()

    def _index(self):
        self.nbytes = sum(ep.nbytes for _, ep in self.episodes)
        while self.episodes and self.nbytes > self.max_bytes:
            _, old = self.episodes.pop(0)
            self.nbytes -= old.nbytes
        self.ends = np.cumsum([len(ep) for _, ep in self.episodes]).tolist()
        self.size = self.ends[-1] if self.ends else 0

    def extend(self, k, episodes):
        self.episodes = [(g, ep) for g, ep in self.episodes if g > k - self.limit]
        for ep in episodes:
            self.episodes.append((k, Episode.pack(ep)))
            self._index()

    def __getitem__(self, i):
        j = bisect_right(self.ends, i)
        return self.episodes[j][1][i - (self.ends[j - 1] if j else 0)]

    def state_dict(self):
        return [(k, ep.state) for k, ep in self.episodes]
