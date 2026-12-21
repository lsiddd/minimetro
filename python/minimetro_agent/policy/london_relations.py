"""Relation-aware attention using rail topology and the visible passenger destinations."""

import zlib
from collections import OrderedDict
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from threading import Lock

import numpy as np
import torch
from torch import nn

from minimetro_agent.engine.native import native_module

from .london_attention import IDX, LondonAttention
from .london_links import _segments

_TRANSFER_BINS = np.eye(4, dtype=np.float32)


def public_relations(frames, raw, *, topologies=None):
    """One directed feature vector for every query-key pair of public entities."""
    batch, count = raw.shape[:2]
    # The caller may reorder station tokens. Resolve rails through the frame's
    # public station indices; neither station IDs nor seed numbers are features.
    rails = np.zeros((batch, count, count, 2), np.float32)
    for i, f in enumerate(frames):
        graph = topologies.get(id(f)) if topologies else None
        end = 1 + f.ns + f.nl
        if graph is not None and graph.rails is not None:
            rails[i, 1:end, 1:end] = graph.rails
            continue
        for j, route in enumerate(f.routes):
            if len(route.positions) < 2:
                continue
            closed = f.public["lines"][j]["closed"]
            for _, a, b in route.segments(closed):
                rails[i, a + 1, b + 1, 0] = rails[i, b + 1, a + 1, 0] = 1
            if not closed and route.ends:
                line = 1 + f.ns + j
                ends = 1 + np.asarray(route.ends)
                rails[i, line, ends, 1] = rails[i, ends, line, 1] = 1
        if graph is not None:
            mask = rails[i, 1:end, 1:end].copy()
            mask.flags.writeable = False
            graph.rails = mask
    travelers = raw[:, :, 1] + raw[:, :, 3]
    physical = travelers[:, :, None] * travelers[:, None, :]
    coordinates = raw[:, :, 24:26]
    delta = (coordinates[:, None, :, :] - coordinates[:, :, None, :]) * physical[..., None]
    demand = (raw[:, :, 14:24] * travelers[..., None]) @ (
        raw[:, :, 4:14] * raw[:, :, 1:2]
    ).transpose(1, 2)
    membership = raw[:, :, 34:41]
    common_line = (membership @ membership.transpose(1, 2)).clamp_max(1)
    return torch.cat(
        (
            delta,
            delta.norm(dim=-1, keepdim=True),
            demand[..., None],
            demand.transpose(1, 2)[..., None],
            common_line[..., None],
            torch.from_numpy(rails).to(raw.device),
        ),
        dim=-1,
    )


class LondonRelationAttention(LondonAttention):
    def __init__(self, width=64, heads=4, depth=2, legality=False):
        super().__init__(width, heads, depth, legality)
        self.config["relations"] = True
        self.relation_bias = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, heads))
        self.relation_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.relation_readout = nn.Linear(width, 1, bias=False)
        self.relation_summary = nn.Linear(width, width, bias=False)
        self.relation_gate = nn.Parameter(torch.zeros(width))

    def transfer_spatial_weights(self, weights):
        missing, extra = self.load_state_dict(weights, strict=False)
        if extra or not missing or any(not k.startswith("relation_") for k in missing):
            raise ValueError("incomplete spatial parent or unexpected relation weights")

    def encode(self, frames):
        z, raw = super().encode(frames)
        bias = self.relation_bias(public_relations(frames, raw)).permute(0, 3, 1, 2)
        padding = raw[:, :, :4].sum(-1) == 0
        bias = bias.masked_fill(padding[:, None, None, :], float("-inf"))
        extra = self.relation_attention(z, z, z, attn_mask=bias.flatten(0, 1), need_weights=False)[
            0
        ]
        weights = self.relation_readout(z + extra).squeeze(-1)
        stations = raw[:, :, 1].bool()
        weights = weights.masked_fill(~stations, float("-inf"))
        weights = weights.masked_fill(~stations.any(dim=1, keepdim=True), 0.0)
        weights = weights.softmax(dim=1) * stations
        summary = self.relation_summary((weights[..., None] * extra).sum(1))
        extra = extra + raw[:, :, :1] * summary[:, None, :]
        return z + self.relation_gate.tanh() * extra, raw


@lru_cache(maxsize=512)
def _stop_features(glyphs, closed):
    """Distances to each visible shape depend only on this line's ordered stops."""
    count = len(glyphs)
    result = np.full((count, 11), -1, np.float32)
    for i, glyph in enumerate(glyphs):
        if glyph is None:
            continue
        result[i, 0] = (i + 1) / count
        distances = result[i, 1:]
        for direction in (-1, 1):
            for d in range(count):
                k = i + direction * d
                if not closed and not 0 <= k < count:
                    break
                shape = glyphs[k % count]
                if shape is None:
                    break
                if distances[shape] < 0 or d / 12 < distances[shape]:
                    distances[shape] = d / 12
    result.flags.writeable = False
    return result


def _rail_features(points, shapes, routes, *, tracks=None):
    if tracks is None:
        tracks = native_module().public_london_tracks_batch([(points, routes)])[0]
    matrix, legs = tracks
    n = len(points)
    data = np.zeros((n + len(routes), n + len(routes), 27), np.float32)
    if n:
        direct, tunnel, travel, changes = (
            np.frombuffer(matrix, np.float32).reshape(n, n, 4).transpose(2, 0, 1)
        )
        data[:n, :n, 0] = direct / 10
        data[:n, :n, 1] = tunnel
        data[:n, :n, 2] = np.maximum(0, travel) / 60
        # The native unreachable marker (-1) indexes the last bin.
        data[:n, :n, 3:7] = _TRANSFER_BINS[changes.clip(-1, 2).astype(int)]
    times = {}
    for line, a, b, normal, fast, crosses in legs:
        times[line, a, b] = times[line, b, a] = (normal, fast)
        data[a, b, 7 + line] = data[b, a, 7 + line] = 1
        data[a, b, 25:27] = data[b, a, 25:27] = normal / 10, crosses
    for line, (stops, closed, _) in enumerate(routes):
        glyphs = tuple(None if stop is None else shapes[stop] for stop in stops)
        for a, fields in zip(stops, _stop_features(glyphs, closed), strict=True):
            if a is not None:
                data[n + line, a, 14:25] = data[a, n + line, 14:25] = fields
    data.flags.writeable = False
    return data, times


def _itinerary(f, times, line, a, b):
    """Keep travel time on return legs without overwriting a station's first arrival."""
    stops = f.routes[line].positions
    closed = f.public["lines"][line]["closed"]
    count = len(stops)
    k = stops.index(b)
    direction = 1 if stops[(k - 1) % count] == a else -1
    visited = set()
    result = []
    duration = (0.0, 0.0)
    for _ in range(count if closed else 2 * count):
        result.append((duration, b if b not in visited else None))
        visited.add(b)
        if len(visited) == count:
            break
        if not closed and not 0 <= k + direction < count:
            direction = -direction
        k = (k + direction) % count
        c = stops[k]
        duration = times.get((line, b, c))
        if duration is None:
            break
        b = c
    return tuple(result)


def _arrivals(f, data, graph):
    index = {s["id"]: i for i, s in enumerate(f.public["stations"])}
    for j, train in enumerate(f.public["trains"]):
        state = train.get("service")
        if not state or not state["active"] or state["retired_track"]:
            continue
        key = train["line"], index.get(state["from"]), index.get(state["to"])
        path = graph.itineraries.get(key)
        if path is None:
            if key not in graph.times:
                continue
            path = _itinerary(f, graph.times, *key)
            graph.itineraries[key] = path
        row = f.ns + f.nl + j
        eta = state["eta"]
        speed_class = int(train.get("shinkansen", False))
        for duration, stop in path:
            eta += duration[speed_class]
            if stop is not None:
                data[row, stop, 27] = eta / 60
                data[row, stop, 28] = 1


RELATION_DIM = 8 + 29 + 2


@dataclass
class _RailTopology:
    data: np.ndarray
    times: dict
    itineraries: dict = field(default_factory=dict)
    links: tuple[bool, np.ndarray, np.ndarray] | None = None
    rails: np.ndarray | None = None

    @cached_property
    def packed(self):
        return zlib.compress(self.data.data, level=1)


_topologies: OrderedDict[tuple, _RailTopology] = OrderedDict()
_cache_lock = Lock()


def _topology(f):
    points = tuple((s["x"], s["y"]) for s in f.public["stations"])
    shapes = tuple(IDX[s["shape"].lower()] for s in f.public["stations"])
    active = {
        t["line"]
        for t in f.public["trains"]
        if t.get("service", {}).get("active", True)
        and not t.get("service", {}).get("retired_track", False)
    }
    routes = tuple(
        (tuple(route.positions), f.public["lines"][j]["closed"], j in active)
        for j, route in enumerate(f.routes)
    )
    return points, shapes, routes


def prepare_rail_features(frames):
    """Evaluate each distinct missing public topology once across the active cities."""
    keys = {id(f): _topology(f) for f in frames if f.rail_features is None}
    if not keys:
        return {}
    with _cache_lock:
        graphs = {key: _topologies[key] for key in keys.values() if key in _topologies}
        for key in graphs:
            _topologies.move_to_end(key)
    missing = [key for key in dict.fromkeys(keys.values()) if key not in graphs]
    if missing:
        requests = [(points, routes) for points, _, routes in missing]
        tracks = native_module().public_london_tracks_batch(requests)
        fresh = {
            key: _RailTopology(*_rail_features(*key, tracks=result))
            for key, result in zip(missing, tracks, strict=True)
        }
        graphs.update(fresh)
        with _cache_lock:
            _topologies.update(fresh)
            while len(_topologies) > 192:
                _topologies.popitem(last=False)
    return {i: graphs[key] for i, key in keys.items()}


def rail_relations(frames, raw, *, retain=False):
    graphs = prepare_rail_features(frames)
    output = np.zeros((*raw.shape[:2], raw.size(1), RELATION_DIM), np.float32)
    extra = output[..., 8:-2]
    for i, f in enumerate(frames):
        size = f.ns + f.nl
        data = extra[i, 1 : len(f.x), 1 : len(f.x)]
        arrivals = data[size:, : f.ns, 27:]
        if f.rail_features is not None:
            packed, times = f.rail_features
            data[:size, :size, :27] = np.frombuffer(zlib.decompress(packed), np.float32).reshape(
                size, size, 27
            )
            if f.nt:
                arrivals[:] = np.frombuffer(zlib.decompress(times), np.float32).reshape(
                    arrivals.shape
                )
        else:
            graph = graphs[id(f)]
            if graph.links is None:
                ids, shapes = _segments(f, ordered=True)
                ids.flags.writeable = shapes.flags.writeable = False
                graph.links = True, ids, shapes
            f.link_features = graph.links
            data[:size, :size, :27] = graph.data
            if f.nt:
                _arrivals(f, data, graph)
            if retain and f.retain_for_replay:
                f.rail_features = graph.packed, zlib.compress(arrivals.tobytes(), level=1)
        if f.nt:
            data[: f.ns, size:, 27:] = arrivals.transpose(1, 0, 2)
    base = public_relations(frames, raw, topologies=graphs)
    weighted = base[..., 3] * (raw[..., 27] * raw[..., 1])[:, :, None]
    result = torch.from_numpy(output)
    result[..., :8] = base
    result[..., -2] = weighted
    result[..., -1] = weighted.transpose(1, 2)
    return result
