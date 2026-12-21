"""Transformer policy over the visible London map and legal command operands."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from minimetro_agent.contracts import Action
from minimetro_agent.engine.native import native_module
from minimetro_agent.features.graph import SHAPES

from .london_route_edits import (
    INSERT_STOP,
    MOVE_ON_ROUTE,
    REMOVE_STOP,
    STOCK_ON_ROUTE,
    SWITCH_LOOP,
    neighboring_stations,
    route_edit_plan,
)
from .london_visible_routes import VisibleRoute

D = 52
WAIT, STOCK, MOVE, EXTEND, PIVOT, CARRIAGE, INTERCHANGE, UPGRADE = range(8)
OFFERS = ("line", "carriage", "tunnels", "interchange", "locomotives", "shinkansen")
IDX = {s: i for i, s in enumerate(SHAPES)}


def plan_key(plan):
    return tuple(
        tuple(sorted((k, tuple(v) if isinstance(v, list) else v) for k, v in cmd.items()))
        for cmd in plan["actions"]
    )


@dataclass
class History:
    line: dict = field(default_factory=dict)
    train: dict = field(default_factory=dict)
    pickup: dict = field(default_factory=dict)
    refused: bool = False
    blocked: dict = field(default_factory=dict)
    orders: list = field(default_factory=list)

    def observe(self, tick, plan, ok):
        self.refused = not ok
        actions = plan["actions"]
        if actions and actions[0]["type"] != "wait":
            edit: Action = next((c for c in actions if c["type"] == "set_line"), {})
            slot = next(
                (c for c in actions if c["type"] in ("deploy_train_at", "move_train_to")),
                actions[-1],
            )
            stops = edit.get("stops", ())
            role = {
                "deploy_train_at": 0,
                "move_train_to": 1,
                "set_line": 2,
                "attach_carriage": 3,
                "attach_carriage_to": 3,
                "install_interchange": 4,
                "choose_upgrade": 5,
            }.get(slot["type"], 6)
            a = slot.get("to", slot.get("station", stops[0] if stops else None))
            b = slot.get("from", stops[-1] if stops else None)
            self.orders.append(
                (int(tick), role, bool(ok), slot.get("line"), a, b, slot.get("train"), len(stops))
            )
            del self.orders[:-12]
        self.blocked = {k: when for k, when in self.blocked.items() if tick - when < 420}
        if not ok:
            self.blocked[plan_key(plan)] = tick
        if ok:
            for c in plan["actions"]:
                if "line" in c:
                    self.line[c["line"]] = tick
                if "train" in c:
                    self.train[c["train"]] = tick
                if "to" in c:
                    self.pickup[c["to"]] = tick


@dataclass
class Frame:
    x: np.ndarray
    ns: int
    nl: int
    nt: int
    routes: list[VisibleRoute]
    sources: list
    offers: list
    locomotives: int
    carriages: int
    interchanges: int
    upgraded: np.ndarray
    public: dict
    blocked: frozenset
    orders: tuple = ()
    legal: dict = field(default_factory=dict)
    move_context: tuple | None = None
    edits_left: int | None = None
    link_features: tuple[bool, np.ndarray, np.ndarray] | None = None
    memory: tuple = ()
    rail_features: tuple[bytes, bytes] | None = None
    retain_for_replay: bool = True


def frame(o, h):
    if o["rules_version"] != 6 or o["map"] != "London" or o["mode"] != "Normal":
        raise ValueError("attention policy expects London Normal, rules v6")
    stations, lines, trains = o["stations"], o["lines"], o["trains"]
    s, line_count, t = map(len, (stations, lines, trains))
    a = np.zeros((1 + s + line_count + t, D), np.float32)
    tick = o["tick"]
    stock = o["stock"]
    index = {v["id"]: i for i, v in enumerate(stations)}
    routes = [VisibleRoute.from_ids(row["stops"], index) for row in lines]
    sources = [v["line"] for v in trains]
    fleet = np.bincount(sources, minlength=line_count)

    def age(d, k):
        return min(1.0, (tick - d[k]) / 600.0) if k in d else 1.0

    def configure(i, typ, x=0.0, y=0.0):
        v = a[i]
        v[typ] = 1.0
        v[24:26] = (x / 550.0, y / 550.0)
        return v

    g = configure(0, 0)
    g[26:34] = [
        s / 32,
        line_count / 7,
        t / 9,
        stock["locomotives"] / 5,
        stock["carriages"] / 4,
        stock["tunnels"] / 5,
        stock["interchanges"] / 3,
        min(2.0, tick / 65000),
    ]
    g[41] = float(h.refused)
    offers = [OFFERS.index(n.lower()) if n.lower() in OFFERS else 5 for n in o["upgrade_offers"]]
    for k in offers:
        g[45 + k] = 1.0
    upgraded = np.zeros(s, bool)
    for i, st in enumerate(stations):
        v = configure(1 + i, 1, st["x"], st["y"])
        v[4 + IDX[st["shape"].lower()]] = 1.0
        for sh in st["queue"]:
            v[14 + IDX[sh.lower()]] += 1.0 / 6
        v[26:31] = (
            len(st["queue"]) / 8,
            st["pressure"],
            st["interchange"],
            age(h.pickup, st["id"]),
            1.0 / (1.05 - st["pressure"]) / 20,
        )
        upgraded[i] = st["interchange"]
    for j, r in enumerate(routes):
        v = configure(1 + s + j, 2)
        v[34 + j] = 1.0
        count = len(r.positions)
        v[26:31] = (count / 12, fleet[j] / 4, age(h.line, j), lines[j]["closed"], count == 0)
        if r.visible:
            ids = np.asarray(r.visible) + 1
            members = a[ids]
            v[4:26] = members[:, 4:26].sum(axis=0)
            v[4:14] /= count
            v[14:24] /= 3
            v[24:26] /= len(ids)
            v[31] = members[:, 27].max()
            a[ids, 34 + j] = 1.0
            for i in r.ends:
                a[1 + i, 42] = 1.0
    for i, tr in enumerate(trains):
        v = configure(1 + s + line_count + i, 3, tr["x"], tr["y"])
        v[34 + tr["line"]] = 1.0
        v[26:31] = (
            sum(map(len, tr["passengers"])) / 6,
            tr["carriages"] / 4,
            math.cos(tr["angle"]),
            math.sin(tr["angle"]),
            age(h.train, tr["id"]),
        )
        for car in tr["passengers"]:
            for sh in car:
                v[14 + IDX[sh.lower()]] += 1.0 / 6
    result = Frame(
        a,
        s,
        line_count,
        t,
        routes,
        sources,
        offers,
        stock["locomotives"],
        stock["carriages"],
        stock["interchanges"],
        upgraded,
        o,
        frozenset(k for k, when in h.blocked.items() if tick - when < 420),
        tuple(h.orders),
        move_context=h.capture(o) if hasattr(h, "capture") else None,
    )
    if hasattr(h, "enrich"):
        h.enrich(result)
    return result


def potential(f):
    # Bounded, public service potential. It is zero after a terminal transition.
    s, line_count = f.ns, f.nl
    a = f.x
    onboard = sum(a[1 + s + line_count :, 26]) * 6
    reachable = np.zeros((s, 10), bool)
    for j, r in enumerate(f.routes):
        if j in f.sources and r.visible:
            ids = np.asarray(r.visible)
            reachable[ids] |= a[1 + ids, 4:14].sum(axis=0) > 0
    return 0.5 * float(onboard) + 0.15 * float((reachable * a[1 : 1 + s, 14:24]).sum() * 6)


@torch.no_grad()
def frozen_decisions(model, frames, uniforms=None, temperature=0.0, *, actions_only=False):
    """One city per forward pass, with the same tensor shapes as live desktop play."""
    if temperature and uniforms is None:
        raise ValueError("frozen sampling requires an episode random stream")
    was_training = model.training
    if was_training:
        model.eval()
    try:
        if len(frames) > 1 and hasattr(model, "prepare_frozen"):
            model.prepare_frozen(frames)
        results = [
            model.decide(
                [f],
                actions_only=actions_only,
                greedy=temperature == 0,
                temperature=temperature or 1.0,
                uniforms=None if uniforms is None else uniforms[i : i + 1],
            )
            for i, f in enumerate(frames)
        ]
        return tuple(torch.cat(t, dim=0) for t in zip(*results))
    finally:
        if was_training:
            model.train()


def select_operand(distribution, greedy, uniforms=None, head=0, temperature=1.0):
    if greedy:
        return distribution.logits.argmax(-1)
    if uniforms is None:
        return distribution.sample()
    if not temperature > 0:
        raise ValueError("sampling temperature must be positive")
    return inverse_cdf(distribution.logits, uniforms, head, temperature)


def frozen_operand(masked, greedy, uniforms, head, temperature):
    # Preserve Categorical rounding before argmax and inverse-CDF sampling.
    norm = masked - masked.logsumexp(dim=-1, keepdim=True)
    return norm.argmax(-1) if greedy else inverse_cdf(norm, uniforms, head, temperature)


def sample_operand(masked, uniforms=None, head=0, temperature=1.0):
    norm = masked - masked.logsumexp(dim=-1, keepdim=True)
    if torch.isnan(norm).any():
        raise ValueError("invalid categorical logits")
    prob = norm.softmax(-1)
    if uniforms is None:
        choice = torch.multinomial(prob, 1, replacement=True)
    else:
        sampling = prob if temperature == 1.0 else (norm / temperature).softmax(-1)
        choice = _quantile(sampling, uniforms, head).unsqueeze(1)
    terms = norm.clamp_min(torch.finfo(norm.dtype).min) * prob
    return choice.squeeze(1), norm.gather(-1, choice).squeeze(1), -terms.sum(-1)


def inverse_cdf(logits, uniforms, head, temperature):
    return _quantile(torch.softmax(logits / temperature, dim=-1), uniforms, head)


def _quantile(probabilities, uniforms, head):
    mass = probabilities.double().cumsum(dim=-1)
    # Normalize by the accumulated mass before inverse-CDF selection; zero-mass
    # padded choices and FP rounding must never become eligible.
    q = torch.as_tensor(uniforms[:, head], dtype=torch.float64) * mass[:, -1]
    return (mass <= q[:, None]).sum(-1).clamp_max(mass.shape[1] - 1)


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.n2 = nn.LayerNorm(d)
        self.attention = nn.MultiheadAttention(d, heads, dropout=0.0, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, d * 2), nn.GELU(), nn.Linear(d * 2, d))

    def forward(self, x, pad):
        z = self.n1(x)
        x = x + self.attention(z, z, z, key_padding_mask=pad, need_weights=False)[0]
        return x + self.ff(self.n2(x))


class EntityEncoder(nn.Module):
    update_encoder: Callable[[list[Frame]], tuple[torch.Tensor, torch.Tensor]] | None = None

    def __init__(self, width, heads, depth):
        super().__init__()
        if width % heads or depth < 1:
            raise ValueError("attention dimensions")
        d = width
        self.input: nn.Module = nn.Sequential(nn.Linear(D, d), nn.LayerNorm(d))
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(depth))
        self.norm: nn.Module = nn.LayerNorm(d)

    def encode(self, fs):
        z, raw = self._spatial_tokens(fs)
        return z.cpu(), raw

    def _spatial_tokens(self, fs):
        if self.update_encoder is not None:
            return self.update_encoder(fs)
        return self.encode_cpu(fs)

    def encode_cpu(self, fs):
        # During a gradient pass only, group the encoder rows by length to
        # reduce padding. All rows stay in the original optimizer mini-batch
        # and regain their original order ahead of the command and value heads.
        if self.training and torch.is_grad_enabled() and len(fs) >= 64:
            groups: dict[int, list[int]] = {}
            for i, f in enumerate(fs):
                groups.setdefault((len(f.x) - 1) // 8, []).append(i)
            if len(groups) > 1:
                n = max(len(f.x) for f in fs)
                order, features, inputs = [], [], []
                for indices in groups.values():
                    z, raw = self._encode_dense([fs[i] for i in indices])
                    extra = n - z.shape[1]
                    features.append(nn.functional.pad(z, (0, 0, 0, extra)) if extra else z)
                    inputs.append(nn.functional.pad(raw, (0, 0, 0, extra)) if extra else raw)
                    order.extend(indices)
                restore = torch.tensor(order).argsort()
                return torch.cat(features)[restore], torch.cat(inputs)[restore]
        return self._encode_dense(fs)

    def _encode_dense(self, fs):
        # CPU batching preserves ragged layouts. No entity number or seed enters the model.
        B = len(fs)
        N = max(len(f.x) for f in fs)
        x = np.zeros((B, N, D), np.float32)
        padding = np.ones((B, N), bool)
        for i, f in enumerate(fs):
            x[i, : len(f.x)] = f.x
            padding[i, : len(f.x)] = False
        raw = torch.from_numpy(x)
        pad = torch.from_numpy(padding)
        z = self.input(raw)
        for b in self.blocks:
            z = b(z, pad)
        return self.norm(z), raw


class LondonAttention(EntityEncoder):
    evaluation_temperature = 0.0
    evaluation_rng = 362983

    def __init__(self, width=64, heads=4, depth=2, legality=False):
        super().__init__(width, heads, depth)
        self.config = dict(width=width, heads=heads, depth=depth)
        self.legality = legality
        if legality:
            self.config["legality"] = True
        d = width
        self.family = nn.Linear(d, 8)
        self.kinds = nn.Embedding(8, d)
        self.offer = nn.Linear(d, len(OFFERS))
        self.value = nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, 1))
        self.q = nn.ModuleList(nn.Linear(d, d, bias=False) for _ in range(4))
        self.k = nn.ModuleList(nn.Linear(d, d, bias=False) for _ in range(4))
        self.ctx = nn.ModuleList(nn.Sequential(nn.Linear(2 * d, d), nn.Tanh()) for _ in range(4))
        self.pairs = nn.Sequential(nn.Linear(9, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.vehicle = nn.Sequential(nn.Linear(5, d // 2), nn.GELU(), nn.Linear(d // 2, 1))

    def _apply_pressure(
        self, z: torch.Tensor, raw: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return z, None

    def move_prior(self, fs, kind, line, origin, dest, tz, has_train) -> torch.Tensor | None:
        return None

    def decide(
        self,
        fs,
        actions=None,
        greedy=False,
        uniforms=None,
        temperature=1.0,
        behavior_temperature=1.0,
        actions_only=False,
        return_forecast=False,
    ):
        return self._decide_encoded(
            fs,
            *self.encode(fs),
            actions=actions,
            greedy=greedy,
            uniforms=uniforms,
            temperature=temperature,
            behavior_temperature=behavior_temperature,
            actions_only=actions_only,
            return_forecast=return_forecast,
        )

    def _decide_encoded(
        self,
        fs,
        z,
        raw,
        *,
        actions,
        greedy,
        uniforms,
        temperature,
        behavior_temperature,
        actions_only,
        return_forecast=False,
    ):
        """Decode spatial actions using the same encoding as any additional heads."""
        z, pressure = self._apply_pressure(z, raw)
        if return_forecast and (pressure is None or actions_only):
            raise ValueError("a training forecast requires a forecast head and a full decision")
        B = len(fs)
        if actions_only and (B != 1 or actions is not None or not (greedy or uniforms is not None)):
            raise ValueError("fast decisions require one frozen city and a fixed decoder")
        rows = torch.arange(B)
        device = z.device
        fixed = None if actions is None else torch.as_tensor(actions, dtype=torch.long)
        logp = z.new_zeros(B)
        entropy = z.new_zeros(B)
        chosen = []

        sample_training = (
            self.training
            and not actions_only
            and fixed is None
            and not greedy
            and uniforms is None
            and not torch.is_grad_enabled()
        )

        def draw(logits, ok, active, col):
            nonlocal logp, entropy
            if not active.all():
                ok = ok.clone()
                ok[~active] = False
                ok[~active, 0] = True
            if not ok.any(1).all():
                raise ValueError(("empty operand mask", col))
            masked = (logits / behavior_temperature).masked_fill(~ok, -1.0e9)
            if actions_only:
                a = frozen_operand(masked, greedy, uniforms, col, temperature)
            elif sample_training:
                a, lp, ent = sample_operand(masked)
                logp = logp + lp * active
                entropy = entropy + ent * active
            else:
                d = Categorical(logits=masked)
                a = (
                    fixed[:, col]
                    if fixed is not None
                    else select_operand(d, greedy, uniforms, col, temperature)
                )
                logp = logp + d.log_prob(a) * active
                entropy = entropy + d.entropy() * active
            if not ok[rows, a].all():
                raise ValueError(("unsupported stored choice", col))
            chosen.append(a)
            return a

        def tensor(a):
            return torch.as_tensor(a, device=device)

        ns = tensor([f.ns for f in fs])
        nl = tensor([f.nl for f in fs])
        nt = tensor([f.nt for f in fs])
        S = max(1, int(ns.max()))
        L = int(nl.max())
        T = max(1, int(nt.max()))
        ar = torch.arange

        def objects(offset, n):
            ids = (offset[:, None] + ar(n)[None]).clamp_max(z.shape[1] - 1)
            return z[rows[:, None], ids], raw[rows[:, None], ids]

        sz, sr = objects(torch.ones(B, dtype=torch.long), S)
        lz, lr = objects(1 + ns, L)
        tz, tr = objects(1 + ns + nl, T)
        g = z[:, 0]
        alive = torch.ones(B, dtype=torch.bool)
        fam = []
        families = self.family.out_features
        edits = families > 8
        mask_l = np.zeros((B, families, L), bool)
        ends = np.zeros((B, L, S), bool)
        inside = ends.copy()
        for i, f in enumerate(fs):
            m = mask_l[i]
            availability = [
                True,
                False,
                False,
                False,
                False,
                False,
                f.interchanges > 0 and not f.upgraded.all(),
                bool(f.offers),
            ] + [False] * (families - 8)
            for j, r in enumerate(f.routes):
                c = f.sources.count(j)
                count = len(r.positions)
                outside = len(r.visible) < f.ns
                # These commands replace the route. Hidden stops must survive implicit redraws.
                can_redraw = r.complete and f.ns >= 2
                m[STOCK, j] = can_redraw and f.locomotives > 0 and c < 4
                m[MOVE, j] = can_redraw and f.nt > 0 and (c < 4 or j in f.sources)
                m[EXTEND, j] = count >= 2 and bool(r.ends) and outside
                m[PIVOT, j] = m[EXTEND, j] and r.complete
                m[CARRIAGE, j] = f.carriages > 0 and c > 0
                if edits:
                    closed = f.public["lines"][j]["closed"]
                    segments = list(r.segments(closed))
                    m[STOCK_ON_ROUTE, j] = f.locomotives > 0 and c < 4 and bool(segments)
                    m[MOVE_ON_ROUTE, j] = f.nt > 0 and bool(segments)
                    m[INSERT_STOP, j] = bool(segments) and outside
                    m[SWITCH_LOOP, j] = count >= 3
                    m[REMOVE_STOP, j] = count >= 3 and bool(r.visible)
                ends[i, j, r.ends] = True
                inside[i, j, r.visible] = True
            for j in (STOCK, MOVE, EXTEND, PIVOT, CARRIAGE):
                availability[j] = m[j].any()
            if edits:
                for j in range(8, families):
                    availability[j] = m[j].any()
            if f.offers:
                availability = [False] * families
                availability[UPGRADE] = True
            fam.append(availability)
        kind = draw(self.family(g), tensor(fam), alive, 0)
        single_kind = int(kind[0]) if actions_only else None

        def complete():
            return (torch.stack(chosen + [torch.zeros_like(kind)] * (6 - len(chosen)), 1),)

        if single_kind == WAIT:
            return complete()
        if single_kind == UPGRADE:
            chosen.extend([torch.zeros_like(kind)] * 4)
            offers = np.zeros((1, len(OFFERS)), bool)
            offers[0, fs[0].offers] = True
            draw(self.offer(g), tensor(offers), alive, 5)
            return complete()
        ctx = self.ctx[0](torch.cat((g, self.kinds(kind)), -1))

        def ptr(i, nodes, c):
            return (self.k[i](nodes) * self.q[i](c)[:, None]).sum(-1) / (z.shape[-1] ** 0.5)

        line_needed = ((kind >= STOCK) & (kind <= CARRIAGE)) | (kind >= 8)
        line = draw(ptr(0, lz, ctx), tensor(mask_l)[rows, kind], line_needed, 1)
        if single_kind in (CARRIAGE, SWITCH_LOOP):
            return complete()
        ctx = self.ctx[1](torch.cat((ctx, lz[rows, line] * line_needed[:, None]), -1))
        route = (kind == EXTEND) | (kind == PIVOT)
        service = (kind == STOCK) | (kind == MOVE)
        keep_track = (kind == STOCK_ON_ROUTE) | (kind == MOVE_ON_ROUTE)
        modifying = keep_track | (kind == INSERT_STOP) | (kind == REMOVE_STOP)
        has_o = route | service | (kind == INTERCHANGE) | modifying
        sm = ar(S)[None] < ns[:, None]
        sm = torch.where(route[:, None], tensor(ends)[rows, line], sm)
        if edits:
            sm = torch.where(modifying[:, None], tensor(inside)[rows, line], sm)
            for i in (keep_track | (kind == INSERT_STOP)).nonzero().flatten().tolist():
                j = int(line[i])
                r = fs[i].routes[j]
                closed = fs[i].public["lines"][j]["closed"]
                segments = list(r.segments(closed))
                origins = [a for _, a, _ in segments]
                if kind[i] != INSERT_STOP:
                    origins.extend(b for _, _, b in segments)
                sm[i] = False
                sm[i, origins] = True
        um = np.zeros((B, S), bool)
        for i, f in enumerate(fs):
            um[i, : f.ns] = f.upgraded
        sm = sm & ~((kind == INTERCHANGE)[:, None] & tensor(um))
        origin = draw(ptr(1, sz, ctx), sm, has_o, 2)
        if single_kind in (INTERCHANGE, REMOVE_STOP):
            return complete()
        ctx = self.ctx[2](torch.cat((ctx, sz[rows, origin] * has_o[:, None]), -1))
        so = sr[rows, origin][:, None, :]
        delta = sr[:, :, 24:26] - so[:, :, 24:26]
        fwd = (so[:, :, 14:24] * sr[:, :, 4:14]).sum(-1)
        rev = (so[:, :, 4:14] * sr[:, :, 14:24]).sum(-1)
        rel = torch.stack(
            (
                fwd,
                rev,
                so[:, :, 27] * fwd,
                sr[:, :, 27] * rev,
                delta.norm(dim=-1),
                delta[:, :, 0],
                delta[:, :, 1],
                sr[:, :, 26],
                sr[:, :, 29],
            ),
            -1,
        )
        dm = (ar(S)[None] < ns[:, None]) & (ar(S)[None] != origin[:, None])
        dm = dm & ~((route | (kind == INSERT_STOP))[:, None] & tensor(inside)[rows, line])
        if edits:
            for i in keep_track.nonzero().flatten().tolist():
                dm[i, : fs[i].ns] &= torch.from_numpy(
                    neighboring_stations(fs[i], int(line[i]), int(origin[i]))
                )
        conditioned = {}
        if self.legality:
            for i, (f, op, ln, src) in enumerate(
                zip(fs, kind.tolist(), line.tolist(), origin.tolist())
            ):
                if op not in (
                    STOCK,
                    MOVE,
                    EXTEND,
                    PIVOT,
                    INSERT_STOP,
                    MOVE_ON_ROUTE,
                    STOCK_ON_ROUTE,
                ):
                    continue
                ds, vs = legal_destinations(f, op, ln, src)
                dm[i, : f.ns] &= torch.from_numpy(ds)
                if not dm[i].any():
                    dm[i, src] = True
                conditioned[i] = vs
        has_dest = route | service | keep_track | (kind == INSERT_STOP)
        dest = draw(ptr(2, sz, ctx) + self.pairs(rel).squeeze(-1), dm, has_dest, 3)
        if actions_only and single_kind not in (MOVE, MOVE_ON_ROUTE):
            return complete()
        ctx = self.ctx[3](torch.cat((ctx, sz[rows, dest] * has_dest[:, None]), -1))
        tm = ar(T)[None] < nt[:, None]
        same = tr.gather(2, (34 + line)[:, None, None].expand(-1, T, 1)).squeeze(2)
        room = lr[rows, line, 27] < 1
        tm = tm & (room[:, None] | (same > 0))
        has_train = (kind == MOVE) | (kind == MOVE_ON_ROUTE)
        if self.legality:
            has_train = has_train & (origin != dest)
            for i in has_train.nonzero().flatten().tolist():
                tm[i, : fs[i].nt] &= torch.from_numpy(conditioned[i][int(dest[i])])
        vehicle_rel = torch.stack(
            (
                same,
                (tr[:, :, 24:26] - so[:, :, 24:26]).norm(dim=-1),
                tr[:, :, 26],
                tr[:, :, 30],
                (tr[:, :, 14:24] * sr[rows, dest][:, None, 4:14]).sum(-1),
            ),
            -1,
        )
        vehicle_logits = ptr(3, tz, ctx) + self.vehicle(vehicle_rel).squeeze(-1)
        prior = self.move_prior(fs, kind, line, origin, dest, tz, has_train)
        if prior is not None:
            vehicle_logits = vehicle_logits + prior
        draw(vehicle_logits, tm, has_train, 4)
        if actions_only:
            return complete()
        offers = np.zeros((B, len(OFFERS)), bool)
        for i, f in enumerate(fs):
            offers[i, f.offers] = True
        draw(self.offer(g), tensor(offers), kind == UPGRADE, 5)
        result = torch.stack(chosen, 1), logp, self.value(g).squeeze(-1), entropy
        if return_forecast and pressure is not None:
            return (*result, pressure[:, 1 : S + 1])
        return result


def to_plan(o, a):
    kind, line_id, src, dst, t, u = map(int, a[:6])
    if kind in (27, 28):
        from .london_train_drop import drop_plan

        return drop_plan(o, a)
    if 13 <= kind <= 25:
        from .london_control_actions import control_plan

        return control_plan(o, a)

    if len(a) == 7 and int(a[6]):
        third = int(a[6]) - 1
        if (
            kind not in (STOCK, MOVE)
            or not 0 <= third < len(o["stations"])
            or len({src, dst, third}) != 3
        ):
            raise ValueError("invalid optional station for a fleet command")
        stops = [o["stations"][i]["id"] for i in (src, dst, third)]
        r = o["lines"][line_id]
        fixed = r["stops"] in (stops, stops[::-1]) and not r["closed"]
        cmds = [] if fixed else [dict(type="set_line", line=line_id, stops=stops, closed=False)]
        # The first segment and direction are exactly those of the ordinary two-stop order.
        cmds.append(to_plan(o, a[:6])["actions"][-1])
        return dict(actions=cmds)
    if len(a) not in (6, 7):
        raise ValueError("unexpected London action width")
    if kind >= 8:
        return route_edit_plan(o, a[:6])
    if kind == WAIT or (kind in (STOCK, MOVE, EXTEND, PIVOT) and src == dst):
        cmds = [dict(type="wait")]
    elif kind == UPGRADE:
        cmds = [
            dict(
                type="choose_upgrade",
                index=next(
                    i for i, name in enumerate(o["upgrade_offers"]) if name.lower() == OFFERS[u]
                ),
            )
        ]
    elif kind == CARRIAGE:
        cmds = [dict(type="attach_carriage", line=line_id)]
    else:
        orig = o["stations"][src]["id"]
        if kind == INTERCHANGE:
            cmds = [dict(type="install_interchange", station=orig)]
        else:
            end = o["stations"][dst]["id"]
            r = o["lines"][line_id]["stops"]
            if kind in (EXTEND, PIVOT):
                if orig == r[0]:
                    new = [end] + r if kind == EXTEND else [end] + r[:2]
                else:
                    new = r + [end] if kind == EXTEND else r[-2:] + [end]
                cmds = [dict(type="set_line", line=line_id, stops=new, closed=False)]
            else:
                cmds = (
                    []
                    if len(r) == 2 and orig in r and end in r
                    else [dict(type="set_line", line=line_id, stops=[orig, end], closed=False)]
                )
                cmd = dict(
                    type="deploy_train_at" if kind == STOCK else "move_train_to",
                    line=line_id,
                    to=orig,
                    fraction=1.0,
                )
                cmd["from"] = end
                if kind == MOVE:
                    cmd["train"] = o["trains"][t]["id"]
                cmds.append(cmd)
    return dict(actions=cmds)


def legal_destinations(f, op, line_id, src):
    """Condition public geometry on the already sampled prefix. Reuse it across PPO epochs."""
    key = op, line_id, src
    if key in f.legal:
        return f.legal[key]
    ds = np.zeros(f.ns, bool)
    vs = np.zeros((f.ns, f.nt), bool)
    o = f.public
    candidates = []
    queries = []
    for dst in range(f.ns):
        if src == dst or (op in (EXTEND, PIVOT, INSERT_STOP) and dst in f.routes[line_id].visible):
            continue
        if op in (MOVE_ON_ROUTE, STOCK_ON_ROUTE) and not neighboring_stations(f, line_id, src)[dst]:
            continue
        plan = to_plan(o, (op, line_id, src, dst, 0, 0))
        if op in (MOVE, MOVE_ON_ROUTE):
            for k in range(f.nt):
                if f.sources.count(line_id) >= 4 and f.sources[k] != line_id:
                    continue
                option = to_plan(o, (op, line_id, src, dst, k, 0))
                vs[dst, k] = not f.blocked or plan_key(option) not in f.blocked
            if not vs[dst].any():
                continue
        elif f.blocked and plan_key(plan) in f.blocked:
            continue
        edit = plan["actions"][0]
        if edit["type"] == "set_line":
            candidates.append(dst)
            queries.append({"actions": [edit]})
        else:
            ds[dst] = True
    if queries:
        for j in native_module().public_route_choices(o, queries, fast=False, occupied=True):
            ds[candidates[j]] = True
    f.legal[key] = ds, vs
    return ds, vs
