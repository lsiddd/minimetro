"""Attention actor that selects one independent public control per decision."""

import math
from collections.abc import Callable
from functools import partial

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from .london_attention import IDX, OFFERS, frozen_operand, sample_operand, select_operand
from .london_control_actions import (
    ADVANCE_TICKS,
    FIRST_CONTROL,
    ROUTE,
    WITH_DESTINATION,
    WITH_LINE,
    WITH_SOURCE,
    Control,
    control_catalogs,
    control_plan,
    expand_selected,
    replay_control_masks,
    retain_control_masks,
    sampled_catalogs,
)
from .london_control_state import ControlHistory
from .london_critic import ControlCritic
from .london_graph import EntityInputs, RailBlock, graph_batch
from .london_gumbel_beam import GumbelBeam
from .london_links import LondonLinkAttention
from .london_memory import EntityMemory
from .london_relations import prepare_rail_features
from .london_values import VALUE_BINS


class LondonControlAttention(LondonLinkAttention):
    """Use station, line, train and carriage pointers with common rollout and PPO support."""

    to_plan = staticmethod(control_plan)
    new_history: Callable[[], ControlHistory] = ControlHistory

    def __init__(
        self, width=192, heads=4, depth=4, legality=False, *, control_version=2, self_play=False
    ):
        super().__init__(width, heads, depth, legality)
        self.config["controls"] = True
        if control_version not in (1, 2) or (self_play and control_version != 2):
            raise ValueError("unsupported control checkpoint")
        if control_version == 1:
            self.new_history = partial(ControlHistory, graph=False)
        else:
            self.config["control_version"] = 2
            del self.pairs
            self.input = EntityInputs(width)
            self.memory = EntityMemory(width)
            if self_play:
                self.config["self_play"] = True
                self.pressure_head = nn.Linear(width, 1)
                self.survival_head = nn.Linear(width, 1)
            self.critic = ControlCritic(width, public_only=self_play)
            self.blocks = nn.ModuleList(RailBlock(width, heads) for _ in range(depth))
            self.norm = nn.RMSNorm(width)
            self.edge_shape = nn.Sequential(
                nn.Linear(4, width, bias=False), nn.SiLU(), nn.Linear(width, width, bias=False)
            )
            self.edge_norm = nn.RMSNorm(width)
        self.value[2] = nn.Linear(width, 2 * VALUE_BINS)
        self.value.append(nn.Unflatten(-1, (2, VALUE_BINS)))
        self.family = nn.Linear(width, len(Control))
        self.kinds = nn.Embedding(len(Control), width)
        self.advance_head = nn.Linear(width, len(ADVANCE_TICKS))
        self.stock_query = nn.Linear(width, 1)
        self.carriage_features = nn.Linear(12, width)
        self.carriage_query = nn.Linear(width, width, bias=False)

    def _widen(self, name, parent, target, old_width):
        width = self.config["width"]
        heads = self.config["heads"]
        if width <= old_width or old_width % heads or parent.ndim != target.ndim:
            raise ValueError(f"incompatible parent dimensions for {name}")

        def groups(tensor, d):
            if name.endswith(("attention.in_proj_weight", "attention.in_proj_bias")):
                return tensor.view(3, heads, d // heads, *tensor.shape[1:])
            if name.endswith("attention.out_proj.weight"):
                return tensor.view(d, heads, d // heads)
            if name.endswith(".weight") and name.startswith(("ctx.", "edge_ends.")):
                return tensor.view(d, 2, d)
            return tensor

        src = groups(parent, old_width)
        dest = groups(target, width)
        dest[tuple(slice(0, n) for n in src.shape)].copy_(src)
        return target

    @torch.no_grad()
    def transfer_parent(self, weights):
        count = weights["family.bias"].shape[0]
        if "advance_head.weight" in weights:
            source = list(range(len(Control)))
        elif count == 8:
            # wait, stock, move, extend, pivot, carriage, interchange and weekly offer
            source = [0, 1, 1, 3, 3, 4, 4, 5, 5, 2, 6, 7, 4]
        elif count == 13:
            source = [0, 1, 8, 3, 10, 12, 11, 5, 5, 2, 6, 7, 4]
        else:
            raise ValueError(
                "expected an eight-family attention policy or its thirteen-family editor"
            )
        current = self.state_dict()
        if not {"input.0.weight", "input.0.bias"} <= weights.keys():
            raise ValueError("unsupported parent encoder")
        converted = {}
        has_edges = any(k.startswith("edge_") for k in weights)
        for k, v in current.items():
            if k in ("family.weight", "family.bias", "kinds.weight"):
                w = weights[k][source]
                if k == "family.bias":
                    w = w - w.new_tensor([math.log(source.count(s)) for s in source])
            elif k.startswith("input.encoders."):
                _, _, kind, layer, parameter = k.split(".")
                fields = EntityInputs.columns[int(kind)]
                if layer == "0":
                    w = weights["input.0." + parameter]
                    if parameter == "weight":
                        w = w[:, fields]
                else:
                    w = v
            elif k.startswith(("blocks.", "memory.", "critic.")) and k not in weights:
                w = v
            elif k.startswith("edge_shape.0.") and "edge_shape.weight" in weights:
                w = weights["edge_shape.weight"]
            elif k.startswith("edge_shape.") and k not in weights:
                w = v
            elif k.startswith("value.2.") and "advance_head.weight" not in weights:
                w = v
            elif k in weights:
                w = weights[k]
            elif k.startswith(("carriage_", "stock_", "advance_")) or (
                k.startswith("edge_") and not has_edges
            ):
                w = torch.zeros_like(v) if k == "edge_gate" else v
            else:
                raise ValueError(f"missing parent weight {k}")
            if w.shape != v.shape:
                w = self._widen(k, w, v.clone(), weights["input.0.bias"].numel())
            converted[k] = w
        self.load_state_dict(converted)

    def prepare_frozen(self, fs):
        if self.legality:
            control_catalogs(fs, geometry=True)
        if self.config.get("control_version"):
            prepare_rail_features(fs)

    def graph_inputs(self, fs):
        raw, mask, relations = graph_batch(fs, retain=self.training and not torch.is_grad_enabled())
        return self.memory(fs, raw, self.input), mask, relations, raw

    @torch.no_grad()
    def remember_prefix(self, f):
        if self.config.get("control_version"):
            self.memory([f], torch.from_numpy(f.x).unsqueeze(0), self.input)

    def _encode_dense(self, fs):
        if not self.config.get("control_version"):
            return super()._encode_dense(fs)
        x, mask, relations, raw = self.graph_inputs(fs)
        for block in self.blocks:
            x = block(x, mask, relations)
        return self.norm(x), raw

    @torch.inference_mode()
    def gumbel_candidates(self, f, k, rng, *, temperature=1.0, compact=False):
        """Return top-k controls, their full policy log probabilities and perturbed scores."""
        if not 0 < temperature < math.inf:
            raise ValueError("expected a finite positive sampling temperature")
        beam = GumbelBeam(k, rng, Control.ADVANCE if k > len(ADVANCE_TICKS) else None)
        (actions,) = self.decide([f], behavior_temperature=temperature, _beam=beam, compact=compact)
        return actions.numpy(), beam.logp, beam.scores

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
        critic_state=None,
        return_tokens=False,
        compact=False,
        *,
        encoded=None,
        encoded_rows=None,
        logp_only=False,
        _beam=None,
        _catalog_pool=None,
    ):
        if not fs or return_forecast or not behavior_temperature > 0 or not temperature > 0:
            raise ValueError("expected public frames, positive temperatures and no forecast")
        if actions_only and (actions is not None or not (greedy or uniforms is not None)):
            raise ValueError("fast decisions require a fixed decoder")
        if return_tokens and (actions_only or not self.config.get("control_version")):
            raise ValueError("token statistics require a full control decision")
        if compact and (
            (not return_tokens and _beam is None)
            or actions is not None
            or len({id(f) for f in fs}) != len(fs)
        ):
            raise ValueError("compact storage requires a sampled token decision")
        if logp_only and (actions is None or actions_only or return_tokens):
            raise ValueError("joint log probabilities require fixed controls")
        fixed = None if actions is None else torch.as_tensor(actions, dtype=torch.long)
        if fixed is not None and fixed.shape != (len(fs), 6):
            raise ValueError("expected six control operands")
        replay = replay_control_masks(fs, self.legality, fixed)
        if encoded_rows is not None and (
            encoded is None
            or not logp_only
            or encoded_rows.shape != (len(fs),)
            or encoded_rows.dtype != torch.long
            or encoded_rows.min() < 0
            or encoded_rows.max() >= len(encoded[0])
        ):
            raise ValueError("expected a valid root index per search candidate")
        catalog_job = None
        if _catalog_pool is not None and actions_only and self.legality and replay is None:
            catalog_job = _catalog_pool.submit(sampled_catalogs, fs)
        if encoded is None:
            z, raw = self.encode(fs)
        else:
            z, raw = encoded
            if (
                fixed is None
                or z.shape[:2] != raw.shape[:2]
                or (encoded_rows is None and len(z) != len(fs))
            ):
                raise ValueError("expected one shared encoding per replayed control")
        rows = torch.arange(len(fs))
        state_rows = rows if encoded_rows is None else encoded_rows
        g = z[:, 0] if encoded_rows is None else z[encoded_rows, 0]
        recorded: dict[int, np.ndarray] = {}

        def combine(tables):
            if len(tables) == 1:
                return tables[0], None
            return np.concatenate(tables), np.repeat(np.arange(len(tables)), list(map(len, tables)))

        pending = {}
        if replay is None:
            if actions_only and self.legality:
                catalogs, pending = (
                    sampled_catalogs(fs) if catalog_job is None else catalog_job.result()
                )
            else:
                catalogs = control_catalogs(fs, self.legality)
            current, owners = combine(catalogs)
        # Keep the stored six-column layout independent of the sampling order.
        out = [torch.zeros_like(rows) if actions_only else rows] * 6
        token_logp, token_entropy, token_active = [], [], []
        # A minibatch of forced choices has an exactly zero policy gradient.
        logp = g[:, 0] * 0.0 if logp_only else z.new_zeros(len(fs))
        entropy = z.new_zeros(len(fs))

        def draw(logits, col, offset=0):
            nonlocal current, owners, logp, entropy, rows
            if replay is None:
                available = np.zeros(logits.shape, bool)
                available[0 if owners is None else owners, current[:, col] - offset] = True
                if compact:
                    recorded[col] = available
            else:
                available = replay[:, col, : logits.shape[1]]
            if _beam is not None:
                a, current, owners = _beam.expand(
                    logits.double() / behavior_temperature, available, current, owners, col, offset
                )
                if compact and _beam.parents is not None:
                    # Surviving children can share a prefix or reorder their parents.
                    parents = _beam.parents.numpy()
                    for column, support in recorded.items():
                        recorded[column] = support[parents]
                rows = torch.arange(len(a))
                out[:] = _beam.gather(*out)
                out[col] = a + offset
                return a
            mask = torch.from_numpy(available)
            if fixed is not None:
                a = fixed[:, col] - offset
                if ((a < 0) | (a >= logits.shape[1])).any() or not mask[rows, a].all():
                    raise ValueError(f"unsupported stored operand {col}")
            count = mask.sum(-1)
            if return_tokens:
                token_active.append(count > 1)
            if count.max() == 1:
                if return_tokens:
                    token_logp.append(z[:, 0, 0] * 0.0)
                    token_entropy.append(z.new_zeros(len(fs)))
                a = mask.long().argmax(-1)
                out[col] = a + offset
                return a
            masked = (logits / behavior_temperature).masked_fill(~mask, -1e9)
            if logp_only:
                logp = logp + masked.log_softmax(-1)[rows, a]
            elif actions_only:
                a = frozen_operand(masked, greedy, uniforms, col, temperature)
            else:
                if fixed is None and not greedy and not torch.is_grad_enabled():
                    a, lp, ent = sample_operand(masked, uniforms, col, temperature)
                else:
                    dist = Categorical(logits=masked)
                    if fixed is None:
                        a = select_operand(dist, greedy, uniforms, col, temperature)
                    lp, ent = dist.log_prob(a), dist.entropy()
                if return_tokens:
                    token_logp.append(lp)
                    token_entropy.append(ent / count.float().log().clamp_min(1.0))
                else:
                    logp = logp + lp
                    entropy = entropy + ent
            values = a + offset
            if replay is None and col != 5 and len(current) > len(fs):
                keep = current[:, col] == values.numpy()[0 if owners is None else owners]
                current = current[keep]
                if owners is not None:
                    owners = owners[keep]
            out[col] = values
            return a

        def pointer(i, nodes, ctx, indices):
            # Distillation scores several controls against the same root. Project
            # its entity keys once, preserving the per-candidate operand indices.
            if nodes is None:
                keys = self.k[i](z)[encoded_rows[:, None], indices]
            else:
                keys = self.k[i](nodes)
            return (keys * self.q[i](ctx)[:, None]).sum(-1) / math.sqrt(z.size(-1))

        def uses(kinds):
            families = selected if _beam is None else out[0].tolist()
            return torch.tensor([c in kinds for c in families])[:, None]

        def entities(offset, width):
            ix = (offset[:, None] + torch.arange(width)[None]).clamp_max(z.shape[1] - 1)
            if _beam is not None:
                ix = ix.expand(len(rows), -1)
            batch = state_rows[:, None] if _beam is None else 0
            shared = encoded_rows is not None and z.size(0) * z.size(1) < ix.numel()
            return None if shared else z[batch, ix], raw[batch, ix], ix

        def advance(i, ctx, nodes, chosen, enabled, indices):
            if nodes is None:
                token = z[encoded_rows, indices[rows, chosen]] * enabled
            else:
                token = nodes[rows, chosen] * enabled
            return self.ctx[i](torch.cat((ctx, token), -1))

        def durations():
            return torch.nn.functional.pad(
                self.advance_head(g), (0, len(OFFERS) - len(ADVANCE_TICKS))
            )

        kinds = draw(self.family(g), 0, FIRST_CONTROL)
        selected = [Control(k) for k in out[0].tolist()]
        partial = any(selected[i] in ROUTE or selected[i] == Control.ALLOCATE for i in pending)
        if partial:
            current, owners = combine(list(expand_selected(catalogs, pending, selected)))
        if actions_only and all(c in (Control.ADVANCE, Control.UPGRADE) for c in selected):
            if all(c == Control.ADVANCE for c in selected):
                draw(durations(), 5)
            elif all(c == Control.UPGRADE for c in selected):
                draw(self.offer(g), 5)
            else:
                draw(torch.where(uses({Control.ADVANCE}), durations(), self.offer(g)), 5)
            return (torch.stack(out, dim=1),)
        # The filtered catalog remains in batch order with at least one row per city.
        if actions_only and not partial and len(current) == len(fs):
            return (torch.tensor(current, dtype=torch.long),)
        count_s = torch.tensor([f.ns for f in fs])
        count_l = torch.tensor([f.nl for f in fs])
        n = max(1, max(max(f.nt, f.ns) for f in fs))
        if _beam is not None:
            g = g.expand(len(rows), -1)
        ctx = self.ctx[0](torch.cat((g, self.kinds(kinds)), -1))
        # Moving a carriage uses train tokens on both ends. Other pairs use station tokens.
        is_carriage = uses({Control.CARRIAGE})
        train_offset = 1 + count_s + count_l
        offset = torch.where(is_carriage[:, 0], train_offset, torch.ones_like(count_s))
        operands, features, operand_ix = entities(offset, n)
        src = draw(pointer(1, operands, ctx, operand_ix), 2)
        if partial:
            current, owners = combine(
                list(expand_selected(catalogs, pending, selected, src.tolist()))
            )
        if actions_only and len(current) == len(fs):
            return (torch.tensor(current, dtype=torch.long),)
        if _beam is not None:
            ctx, operands, features, is_carriage = _beam.gather(
                ctx, operands, features, is_carriage
            )
        ctx = advance(1, ctx, operands, src, uses(WITH_SOURCE), operand_ix)
        origin = features[rows, src][:, None]
        scores = pointer(2, operands, ctx, operand_ix)
        if not self.config.get("control_version"):
            delta = features[:, :, 24:26] - origin[:, :, 24:26]
            forward = (origin[:, :, 14:24] * features[:, :, 4:14]).sum(-1)
            reverse = (origin[:, :, 4:14] * features[:, :, 14:24]).sum(-1)
            relation = torch.stack(
                (
                    forward,
                    reverse,
                    origin[:, :, 27] * forward,
                    features[:, :, 27] * reverse,
                    delta.norm(dim=-1),
                    delta[:, :, 0],
                    delta[:, :, 1],
                    features[:, :, 26],
                    features[:, :, 29],
                ),
                -1,
            )
            # Waiting-passenger/shape features describe stations, not the receiving train of a carriage.
            scores = scores + self.pairs(relation).squeeze(-1) * (~is_carriage)
        dst = draw(scores, 3)
        if actions_only and len(current) == len(fs):
            return (torch.tensor(current, dtype=torch.long),)
        if _beam is not None:
            ctx, operands, features, origin = _beam.gather(ctx, operands, features, origin)
        ctx = advance(2, ctx, operands, dst, uses(WITH_DESTINATION), operand_ix)
        lines, _, line_ix = entities(1 + count_s, int(count_l.max()))
        line = draw(pointer(0, lines, ctx, line_ix), 1)
        if actions_only and len(current) == len(fs):
            return (torch.tensor(current, dtype=torch.long),)
        if _beam is not None:
            ctx, features, origin, lines = _beam.gather(ctx, features, origin, lines)
            dst = out[3]
        # An all-zero train column is forced. A carriage index can still need
        # the line context in the final head, even when the train head is idle.
        train_count = max(1, max(f.nt for f in fs))
        vehicle_choice = replay[:, 4, 1:].any() if replay is not None else current[:, 4].any()
        if vehicle_choice or is_carriage.any():
            ctx = advance(3, ctx, lines, line, uses(WITH_LINE), line_ix)
        if vehicle_choice:
            trains, tr, train_ix = entities(train_offset, train_count)
            same = tr.gather(2, (34 + line)[:, None, None].expand(-1, tr.size(1), 1)).squeeze(-1)
            vehicle = torch.stack(
                (
                    same,
                    (tr[:, :, 24:26] - origin[:, :, 24:26]).norm(dim=-1),
                    tr[:, :, 26],
                    tr[:, :, 30],
                    (tr[:, :, 14:24] * features[rows, dst][:, None, 4:14]).sum(-1),
                ),
                -1,
            )
            vehicle_scores = pointer(3, trains, ctx, train_ix) + self.vehicle(vehicle).squeeze(-1)
            # Only allocation has an extra source. Zero is stock, 1..n identify live trains.
            draw(
                torch.where(
                    uses({Control.ALLOCATE}),
                    torch.cat((self.stock_query(ctx), vehicle_scores), dim=1),
                    torch.nn.functional.pad(vehicle_scores, (0, 1)),
                ),
                4,
            )
        else:
            draw(z.new_zeros((len(rows), train_count + 1)), 4)
        if _beam is not None:
            (ctx,) = _beam.gather(ctx)
            src = out[2]
            is_carriage = uses({Control.CARRIAGE})
            g = z[:, 0].expand(len(rows), -1)
        if actions_only and not any(
            c in (Control.ADVANCE, Control.UPGRADE, Control.CARRIAGE) for c in selected
        ):
            return (torch.stack(out, dim=1),)
        offers = torch.where(uses({Control.ADVANCE}), durations(), self.offer(g))
        if is_carriage.any():
            aux = current[:, 5] if replay is None else replay[:, 5].nonzero()[1]
            n_aux = max(len(OFFERS), 1 + int(aux.max()))
            car = np.zeros((len(rows), n_aux, 12), np.float32)
            for i in is_carriage[:, 0].nonzero().flatten().tolist():
                donor = fs[0 if _beam is not None else i].public["trains"][int(src[i])]
                for j, passengers in enumerate(donor["passengers"][1:], 1):
                    car[i, j, 0:2] = (j / donor["carriages"], len(passengers) / 6)
                    for shape in passengers:
                        car[i, j, 2 + IDX[shape.lower()]] += 1 / 6
            choices = (
                self.carriage_features(torch.from_numpy(car)) * self.carriage_query(ctx)[:, None]
            ).sum(-1)
            offers = torch.nn.functional.pad(offers, (0, n_aux - len(OFFERS)))
            offers = torch.where(is_carriage, choices / math.sqrt(z.size(-1)), offers)
        draw(offers, 5)
        if logp_only:
            return (logp,)
        result = torch.stack(out, dim=1)
        if compact:
            retain_control_masks(fs, self.legality, result, recorded, search=_beam is not None)
        if actions_only or _beam is not None:
            return (result,)
        if return_tokens:
            prefixes = self.critic(raw, critic_state, fs, result)
            return (
                result,
                torch.stack(token_logp, dim=1),
                self.value(prefixes),
                torch.stack(token_entropy, dim=1),
                torch.stack(token_active, dim=1),
            )
        state = self.critic(raw, critic_state, fs) if self.config.get("control_version") else g
        return result, logp, self.value(state), entropy
