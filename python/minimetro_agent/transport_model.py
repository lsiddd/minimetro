"""Residual recurrent transport model with a hierarchical plan distribution.

The actor emits exact joint probabilities over operation, object and complete
plan. Auxiliary predictions share the encoder but never observe private state.
"""
from __future__ import annotations

from collections import defaultdict
import math

import torch
from torch import nn
from torch.nn import functional as F

from .actions import action_context, action_features, preview
from .contracts import public_observation
from .model import EDGE_DIM, SHAPES, TOKEN_DIM, ObjectPolicyValue, encode_objects
from .plans import FAMILIES, as_plan, commands, family, object_key, plan_catalog
from .transport_features import CONTEXT_DIM, SUMMARY_DIM, reachable_shapes

QUANTILES = 16


class TransportPolicyValue(ObjectPolicyValue):
    def __init__(self, config):
        super().__init__(config)
        width = config.width
        self.project = nn.Sequential(nn.Linear(TOKEN_DIM + 12, width), nn.LayerNorm(width), nn.SiLU())
        self.messages = nn.ModuleList(nn.Linear(width + EDGE_DIM, width) for _ in range(config.graph_layers))
        self.updates = nn.ModuleList(nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(),
                                                   nn.Linear(width, width)) for _ in range(config.graph_layers))
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(config.graph_layers))
        self.read_attention = nn.Linear(width, 1)
        self.readout = nn.Sequential(nn.Linear(4 * width + 1, width), nn.LayerNorm(width), nn.SiLU())
        self.context_project = nn.Sequential(nn.Linear(CONTEXT_DIM, width), nn.Tanh())
        self.memory = nn.GRUCell(width, width)
        self.route_segments = nn.Sequential(nn.Linear(2 * width + 2, width), nn.SiLU())
        self.command_project = nn.Sequential(nn.Linear(width + 36, width), nn.LayerNorm(width), nn.SiLU())
        self.plan_memory = nn.GRUCell(width, width)
        self.duration_embedding = nn.Linear(3, width, bias=False)
        self.cost_embedding = nn.Linear(4, width, bias=False)
        self.family_head = nn.Linear(width, len(FAMILIES))
        self.object_head = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, 1))
        self.action_head = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, 1))
        self.value_head = nn.Sequential(nn.Linear(width, 2 * width), nn.SiLU(), nn.Linear(2 * width, 1))
        self.value_quantiles = nn.Sequential(nn.Linear(width, 2 * width), nn.SiLU(), nn.Linear(2 * width, QUANTILES))
        self.q_heads = nn.ModuleList(nn.Sequential(nn.Linear(2 * width + 2, 2 * width), nn.SiLU(),
                                                   nn.Linear(2 * width, QUANTILES)) for _ in range(3))
        self.transition_head = nn.Sequential(nn.Linear(2 * width + 1, width), nn.SiLU(),
                                             nn.Linear(width, SUMMARY_DIM + 1))
        self.future_head = nn.Sequential(nn.Linear(2 * width + 1, width), nn.SiLU(), nn.Linear(width, width))
        self.goal_project = nn.Sequential(nn.Linear(SUMMARY_DIM, width), nn.SiLU(), nn.Linear(width, width))
        self.horizon_head = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, 6))

    def candidates(self, observation):
        return plan_catalog(public_observation(observation))

    def candidate_plan(self, action):
        return as_plan(action)

    def exploration_prior(self, actions):
        groups = defaultdict(lambda: defaultdict(list))
        for index, action in enumerate(actions):
            groups[family(action)][object_key(action)].append(index)
        result = self.return_scale.new_zeros(len(actions))
        for objects in groups.values():
            for indices in objects.values():
                result[indices] = 1 / (len(groups) * len(objects) * len(indices))
        return result

    def select_deterministic(self, actions, probabilities):
        groups = defaultdict(lambda: defaultdict(list))
        for index, action in enumerate(actions):
            groups[family(action)][object_key(action)].append(index)
        selected_family = max(groups.values(), key=lambda objects:
                              sum(float(probabilities[index]) for values in objects.values() for index in values))
        selected_object = max(selected_family.values(), key=lambda values:
                              sum(float(probabilities[index]) for index in values))
        return max(selected_object, key=lambda index: float(probabilities[index]))

    def encode_batch(self, observations, *, contexts=None):
        if not observations:
            raise ValueError("model batch must contain observations")
        if contexts is not None and len(contexts) != len(observations):
            raise ValueError("one public history context is required per observation")
        rows, identities, edges, graph_ids = [], [], [], []
        for graph_index, raw in enumerate(observations):
            observation = public_observation(raw)
            graph_rows, graph_identities, graph_edges = encode_objects(observation, architecture_version=4)
            reachable = reachable_shapes(observation)
            station_rows = {row["id"]: row for row in observation.get("stations", [])}
            for identity, index in graph_identities.items():
                extra = [0.0] * 12
                if identity[0] == "station":
                    shapes = reachable.get(identity[1], set())
                    extra[:10] = [float(shape in shapes) for shape in SHAPES]
                    station = station_rows[identity[1]]
                    queue = [str(value).lower() for value in station.get("queue", [])]
                    extra[10] = sum(shape not in shapes for shape in queue) / max(1, len(queue))
                    extra[11] = len(shapes) / len(SHAPES)
                graph_rows[index].extend(extra)
            offset = len(rows)
            rows.extend(graph_rows)
            identities.append({identity: index + offset for identity, index in graph_identities.items()})
            edges.extend((source + offset, target + offset, values) for source, target, values in graph_edges)
            graph_ids.extend([graph_index] * len(graph_rows))
        device = self.return_scale.device
        nodes = self.project(torch.tensor(rows, dtype=torch.float32, device=device))
        source = torch.tensor([item[0] for item in edges], dtype=torch.long, device=device)
        target = torch.tensor([item[1] for item in edges], dtype=torch.long, device=device)
        edge_values = nodes.new_tensor([item[2] for item in edges])
        count = nodes.new_zeros((len(rows), 1)).index_add(0, target, nodes.new_ones((len(edges), 1))).clamp_min(1)
        for message, update, norm in zip(self.messages, self.updates, self.norms):
            normalized = norm(nodes)
            messages = F.silu(message(torch.cat((normalized[source], edge_values), dim=1)))
            aggregate = torch.zeros_like(nodes).index_add(0, target, messages) / count
            nodes = nodes + update(torch.cat((normalized, aggregate), dim=1)) / math.sqrt(max(1, len(self.messages)))
        graph_index = torch.tensor(graph_ids, dtype=torch.long, device=device)
        representations = []
        for index, identity in enumerate(identities):
            local = nodes[graph_index == index]
            attention = self.read_attention(local).softmax(dim=0)
            representations.append(torch.cat((local.mean(0), local.amax(0), (attention * local).sum(0),
                                               nodes[identity[("global", 0)]],
                                               nodes.new_tensor([math.log1p(len(local)) / 5]))))
        pooled = self.readout(torch.stack(representations))
        if contexts is not None:
            context = pooled.new_tensor(contexts)
            if context.shape != (len(observations), CONTEXT_DIM) or not torch.isfinite(context).all():
                raise ValueError("history contexts must be finite vectors of length 32")
            pooled = pooled + self.context_project(context)
        return nodes, identities, pooled

    def plan_embeddings(self, observations, action_lists, encoded):
        nodes, identities, _ = encoded
        width = self.config.width
        command_nodes, descriptors, command_plan, command_position = [], [], [], []
        segment_starts, segment_ends, segment_positions, segment_commands = [], [], [], []
        durations, costs, graph_ids, objects = [], [], [], []
        count = 0
        for graph_index, (observation, actions, identity) in enumerate(zip(observations, action_lists, identities)):
            root_context = action_context(observation)
            root_stations = {station["id"]: station for station in observation.get("stations", [])}
            for candidate in actions:
                current = observation
                graph_ids.append(graph_index)
                objects.append(identity.get(object_key(candidate), identity[("global", 0)]))
                duration = candidate.get("duration", 1)
                durations.append([float(duration == value) for value in (1, 2, 4)])
                cost = candidate.get("public_cost", {})
                costs.append([cost.get("estimated_tunnels", 0) / 8, cost.get("tunnel_budget", 0) / 8,
                              float(cost.get("complete_geometry", False)), float(bool(cost))])
                plan_commands = commands(candidate)
                for position, action in enumerate(plan_commands):
                    if position >= 3:
                        raise ValueError("a plan may contain at most three commands")
                    keys = [("line", action.get("line")), ("station", action.get("station")),
                            ("train", action.get("train")), ("train", action.get("target"))]
                    keys += [("station", stop) for stop in action.get("stops", [])]
                    indices = [identity[key] for key in keys if key in identity]
                    local = nodes[indices].mean(0) if indices else nodes[identity[("global", 0)]]
                    route = [identity[("station", stop)] for stop in action.get("stops", [])
                             if ("station", stop) in identity]
                    pairs = list(zip(route, route[1:]))
                    if action.get("closed") and len(route) >= 3:
                        pairs.append((route[-1], route[0]))
                    if pairs:
                        starts, ends = zip(*pairs)
                        segment_starts.extend(starts)
                        segment_ends.extend(ends)
                        segment_positions.extend((i / len(pairs), (i + 1) / len(pairs)) for i in range(len(pairs)))
                        segment_commands.extend([len(command_nodes)] * len(pairs))
                    command_nodes.append(local)
                    descriptors.append(action_features(current, action, architecture_version=3,
                                                        stations=root_stations,
                                                        context=root_context if position == 0 else action_context(current)))
                    command_plan.append(count)
                    command_position.append(position)
                    if position + 1 < len(plan_commands):
                        current = preview(current, action)
                count += 1
        local = torch.stack(command_nodes)
        if segment_commands:
            segments = self.route_segments(torch.cat((nodes[segment_starts], nodes[segment_ends],
                                                       nodes.new_tensor(segment_positions)), 1))
            indices = torch.tensor(segment_commands, device=nodes.device)
            summed = local.new_zeros(local.shape).index_add(0, indices, segments)
            sizes = torch.bincount(indices, minlength=len(command_nodes)).unsqueeze(1).clamp_min(1)
            local = local + summed / sizes
        embedded = self.command_project(torch.cat((local, nodes.new_tensor(descriptors)), 1))
        plan_index = torch.tensor(command_plan, dtype=torch.long, device=nodes.device)
        position_index = torch.tensor(command_position, dtype=torch.long, device=nodes.device)
        result = nodes.new_zeros((count, width))
        for position in range(3):
            mask = position_index == position
            if mask.any():
                indices = plan_index[mask]
                result = result.index_copy(0, indices, self.plan_memory(embedded[mask], result[indices]))
        result = result + self.duration_embedding(nodes.new_tensor(durations)) + self.cost_embedding(nodes.new_tensor(costs))
        return result, torch.tensor(graph_ids, dtype=torch.long, device=nodes.device), nodes[objects]

    def score_batch(self, observations, action_lists, encoded, hidden):
        embeddings, graph_ids, objects = self.plan_embeddings(observations, action_lists, encoded)
        raw = self.action_head(torch.cat((hidden[graph_ids], embeddings), 1)).squeeze(-1)
        object_scores = self.object_head(torch.cat((hidden[graph_ids], objects), 1)).squeeze(-1)
        family_scores = self.family_head(hidden)
        outputs, offset = [], 0
        for graph_index, actions in enumerate(action_lists):
            groups = defaultdict(lambda: defaultdict(list))
            for index, action in enumerate(actions):
                groups[family(action)][object_key(action)].append(index)
            kinds = list(groups)
            family_log = family_scores[graph_index, [FAMILIES.index(kind) for kind in kinds]].log_softmax(0)
            scores = raw.new_empty(len(actions))
            for kind_index, kind in enumerate(kinds):
                objects_in_family = list(groups[kind].values())
                object_log = torch.stack([object_scores[offset + values[0]] for values in objects_in_family]).log_softmax(0)
                for object_index, indices in enumerate(objects_in_family):
                    local = raw[[offset + index for index in indices]].log_softmax(0)
                    scores = scores.index_copy(0, torch.tensor(indices, device=raw.device),
                                              family_log[kind_index] + object_log[object_index] + local)
            outputs.append(scores)
            offset += len(actions)
        return outputs, self.value_head(hidden).squeeze(-1) * self.return_scale

    def auxiliary(self, observations, candidates, hidden, *, contexts=None, durations=None,
                  future_durations=None, q_horizons=None, q_bootstrap=None):
        encoded = self.encode_batch(observations, contexts=contexts)
        memory = self.memory(encoded[2], hidden)
        embeddings, graph_ids, _ = self.plan_embeddings(observations, [[item] for item in candidates], encoded)
        joined = torch.cat((memory[graph_ids], embeddings), 1)
        durations = [1.0] * len(observations) if durations is None else durations
        conditioned = torch.cat((joined, joined.new_tensor(durations).unsqueeze(1)), 1)
        future_durations = durations if future_durations is None else future_durations
        future_condition = torch.cat((joined, joined.new_tensor(future_durations).unsqueeze(1)), 1)
        q_horizons = [12.0] * len(observations) if q_horizons is None else q_horizons
        q_bootstrap = [False] * len(observations) if q_bootstrap is None else q_bootstrap
        q_input = torch.cat((joined, joined.new_tensor(q_horizons).unsqueeze(1) / 60,
                            joined.new_tensor(q_bootstrap).unsqueeze(1)), 1)
        transition = self.transition_head(conditioned)
        return {"memory": memory, "transition": transition[:, :SUMMARY_DIM],
                "accepted_logit": transition[:, SUMMARY_DIM],
                "future": F.normalize(self.future_head(future_condition), dim=1),
                "horizons": self.horizon_head(joined),
                "value_quantiles": self.value_quantiles(memory) * self.return_scale,
                "q_quantiles": torch.stack([head(q_input) * self.return_scale for head in self.q_heads], 1)}
