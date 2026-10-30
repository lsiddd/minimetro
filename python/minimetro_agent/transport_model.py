"""Residual recurrent transport model with a hierarchical plan distribution.

The actor emits exact joint probabilities over operation, object and complete
plan. Auxiliary predictions share the encoder but never observe private state.
"""
from __future__ import annotations

from collections import OrderedDict, defaultdict
from contextlib import contextmanager
import json
import math

import torch
from torch import nn
from torch.nn import functional as F

from .actions import action_aggregates, action_context, action_features, preview
from .contracts import public_observation
from .model import EDGE_DIM, SHAPES, TOKEN_DIM, ObjectPolicyValue, encode_objects
from .plans import FAMILIES, as_plan, commands, family, object_key, plan_catalog
from .transport_features import CONTEXT_DIM, SUMMARY_DIM, reachable_shapes

QUANTILES = 16


def grouped_log_softmax(values, groups, count):
    """Independent stable normalizations without one autograd graph per group."""
    maxima = values.new_full((count,), -torch.inf).scatter_reduce_(
        0, groups, values.detach(), reduce="amax", include_self=True)
    shifted = values - maxima[groups]
    totals = values.new_zeros(count).index_add(0, groups, shifted.exp())
    return shifted - totals[groups].log()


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
        if config.architecture_version >= 5:
            # Operand positions have causal roles. Averaging source/target
            # nodes would make reversed transfers indistinguishable.
            self.operand_project = nn.Sequential(nn.Linear(4 * width + 4, width), nn.SiLU())
            self.previous_action_project = nn.Sequential(nn.Linear(width, width), nn.Tanh())
        self.lazy_inference = config.actor_distribution == "hierarchical"
        self._feature_caches = None
        self._collected_features = OrderedDict()

    def remember_inputs(self, observations, actions):
        """Retain only prepared CPU inputs from immutable collector transitions."""
        if self._feature_caches is None:
            return
        for observation, catalog in zip(observations, actions):
            for kind, inputs in (("graphs", (observation,)), ("plans", (observation, catalog))):
                key = tuple(id(value) for value in inputs)
                entry = self._feature_caches[kind].get(key)
                if entry is not None:
                    self._collected_features[(kind, key)] = entry
        while len(self._collected_features) > 2048:
            self._collected_features.popitem(last=False)

    def reuse_collected_inputs(self):
        """Consume the bounded collector cache inside an update's feature scope."""
        for (kind, key), entry in self._collected_features.items():
            self._feature_caches[kind][key] = entry
        self._collected_features.clear()

    @contextmanager
    def cached_features(self):
        """Cache only weight-independent inputs while learner data is immutable.

        Bounded CPU caches are released even on failure. No encoder output,
        recurrent state or autograd tensor survives an optimizer step here.
        """
        if self._feature_caches is not None:
            yield
            return
        self._feature_caches = {name: OrderedDict() for name in (
            "graphs", "plans", "graph_batches", "hierarchies", "operands", "history_keys", "catalog_groups")}
        try:
            yield
        finally:
            self._feature_caches = None

    def _prepared(self, kind, inputs, prepare):
        if self._feature_caches is None:
            return prepare()
        cache = self._feature_caches[kind]
        key = tuple(id(value) for value in inputs)
        if key in cache:
            cache.move_to_end(key)
            return cache[key][1]
        value = prepare()
        # Retain the referenced inputs as well: Python must not recycle their
        # ids while a cached feature is still eligible for reuse.
        cache[key] = (inputs, value)
        if len(cache) > {"graphs": 2048, "plans": 4096, "graph_batches": 8, "hierarchies": 1024,
                         "operands": 4096, "history_keys": 2048, "catalog_groups": 1024}[kind]:
            cache.popitem(last=False)
        return value

    @staticmethod
    def _graph_features(raw):
        observation = public_observation(raw, copy=False)
        rows, identities, edges = encode_objects(observation, architecture_version=4)
        reachable = reachable_shapes(observation)
        stations = {row["id"]: row for row in observation.get("stations", [])}
        for identity, index in identities.items():
            extra = [0.0] * 12
            if identity[0] == "station":
                shapes = reachable.get(identity[1], set())
                extra[:10] = [float(shape in shapes) for shape in SHAPES]
                queue = [str(value).lower() for value in stations[identity[1]].get("queue", [])]
                extra[10] = sum(shape not in shapes for shape in queue) / max(1, len(queue))
                extra[11] = len(shapes) / len(SHAPES)
            rows[index].extend(extra)
        return rows, identities, edges

    def candidates(self, observation):
        return plan_catalog(public_observation(observation, copy=False))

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
        if self.config.architecture_version >= 5:
            return self._causal_encode_batch(observations, contexts)
        nodes, identities, pooled = self._encode_observations(observations)
        if contexts is not None:
            context = pooled.new_tensor(contexts)
            if context.shape != (len(observations), CONTEXT_DIM) or not torch.isfinite(context).all():
                raise ValueError("history contexts must be finite vectors of length 32")
            pooled = pooled + self.context_project(context)
        return nodes, identities, pooled

    def _encode_observations(self, observations):
        """Weight-dependent graph encoding, without recursive action history."""
        packed = self._prepared("graph_batches", tuple(observations), lambda: self._pack_graphs(observations))
        rows, source, target, edge_values, count, graph_index, counts, global_indices, sizes, identities = packed
        device = self.return_scale.device
        rows, source, target, edge_values, count, graph_index, counts, global_indices, sizes = (
            value.to(device) for value in packed[:-1])
        encode = self.__dict__.get("_compiled_graph", self._encode_graph)
        nodes, pooled = encode(rows, source, target, edge_values, count, graph_index, counts, global_indices, sizes)
        return nodes, identities, pooled

    def _history_key(self, observation):
        # Only weight-independent public facts may outlive an optimizer step.
        return self._prepared("history_keys", (observation,), lambda: json.dumps(
            public_observation(observation, copy=False), sort_keys=True, separators=(",", ":"), allow_nan=False))

    def _causal_encode_batch(self, observations, contexts):
        """Reuse the shifted previous graphs; encode each public frame once.

        A minibatch/prefix contains most previous frames already. Only missing
        boundary frames join the bank. Never recursively encode their contexts
        or cache learned embeddings across changes to the model parameters.
        """
        count = len(observations)
        bank = list(observations)
        indices = {self._history_key(observation): index for index, observation in enumerate(bank)}
        transitions, histories, current_rows, previous_rows, candidates = [], [], [], [], []
        for index, context in enumerate(contexts or [None] * count):
            if isinstance(context, dict):
                if context.get("schema_version") != 2:
                    raise ValueError("architecture v5 requires public history schema 2")
                transitions.append(context["transition"])
                before, candidate = context.get("previous_observation"), context.get("previous_candidate")
                if (before is None) != (candidate is None):
                    raise ValueError("previous public observation and candidate must be provided together")
                if before is not None:
                    key = self._history_key(before)
                    if key not in indices:
                        indices[key] = len(bank)
                        bank.append(before)
                    histories.append(before)
                    current_rows.append(index)
                    previous_rows.append(indices[key])
                    candidates.append([candidate])
            else:
                # Episode boundaries and old public replay have no invented
                # action memory. Their existing transition vector is retained.
                transitions.append([0.0] * CONTEXT_DIM if context is None else context)
        nodes, identities, pooled = self._encode_observations(bank)
        context_tensor = pooled.new_tensor(transitions)
        if context_tensor.shape != (count, CONTEXT_DIM) or not torch.isfinite(context_tensor).all():
            raise ValueError("history contexts must be finite vectors of length 32")
        current = pooled[:count] + self.context_project(context_tensor)
        if histories:
            previous_indices = torch.tensor(previous_rows, device=pooled.device, dtype=torch.long)
            previous_encoded = (nodes, [identities[index] for index in previous_rows],
                                pooled.index_select(0, previous_indices))
            embedded, _, _ = self.plan_embeddings(histories, candidates, previous_encoded)
            selected_rows = torch.tensor(current_rows, device=pooled.device, dtype=torch.long)
            current = current.index_add(0, selected_rows, self.previous_action_project(embedded))
        return nodes, identities[:count], current

    def compile_numerics(self):
        """Opt-in compilation of tensor-only work; checkpoint names stay stable."""
        self.__dict__["_compiled_graph"] = torch.compile(self._encode_graph, dynamic=True)

    def _encode_graph(self, rows, source, target, edge_values, count, graph_index, counts, global_indices, sizes):
        nodes = self.project(rows)
        for message, update, norm in zip(self.messages, self.updates, self.norms):
            normalized = norm(nodes)
            messages = F.silu(message(torch.cat((normalized[source], edge_values), dim=1)))
            aggregate = torch.zeros_like(nodes).index_add(0, target, messages) / count
            nodes = nodes + update(torch.cat((normalized, aggregate), dim=1)) / math.sqrt(max(1, len(self.messages)))
        shape = (len(counts), self.config.width)
        mean = nodes.new_zeros(shape).index_add(0, graph_index, nodes) / counts
        maximum = nodes.new_full(shape, -torch.inf).scatter_reduce(
            0, graph_index.unsqueeze(1).expand_as(nodes), nodes, reduce="amax", include_self=True)
        attention = grouped_log_softmax(self.read_attention(nodes).squeeze(1), graph_index, len(counts)).exp()
        weighted = nodes.new_zeros(shape).index_add(0, graph_index, attention.unsqueeze(1) * nodes)
        global_nodes = nodes[global_indices]
        pooled = self.readout(torch.cat((mean, maximum, weighted, global_nodes, sizes), 1))
        return nodes, pooled

    def _pack_graphs(self, observations):
        rows, sources, targets, edge_values, graph_ids = [], [], [], [], []
        identities, globals_, sizes, offset = [], [], [], 0
        for index, raw in enumerate(observations):
            values, identity, source, target, features = self._prepared(
                "graphs", (raw,), lambda: self._graph_tensors(raw))
            rows.append(values)
            sources.append(source + offset)
            targets.append(target + offset)
            edge_values.append(features)
            graph_ids.append(torch.full((len(values),), index, dtype=torch.long))
            identities.append({key: value + offset for key, value in identity.items()})
            globals_.append(identity[("global", 0)] + offset)
            sizes.append([math.log1p(len(identity)) / 5])
            offset += len(values)
        rows, source, target, edge_values, graph_index = (
            torch.cat(parts) for parts in (rows, sources, targets, edge_values, graph_ids))
        count = torch.bincount(target, minlength=len(rows)).to(torch.float32).unsqueeze(1).clamp_min(1)
        counts = torch.bincount(graph_index, minlength=len(observations)).unsqueeze(1)
        return (rows, source, target, edge_values, count, graph_index, counts,
                torch.tensor(globals_, dtype=torch.long), torch.tensor(sizes, dtype=torch.float32), identities)

    @staticmethod
    def _graph_tensors(raw):
        rows, identity, edges = TransportPolicyValue._graph_features(raw)
        return (torch.tensor(rows, dtype=torch.float32), identity,
                torch.tensor([item[0] for item in edges], dtype=torch.long),
                torch.tensor([item[1] for item in edges], dtype=torch.long),
                torch.tensor([item[2] for item in edges], dtype=torch.float32).reshape(-1, EDGE_DIM))

    @staticmethod
    def _plan_features(observation, actions, identity):
        from .native import native_module
        native = native_module()
        if hasattr(native, "plan_features") and all(item.get("type") == "plan" for item in actions):
            buffers = native.plan_features(observation, actions, identity)
            columns = {"descriptors": 36, "segment_positions": 2, "durations": 3, "costs": 4}
            result = {}
            for name, buffer in buffers.items():
                dtype = torch.float32 if name in columns else torch.long
                value = torch.frombuffer(buffer, dtype=dtype) if buffer else torch.empty(0, dtype=dtype)
                result[name] = value.reshape(-1, columns[name]) if name in columns else value
            return result
        return TransportPolicyValue._reference_plan_features(observation, actions, identity)

    @staticmethod
    def _reference_plan_features(observation, actions, identity):
        command_sources, source_commands, descriptors, command_plan, command_position = [], [], [], [], []
        segment_starts, segment_ends, segment_positions, segment_commands = [], [], [], []
        durations, costs, objects = [], [], []
        count = 0
        root_context = action_context(observation)
        root_stations = {station["id"]: station for station in observation.get("stations", [])}
        feature_cache, preview_cache = {}, {}
        contexts = {(): root_context}
        aggregates = {(): action_aggregates(root_stations, root_context)}
        for candidate in actions:
            current = observation
            prefix = ()
            objects.append(identity.get(object_key(candidate), identity[("global", 0)]))
            duration = candidate.get("duration", 1)
            durations.append([float(duration == value) for value in (1, 2, 4)])
            cost = candidate.get("public_cost", {})
            costs.append([cost.get("estimated_additional_tunnels", cost.get("estimated_tunnels", 0)) / 8,
                          cost.get("tunnel_budget", 0) / 8,
                          float(cost.get("complete_geometry", False)), float(bool(cost))])
            plan_commands = commands(candidate)
            for position, action in enumerate(plan_commands):
                if position >= 3:
                    raise ValueError("a plan may contain at most three commands")
                keys = [("line", action.get("line")), ("station", action.get("station")),
                        ("train", action.get("train")), ("train", action.get("target"))]
                keys += [("station", stop) for stop in action.get("stops", [])]
                indices = [identity[key] for key in keys if key in identity]
                indices = indices or [identity[("global", 0)]]
                command_sources.extend(indices)
                source_commands.extend([len(descriptors)] * len(indices))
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
                    segment_commands.extend([len(descriptors)] * len(pairs))
                path = (*prefix, id(action))
                if path not in feature_cache:
                    if prefix not in contexts:
                        contexts[prefix] = action_context(current)
                        aggregates[prefix] = action_aggregates(root_stations, contexts[prefix])
                    feature_cache[path] = action_features(current, action, architecture_version=3,
                                                          stations=root_stations, context=contexts[prefix],
                                                          aggregates=aggregates[prefix])
                descriptors.append(feature_cache[path])
                command_plan.append(count)
                command_position.append(position)
                if position + 1 < len(plan_commands):
                    if path not in preview_cache:
                        preview_cache[path] = preview(current, action, isolate=False)
                    current = preview_cache[path]
                prefix = path
            count += 1
        floats = {"descriptors": descriptors, "segment_positions": segment_positions,
                  "durations": durations, "costs": costs}
        integers = {"command_sources": command_sources, "source_commands": source_commands,
                    "command_plan": command_plan, "command_position": command_position,
                    "segment_starts": segment_starts, "segment_ends": segment_ends,
                    "segment_commands": segment_commands, "objects": objects}
        result = {**{name: torch.tensor(values, dtype=torch.long) for name, values in integers.items()},
                  **{name: torch.tensor(values, dtype=torch.float32) for name, values in floats.items()}}
        result["segment_positions"] = result["segment_positions"].reshape(-1, 2)
        return result

    def _route_embeddings(self, nodes, starts, ends, positions):
        if len(starts) <= 2 * len(nodes):
            return self.route_segments(torch.cat((nodes.index_select(0, starts),
                                                   nodes.index_select(0, ends), positions), 1))
        # Many candidate routes reuse the same station nodes. Project each node
        # once, rather than repeating the large linear transform for every leg.
        # Keep the existing parameters/checkpoint names and the final SiLU.
        linear = self.route_segments[0]
        width = self.config.width
        first = F.linear(nodes, linear.weight[:, :width])
        second = F.linear(nodes, linear.weight[:, width:2 * width])
        geometry = F.linear(positions, linear.weight[:, 2 * width:], linear.bias)
        return self.route_segments[1](first.index_select(0, starts) + second.index_select(0, ends) + geometry)

    def plan_embeddings(self, observations, action_lists, encoded):
        nodes, identities, _ = encoded
        width = self.config.width
        parts = defaultdict(list)
        command_offset = plan_offset = 0
        for graph_index, (observation, actions, identity) in enumerate(zip(observations, action_lists, identities)):
            if not actions:
                raise ValueError("each observation needs at least one candidate action")
            node_offset = min(identity.values())
            local_identity = {key: value - node_offset for key, value in identity.items()}
            features = self._prepared("plans", (observation, actions),
                                      lambda: self._plan_features(observation, actions, local_identity))
            if self.config.architecture_version >= 5:
                operands = self._prepared("operands", (observation, actions),
                                          lambda: self._operand_features(actions, local_identity))
                features = {**features, **operands}
            for name, values in features.items():
                offset = (node_offset if name in {"command_sources", "segment_starts", "segment_ends", "objects", "operand_nodes"}
                          else command_offset if name in {"source_commands", "segment_commands"}
                          else plan_offset if name == "command_plan" else 0)
                parts[name].append(values + offset if offset else values)
            parts["graph_ids"].append(torch.full((len(actions),), graph_index, dtype=torch.long))
            command_offset += len(features["descriptors"])
            plan_offset += len(actions)
        data = {name: torch.cat(values).to(nodes.device) for name, values in parts.items()}
        source_index = data["source_commands"]
        local = nodes.new_zeros((command_offset, width)).index_add(
            0, source_index, nodes.index_select(0, data["command_sources"]))
        local = local / torch.bincount(source_index, minlength=command_offset).unsqueeze(1)
        if data["segment_commands"].numel():
            segments = self._route_embeddings(nodes, data["segment_starts"], data["segment_ends"],
                                              data["segment_positions"].reshape(-1, 2))
            indices = data["segment_commands"]
            summed = local.new_zeros(local.shape).index_add(0, indices, segments)
            sizes = torch.bincount(indices, minlength=command_offset).unsqueeze(1).clamp_min(1)
            local = local + summed / sizes
        embedded = self.command_project(torch.cat((local, data["descriptors"]), 1))
        if self.config.architecture_version >= 5:
            masks = data["operand_masks"]
            typed = nodes.index_select(0, data["operand_nodes"].reshape(-1)).reshape(-1, 4, width)
            typed = (typed * masks.unsqueeze(-1)).reshape(-1, 4 * width)
            embedded = embedded + self.operand_project(torch.cat((typed, masks), 1))
        result = nodes.new_zeros((plan_offset, width))
        for position in range(3):
            mask = data["command_position"] == position
            if mask.any():
                indices = data["command_plan"][mask]
                result = result.index_copy(0, indices, self.plan_memory(embedded[mask], result.index_select(0, indices)))
        result = result + self.duration_embedding(data["durations"]) + self.cost_embedding(data["costs"])
        return result, data["graph_ids"], nodes.index_select(0, data["objects"])

    @staticmethod
    def _operand_features(candidates, identities):
        indices, masks = [], []
        fallback = identities[("global", 0)]
        for candidate in candidates:
            for action in commands(candidate):
                roles = [("train", action.get("train")), ("train", action.get("target")),
                         ("line", action.get("line")), ("station", action.get("station"))]
                indices.append([identities.get(role, fallback) for role in roles])
                masks.append([float(role in identities) for role in roles])
        return {"operand_nodes": torch.tensor(indices, dtype=torch.long),
                "operand_masks": torch.tensor(masks, dtype=torch.float32)}

    def score_batch(self, observations, action_lists, encoded, hidden):
        embeddings, graph_ids, objects = self.plan_embeddings(observations, action_lists, encoded)
        raw = self.action_head(torch.cat((hidden[graph_ids], embeddings), 1)).squeeze(-1)
        family_scores = self.family_head(hidden)
        hierarchy = self._prepared("hierarchies", tuple(action_lists), lambda: self._hierarchy(action_lists))
        family_graphs, family_indices, object_families, candidate_objects, representatives = (
            value.to(raw.device) for value in hierarchy[:-1])
        sizes = hierarchy[-1]
        # The object head is identical for every candidate targeting that object.
        object_scores = self.object_head(torch.cat((hidden[graph_ids[representatives]], objects[representatives]), 1)).squeeze(-1)
        if self.config.actor_distribution == "joint":
            # A single normalization lets plan quality change object/family
            # marginals. Keep the same heads and typed proposal prior so this
            # opt-in changes the factorization, not inputs or network capacity.
            priors = torch.cat([self.exploration_prior(actions) for actions in action_lists])
            family_energy = family_scores[family_graphs, family_indices][object_families]
            energy = raw + (object_scores + family_energy)[candidate_objects] + priors.log()
            scores = grouped_log_softmax(energy, graph_ids, len(action_lists))
            return list(scores.split(sizes)), self.value_head(hidden).squeeze(-1) * self.return_scale
        family_log = grouped_log_softmax(family_scores[family_graphs, family_indices], family_graphs, len(action_lists))
        object_log = grouped_log_softmax(object_scores, object_families, len(family_indices))
        local_log = grouped_log_softmax(raw, candidate_objects, len(representatives))
        scores = local_log + (object_log + family_log[object_families])[candidate_objects]
        return list(scores.split(sizes)), self.value_head(hidden).squeeze(-1) * self.return_scale

    def selected_log_probabilities(self, observations, action_lists, selected_indices, encoded, hidden, *,
                                   explorations=None):
        """Differentiate exact selected hierarchical probabilities on the actual support.

        ``hidden`` is the post-GRU decision memory, as in ``score_batch``. The
        full immutable recorded catalogs determine every family/object/prior
        denominator. Only the selected (family, object) group's plan embeddings
        are computed. This is not singleton normalization or a Q-value shortcut.

        The returned ``log_probability`` includes the same global epsilon/prior
        mixture and 1e-12 floor as the current PPO likelihood. Unfloored policy
        factors and every parent's mass are also returned with gradients, plus
        all conditional probabilities only within each selected group. No
        value head, recurrent update, sampler, or learned-tensor cache is used.
        """
        if self.config.architecture_version not in {4, 5} or self.config.actor_distribution != "hierarchical":
            raise ValueError("selected-group probabilities require hierarchical architecture v4 or v5")
        count = len(observations)
        selected = selected_indices.tolist() if isinstance(selected_indices, torch.Tensor) else list(selected_indices)
        if not count or len(action_lists) != count or len(selected) != count:
            raise ValueError("one actual catalog and selected index are required per observation")
        if any(type(index) is not int or not 0 <= index < len(actions)
               for index, actions in zip(selected, action_lists)):
            raise ValueError("selected indices must identify actions in their full actual catalogs")
        nodes, identities, pooled = encoded
        if len(identities) != count or pooled.shape[0] != count or hidden.shape != (count, self.config.width):
            raise ValueError("encoded graphs and post-GRU hidden states must match the observation batch")
        epsilon = hidden.new_zeros(count) if explorations is None else torch.as_tensor(
            explorations, dtype=hidden.dtype, device=hidden.device)
        if epsilon.shape != (count,) or not torch.isfinite(epsilon).all() or ((epsilon < 0) | (epsilon > 1)).any():
            raise ValueError("one finite exploration probability in [0, 1] is required per observation")

        hierarchy = self._prepared("hierarchies", tuple(action_lists), lambda: self._hierarchy(action_lists))
        family_graphs, family_indices, object_families, candidate_objects, representatives = (
            value.to(nodes.device) for value in hierarchy[:-1])
        sizes = hierarchy[-1]
        offsets, offset = [], 0
        for size in sizes:
            offsets.append(offset)
            offset += size
        object_graphs = family_graphs[object_families]
        object_keys = tuple(object_key(action_lists[graph][representative - offsets[graph]])
                            for graph, representative in zip(object_graphs.tolist(), representatives.tolist()))
        object_nodes = torch.tensor([identity.get(key, identity[("global", 0)])
                                     for identity, key in zip((identities[graph] for graph in object_graphs.tolist()),
                                                              object_keys)], device=nodes.device, dtype=torch.long)
        family_scores = self.family_head(hidden)
        object_scores = self.object_head(torch.cat((hidden[object_graphs], nodes[object_nodes]), 1)).squeeze(-1)
        family_log = grouped_log_softmax(family_scores[family_graphs, family_indices], family_graphs, count)
        object_log = grouped_log_softmax(object_scores, object_families, len(family_indices))
        group_log = object_log + family_log[object_families]

        def catalog_groups():
            # Stable sublist identities let existing CPU plan-feature caches be
            # reused across epochs; these contain only input references/indices.
            indices = [[] for _ in range(len(representatives))]
            for graph, (start, size) in enumerate(zip(offsets, sizes)):
                for index, group in enumerate(hierarchy[3][start:start + size].tolist()):
                    indices[group].append(index)
            actions = [[action_lists[graph][index] for index in indices[group]]
                       for group, graph in enumerate(object_graphs.tolist())]
            return indices, actions

        grouped_indices, grouped_actions = self._prepared("catalog_groups", tuple(action_lists), catalog_groups)
        flat_selected = torch.tensor([start + index for start, index in zip(offsets, selected)],
                                     device=nodes.device, dtype=torch.long)
        selected_groups = candidate_objects[flat_selected]
        local_actions = [grouped_actions[group] for group in selected_groups.tolist()]
        local_indices = [grouped_indices[group].index(index) for group, index in zip(selected_groups.tolist(), selected)]
        embeddings, graph_ids, _ = self.plan_embeddings(observations, local_actions, encoded)
        raw = self.action_head(torch.cat((hidden[graph_ids], embeddings), 1)).squeeze(-1)
        local_log = grouped_log_softmax(raw, graph_ids, count)
        local_sizes = [len(actions) for actions in local_actions]
        conditional_logs = tuple(local_log.split(local_sizes))
        conditional_log = torch.stack([values[index] for values, index in zip(conditional_logs, local_indices)])
        selected_families = object_families[selected_groups]
        parent_log = group_log[selected_groups]
        policy_log = parent_log + conditional_log

        family_counts = torch.bincount(family_graphs, minlength=count)
        object_counts = torch.bincount(object_families, minlength=len(family_indices))
        group_sizes = torch.bincount(candidate_objects, minlength=len(representatives))
        parent_denominators = family_counts[object_graphs] * object_counts[object_families]
        group_prior = parent_denominators.to(hidden.dtype).reciprocal()
        prior = (parent_denominators[selected_groups] * group_sizes[selected_groups]).to(hidden.dtype).reciprocal()
        mixture = (1 - epsilon) * policy_log.exp() + epsilon * prior
        return {"log_probability": mixture.clamp_min(1e-12).log(),
                "policy_log_probability": policy_log,
                "family_log_probability": family_log[selected_families],
                "object_log_probability": object_log[selected_groups],
                "parent_log_probability": parent_log,
                "conditional_log_probability": conditional_log,
                "log_prior": prior.log(),
                "group_policy_log_probabilities": group_log,
                "group_log_priors": group_prior.log(),
                "group_graph_indices": object_graphs,
                "group_family_indices": family_indices[object_families],
                "group_object_keys": object_keys,
                "group_sizes": group_sizes,
                "selected_group_indices": selected_groups,
                "conditional_log_probabilities": conditional_logs,
                "selected_local_indices": torch.tensor(local_indices, device=nodes.device, dtype=torch.long),
                "selected_candidate_indices": tuple(tuple(grouped_indices[group]) for group in selected_groups.tolist())}

    @staticmethod
    def _hierarchy(action_lists):
        family_graphs, family_indices = [], []
        object_families, object_representatives, candidate_objects = [], [], []
        sizes, offset = [], 0
        for graph_index, actions in enumerate(action_lists):
            if not actions:
                raise ValueError("each observation needs at least one candidate action")
            groups = defaultdict(lambda: defaultdict(list))
            for index, action in enumerate(actions):
                groups[family(action)][object_key(action)].append(index)
            local_objects = [0] * len(actions)
            for kind, grouped_objects in groups.items():
                family_index = len(family_graphs)
                family_graphs.append(graph_index)
                family_indices.append(FAMILIES.index(kind))
                for indices in grouped_objects.values():
                    object_index = len(object_families)
                    object_families.append(family_index)
                    object_representatives.append(offset + indices[0])
                    for index in indices:
                        local_objects[index] = object_index
            candidate_objects.extend(local_objects)
            sizes.append(len(actions))
            offset += len(actions)
        family_graphs = torch.tensor(family_graphs, dtype=torch.long)
        object_families = torch.tensor(object_families, dtype=torch.long, device="cpu")
        candidate_objects = torch.tensor(candidate_objects, dtype=torch.long, device="cpu")
        representatives = torch.tensor(object_representatives, dtype=torch.long)
        return family_graphs, torch.tensor(family_indices), object_families, candidate_objects, representatives, sizes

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
