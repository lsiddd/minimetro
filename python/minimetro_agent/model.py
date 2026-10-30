"""A small object graph encoder, recurrent policy and expected-return head.

No learned dynamics: hypothetical transport always runs in the Rust engine.
"""
from __future__ import annotations

import copy
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass
import warnings

import numpy as np
import torch
from torch import nn

from .actions import UPGRADE_TYPES, action_context, action_features, catalog
from .contracts import Decision, plan, public_observation

SHAPES = ("circle", "triangle", "square", "pentagon", "star", "diamond",
          "cross", "wedge", "egg", "gem")
TOKEN_DIM = 40
EDGE_DIM = 8


def queue_shapes(values):
    result = []
    for value in values or []:
        if isinstance(value, list):
            result.extend(queue_shapes(value))
        elif isinstance(value, dict):
            result.append(str(value.get("destination", value.get("shape", "circle"))).lower())
        else:
            result.append(str(value).lower())
    return result


def encode_objects(observation, *, architecture_version=1):
    rows, identities, edges = [], {}, []

    def node(identity, kind, x=0.0, y=0.0):
        row = [0.0] * TOKEN_DIM
        row[kind] = 1.0
        row[4:6] = [float(x) / 1000, float(y) / 1000]
        identities[identity] = len(rows)
        rows.append(row)
        return row

    def edge(source, target, kind, order=0.0):
        features = [0.0] * EDGE_DIM
        features[kind] = 1.0
        features[5] = order
        edges.append((source, target, features))

    for station in sorted(observation.get("stations", []), key=lambda value: value["id"]):
        row = node(("station", station["id"]), 0, station["x"], station["y"])
        shape = str(station.get("shape", "circle")).lower()
        if shape in SHAPES:
            row[6 + SHAPES.index(shape)] = 1.0
        shapes = queue_shapes(station.get("queue", []))
        for index, target in enumerate(SHAPES):
            row[16 + index] = shapes.count(target) / 24
        row[26] = len(shapes) / 24
        row[27] = float(station.get("pressure", 0))
        row[28] = float(station.get("interchange", False))
    for line in sorted(observation.get("lines", []), key=lambda value: value["index"]):
        row = node(("line", line["index"]), 1)
        row[29] = line["index"] / 7
        row[30] = len(line.get("stops", [])) / 32
        row[31] = float(line.get("closed", False))
    for train in sorted(observation.get("trains", []), key=lambda value: value["id"]):
        row = node(("train", train["id"]), 2, train.get("x", 0), train.get("y", 0))
        shapes = queue_shapes(train.get("passengers", []))
        for index, shape in enumerate(SHAPES):
            row[16 + index] = shapes.count(shape) / 24
        row[26] = len(shapes) / 24
        row[29] = train.get("line", 0) / 7
        row[32] = train.get("carriages", 0) / 4
        row[33] = float(train.get("angle", 0)) / 6.283185307
    global_row = node(("global", 0), 3)
    stock = observation.get("stock", {})
    global_row[26] = float(observation.get("score", 0)) / 1000
    global_row[27] = float(observation.get("elapsed_seconds", 0)) / 600
    for offset, name in enumerate(("locomotives", "carriages", "tunnels", "interchanges", "unlocked_lines")):
        global_row[29 + offset] = float(stock.get(name, 0)) / 8
    if architecture_version >= 2:
        offers = [str(value).lower() for value in observation.get("upgrade_offers") or []]
        for offset, name in enumerate(UPGRADE_TYPES):
            global_row[34 + offset] = offers.count(name)
        global_row[38] = float(bool(offers))
    global_index = identities[("global", 0)]
    for index in range(len(rows)):
        edge(index, global_index, 0)
        edge(global_index, index, 0)
    for line in observation.get("lines", []):
        line_index = identities[("line", line["index"])]
        stops = [identities[("station", station)] for station in line.get("stops", [])
                 if ("station", station) in identities]
        for offset, station in enumerate(stops):
            edge(station, line_index, 1, offset / max(1, len(stops) - 1))
            edge(line_index, station, 1, offset / max(1, len(stops) - 1))
        pairs = list(zip(stops, stops[1:]))
        if line.get("closed") and len(stops) > 2:
            pairs.append((stops[-1], stops[0]))
        for first, second in pairs:
            edge(first, second, 2, 1.0)
            edge(second, first, 2, -1.0)
    for train in observation.get("trains", []):
        line_index = identities.get(("line", train.get("line")))
        if line_index is not None:
            train_index = identities[("train", train["id"])]
            edge(train_index, line_index, 3)
            edge(line_index, train_index, 3)
    return rows, identities, edges


@dataclass
class ModelConfig:
    width: int = 64
    graph_layers: int = 2
    architecture_version: int = 3
    shaping_coefficient: float = 1.0
    actor_distribution: str = "hierarchical"

    def __post_init__(self):
        if self.width < 1 or self.graph_layers < 0:
            raise ValueError("model width must be positive and graph layers non-negative")
        if self.architecture_version not in {1, 2, 3, 4, 5, 6}:
            raise ValueError(f"unsupported model architecture: {self.architecture_version}")
        if not math.isfinite(self.shaping_coefficient) or self.shaping_coefficient < 0:
            raise ValueError("shaping coefficient must be finite and non-negative")
        if self.architecture_version == 6 and self.shaping_coefficient != 0:
            raise ValueError("architecture 6 Q-learning requires shaping_coefficient=0")
        if self.actor_distribution not in ("hierarchical", "joint"):
            raise ValueError("actor_distribution must be hierarchical or joint")
        if self.actor_distribution == "joint" and self.architecture_version not in {4, 5}:
            raise ValueError("joint actor_distribution requires architecture_version=4 or 5")

    @classmethod
    def from_checkpoint(cls, value):
        config = dict(value)
        if "architecture_version" not in config:
            warnings.warn("Loading legacy model architecture v1; ordered route encoding requires a new v2 run.",
                          UserWarning, stacklevel=2)
            config["architecture_version"] = 1
        return cls(**config)


class ObjectPolicyValue(nn.Module):
    def __init__(self, config: ModelConfig | None = None):
        super().__init__()
        self.config = config or ModelConfig()
        width = self.config.width
        self.project = nn.Sequential(nn.Linear(TOKEN_DIM, width), nn.Tanh())
        self.messages = nn.ModuleList(nn.Linear(width + EDGE_DIM, width) for _ in range(self.config.graph_layers))
        self.updates = nn.ModuleList(nn.Linear(2 * width, width) for _ in range(self.config.graph_layers))
        self.memory = nn.GRUCell(width, width)
        if self.config.architecture_version >= 2:
            self.route_segments = nn.Sequential(nn.Linear(2 * width + 2, width), nn.Tanh())
        action_dim = 36 if self.config.architecture_version >= 3 else 20
        self.action_head = nn.Sequential(nn.Linear(2 * width + action_dim, width), nn.Tanh(), nn.Linear(width, 1))
        self.value_head = nn.Sequential(nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 1))
        # Return scaling is fitted from complete policy trajectories, saved with
        # the checkpoint, and inverted before any planner comparison.
        self.register_buffer("return_scale", torch.tensor(10.0))

    def initial_state(self, batch_size=1):
        return torch.zeros(batch_size, self.config.width, device=self.return_scale.device)

    def candidates(self, observation):
        return catalog(observation)

    def candidate_plan(self, action):
        return plan([action])

    def potential(self, observation):
        """Visible service potential; terminal states have no remaining potential.

        PPO uses r + gamma*Phi(next) - Phi(now). Complete undiscounted
        returns still equal delivered passengers minus the initial potential.
        The value head predicts shaped returns; public values add Phi back.
        """
        if self.config.shaping_coefficient == 0 or self.config.architecture_version < 3 or observation.get("terminal"):
            return 0.0
        _, _, covered, served = action_context(observation)
        stations = observation.get("stations", [])
        queues = sum(len(station.get("queue", [])) for station in stations)
        pressure = sum(float(station.get("pressure", 0)) ** 2 for station in stations)
        return self.config.shaping_coefficient * (0.5 * len(covered) + 2.0 * len(served) - 0.05 * queues - pressure)

    def exploration_prior(self, actions):
        """Give action families equal proposal mass, independent of catalog size.

        This is a grammar correction, with no preferred route or action type.
        Legacy checkpoints retain their original uniform-candidate distribution.
        """
        if self.config.architecture_version < 3:
            return self.return_scale.new_full((len(actions),), 1 / len(actions))
        counts = Counter(action["type"] for action in actions)
        return self.return_scale.new_tensor([1 / (len(counts) * counts[action["type"]]) for action in actions])

    def forward(self, observation, actions, hidden=None, *, contexts=None):
        logits, values, next_hidden = self.forward_batch([observation], [actions], hidden, contexts=contexts)
        return logits[0], values[0], next_hidden

    def encode_batch(self, observations, *, contexts=None):
        """Encode disjoint public graphs together; no recurrent state is changed."""
        if not observations:
            raise ValueError("model batch must contain at least one observation")
        rows, identities, edges, graph_ids = [], [], [], []
        for graph_index, observation in enumerate(observations):
            graph_rows, graph_identities, graph_edges = encode_objects(
                public_observation(observation), architecture_version=self.config.architecture_version)
            offset = len(rows)
            rows.extend(graph_rows)
            identities.append({identity: index + offset for identity, index in graph_identities.items()})
            edges.extend((source + offset, target + offset, values) for source, target, values in graph_edges)
            graph_ids.extend([graph_index] * len(graph_rows))
        device = self.return_scale.device
        nodes = self.project(torch.tensor(rows, dtype=torch.float32, device=device))
        source = torch.tensor([item[0] for item in edges], dtype=torch.long, device=device)
        target = torch.tensor([item[1] for item in edges], dtype=torch.long, device=device)
        edge_values = torch.tensor([item[2] for item in edges], dtype=torch.float32, device=device)
        for message, update in zip(self.messages, self.updates):
            messages = torch.tanh(message(torch.cat((nodes[source], edge_values), dim=1)))
            aggregate = torch.zeros_like(nodes).index_add(0, target, messages)
            count = torch.zeros(len(rows), 1, device=device).index_add(
                0, target, torch.ones(len(edges), 1, device=device)
            ).clamp_min(1)
            nodes = torch.tanh(update(torch.cat((nodes, aggregate / count), dim=1)))
        graph_index = torch.tensor(graph_ids, dtype=torch.long, device=device)
        pooled = nodes.new_zeros((len(observations), self.config.width)).index_add(0, graph_index, nodes)
        counts = torch.bincount(graph_index, minlength=len(observations)).unsqueeze(1)
        return nodes, identities, pooled / counts

    def score_batch(self, observations, action_lists, encoded, hidden):
        """Score variable-sized action catalogs with shared tensor operations."""
        nodes, identities, pooled = encoded
        device = nodes.device
        action_graphs, descriptors, targets, target_actions = [], [], [], []
        segment_sources, segment_targets, segment_positions, segment_actions = [], [], [], []
        sizes = []
        for graph_index, (observation, actions, identity) in enumerate(zip(observations, action_lists, identities)):
            if not actions:
                raise ValueError("each observation needs at least one candidate action")
            sizes.append(len(actions))
            stations = {station["id"]: station for station in observation.get("stations", [])}
            context = action_context(observation) if self.config.architecture_version >= 3 else None
            for action in actions:
                action_index = len(action_graphs)
                action_graphs.append(graph_index)
                descriptors.append(action_features(observation, action, stations=stations,
                                                   architecture_version=self.config.architecture_version,
                                                   context=context))
                local_targets = [identity[key] for key in
                                 (("line", action.get("line")), ("station", action.get("station")),
                                  ("train", action.get("train")), ("train", action.get("target")))
                                 if key in identity]
                route = [identity[("station", station)] for station in action.get("stops", [])
                         if ("station", station) in identity]
                local_targets.extend(route)
                targets.extend(local_targets)
                target_actions.extend([action_index] * len(local_targets))
                if self.config.architecture_version >= 2 and len(route) > 1:
                    pairs = list(zip(route, route[1:]))
                    if action.get("closed") and len(route) > 2:
                        pairs.append((route[-1], route[0]))
                    for index, (source, target) in enumerate(pairs):
                        segment_sources.append(source)
                        segment_targets.append(target)
                        segment_positions.append((index / len(pairs), (index + 1) / len(pairs)))
                        segment_actions.append(action_index)
        action_index = torch.tensor(action_graphs, dtype=torch.long, device=device)
        local = nodes.new_zeros((len(action_graphs), self.config.width))
        counts = nodes.new_zeros((len(action_graphs), 1))
        if targets:
            target_index = torch.tensor(targets, dtype=torch.long, device=device)
            target_action = torch.tensor(target_actions, dtype=torch.long, device=device)
            local = local.index_add(0, target_action, nodes[target_index])
            counts = counts.index_add(0, target_action, nodes.new_ones((len(targets), 1)))
        local = torch.where(counts > 0, local / counts.clamp_min(1), pooled[action_index])
        if segment_sources:
            source_index = torch.tensor(segment_sources, dtype=torch.long, device=device)
            target_index = torch.tensor(segment_targets, dtype=torch.long, device=device)
            positions = nodes.new_tensor(segment_positions)
            segments = self.route_segments(torch.cat((nodes[source_index], nodes[target_index], positions), dim=1))
            segment_action = torch.tensor(segment_actions, dtype=torch.long, device=device)
            route_values = local.new_zeros(local.shape).index_add(0, segment_action, segments)
            route_counts = counts.new_zeros(counts.shape).index_add(0, segment_action,
                                                                   counts.new_ones((len(segments), 1)))
            local = local + route_values / route_counts.clamp_min(1)
        action_rows = torch.cat((hidden[action_index], local, nodes.new_tensor(descriptors)), dim=1)
        logits = self.action_head(action_rows).squeeze(-1)
        if self.config.architecture_version >= 3:
            logits = logits + torch.cat([self.exploration_prior(actions).log() for actions in action_lists])
        values = self.value_head(hidden).squeeze(-1) * self.return_scale
        return list(logits.split(sizes)), values

    def forward_batch(self, observations, action_lists, hidden=None, *, contexts=None):
        if len(observations) != len(action_lists):
            raise ValueError("provide one action catalog per observation")
        encoded = self.encode_batch(observations, contexts=contexts)
        hidden = self.initial_state(len(observations)) if hidden is None else hidden
        if hidden.shape != (len(observations), self.config.width):
            raise ValueError("hidden state must have shape (batch_size, model_width)")
        hidden = self.memory(encoded[2], hidden)
        logits, values = self.score_batch(observations, action_lists, encoded, hidden)
        return logits, values, hidden


def candidate_catalogs(policies, observations):
    """Keep catalog order while independent policies use an optional shared pool."""
    executor = getattr(policies[0], "candidate_executor", None)
    if executor is None or any(getattr(policy, "candidate_executor", None) is not executor for policy in policies):
        return [policy.available_candidates(observation) for policy, observation in zip(policies, observations)]
    futures = [executor.submit(policy.available_candidates, observation)
               for policy, observation in zip(policies, observations)]
    choices, error = [], None
    for future in futures:
        try:
            choices.append(future.result())
        except BaseException as caught:
            error = error or caught
    if error is not None:
        raise error
    return choices


class NeuralPolicy:
    name = "policy"

    def __init__(self, model, *, seed=0, exploration=0.0, retain_inputs=False):
        if getattr(getattr(model, "config", None), "architecture_version", None) == 6 and type(self) is NeuralPolicy:
            raise ValueError("architecture 6 requires QPolicy; use policy_for_model or load_policy")
        self.model = model
        self.retain_inputs = retain_inputs
        self.candidate_executor = None
        self.rng = np.random.default_rng(seed)
        self.exploration = exploration
        self.hidden = model.initial_state()
        self.context = [0.0] * 32
        self.last_observation = None
        self.last_proposal = plan()
        self.hold_until = -1
        self.hold_observation = None
        self.rejected_plans = {}
        self.last_candidate = None
        self.confirmed_action = None

    def reset(self):
        self.hidden = self.model.initial_state()
        self.context = [0.0] * 32
        self.last_observation = None
        self.last_proposal = plan()
        self.hold_until = -1
        self.hold_observation = None
        self.rejected_plans.clear()
        self.last_candidate = None
        self.confirmed_action = None

    def reseed(self, seed):
        self.rng = np.random.default_rng(seed)

    def fork(self):
        value = type(self)(self.model, exploration=self.exploration)
        value.hidden = self.hidden.detach().clone()
        value.rng.bit_generator.state = copy.deepcopy(self.rng.bit_generator.state)
        value.context = copy.deepcopy(self.context) if isinstance(self.context, dict) else list(self.context)
        value.last_observation = copy.deepcopy(self.last_observation)
        value.last_proposal = copy.deepcopy(self.last_proposal)
        value.hold_until = self.hold_until
        value.hold_observation = copy.deepcopy(self.hold_observation)
        value.rejected_plans = dict(self.rejected_plans)
        value.last_candidate = copy.deepcopy(self.last_candidate)
        value.confirmed_action = self.confirmed_action
        return value

    @staticmethod
    def rejection_state(observation):
        """Public resources/topology, excluding clocks and sensor-coordinate jitter.

        Public positions are quantized under changing map zoom; normal gameplay
        does not relocate existing stations. A short TTL also bounds reuse in
        editable scenarios where positions can change without new station IDs.
        """
        return (observation.get("map"), observation.get("mode"),
                tuple(sorted(observation.get("stock", {}).items())),
                tuple(sorted((row["index"], tuple(row.get("stops", [])), bool(row.get("closed")))
                             for row in observation.get("lines", []))),
                tuple(sorted((row["id"], bool(row.get("interchange")))
                             for row in observation.get("stations", []))),
                tuple(sorted((row["id"], row.get("line"), row.get("carriages", 0))
                             for row in observation.get("trains", []))))

    @staticmethod
    def plan_identity(proposal):
        # Option duration cannot make a rejected command valid.
        return json.dumps(proposal["actions"], sort_keys=True, separators=(",", ":"))

    def remember_rejection(self, observation, proposal):
        if self.model.config.architecture_version >= 4:
            identity = (self.rejection_state(observation), self.plan_identity(proposal))
            # Occupied old rails can free resources without a topology change;
            # retry after four simulated seconds rather than masking forever.
            self.rejected_plans[identity] = int(observation.get("tick", 0)) + 240

    def available_candidates(self, observation):
        actions = self.model.candidates(observation)
        if not self.rejected_plans:
            return actions
        tick = int(observation.get("tick", 0))
        state = self.rejection_state(observation)
        self.rejected_plans = {key: end for key, end in self.rejected_plans.items()
                               if end > tick and key[0] == state}
        available = [action for action in actions
                     if (state, self.plan_identity(self.model.candidate_plan(action))) not in self.rejected_plans]
        # The ordinary grammar always contains wait. Retain a safe fallback for
        # custom catalogs rather than producing an empty categorical policy.
        return available or [next((action for action in actions
                                   if self.model.candidate_plan(action) == plan()), actions[0])]

    def observe_transition(self, before, decision, following, outcomes, executed_ticks):
        if self.model.config.architecture_version >= 4:
            from .planner import rejected
            from .transport_features import transition_context
            if rejected(outcomes):
                self.remember_rejection(before, decision.plan)
            self.context = transition_context(before, decision.plan, following, outcomes, executed_ticks)
            if self.model.config.architecture_version >= 5:
                training = decision.training or {}
                candidate = (training["catalog"][training["action_index"]] if training.get("catalog")
                             else {"type": "plan", "actions": decision.plan["actions"],
                                   "duration": decision.diagnostics.get("duration", 1)})
                self.confirmed_action = not rejected(outcomes) if outcomes is not None else None
                self.context = {"schema_version": 2, "transition": self.context,
                                "previous_observation": public_observation(before),
                                "previous_candidate": copy.deepcopy(candidate)}

    def confirm_previous(self, observation, previous_plan):
        """Deployment feedback contains accepted commands, never assumed proposals."""
        if self.model.config.architecture_version >= 4 and self.last_observation is not None:
            from .transport_features import transition_context
            if self.model.config.architecture_version >= 5:
                # The host reports accepted commands, including when a proposal
                # expired. Keep its result across held sensor frames; an empty
                # later acknowledgement must not undo a confirmed action.
                if self.confirmed_action is None:
                    self.confirmed_action = self.plan_identity(previous_plan) == self.plan_identity(self.last_proposal)
                if not self.confirmed_action:
                    self.hold_until = min(self.hold_until, int(observation.get("tick", 0)))
                outcome = {"accepted": self.confirmed_action}
                self.context = {"schema_version": 2,
                                "transition": transition_context(self.last_observation, self.last_proposal,
                                    observation, outcome, max(0, observation.get("tick", 0) - self.last_observation.get("tick", 0))),
                                "previous_observation": public_observation(self.last_observation),
                                "previous_candidate": copy.deepcopy(self.last_candidate)}
                return
            self.context = transition_context(self.last_observation, previous_plan, observation, None,
                                              max(0, observation.get("tick", 0) - self.last_observation.get("tick", 0)))

    def consume(self, observation):
        """Remember a visible frame without sampling or submitting an action."""
        if self.model.config.architecture_version >= 4:
            # V4 recurrence advances at decisions, matching accelerated collection.
            # Sensor frequency must not silently change the recurrent dynamics.
            return
        with torch.no_grad():
            _, _, self.hidden = self.model(observation, [{"type": "wait"}], self.hidden)
        self.hidden = self.hidden.detach()

    def act(self, observation, *, deterministic=False):
        return self.act_batch([self], [observation], deterministic=deterministic)[0]

    @staticmethod
    def act_batch(policies, observations, *, deterministic=False):
        if len(policies) != len(observations):
            raise ValueError("provide one observation per policy")
        if not policies:
            return []
        model = policies[0].model
        if any(policy.model is not model for policy in policies):
            raise ValueError("batched policies must share the same model")
        if len({id(policy) for policy in policies}) != len(policies):
            raise ValueError("each batch slot needs an independent policy state")
        if model.config.architecture_version >= 4:
            from .plans import interrupt_hold
            held, active = {}, []
            for index, (policy, observation) in enumerate(zip(policies, observations)):
                if int(observation.get("tick", 0)) < policy.hold_until and policy.hold_observation \
                        and not interrupt_hold(policy.hold_observation, observation):
                    held[index] = Decision(plan(), {"holding": True, "hold_until": policy.hold_until})
                else:
                    active.append(index)
            if held:
                fresh = NeuralPolicy.act_batch([policies[i] for i in active], [observations[i] for i in active],
                                               deterministic=deterministic) if active else []
                held.update(zip(active, fresh))
                return [held[i] for i in range(len(policies))]
        choices = candidate_catalogs(policies, observations)
        hidden = torch.cat([policy.hidden.detach() for policy in policies], dim=0)
        from contextlib import nullcontext
        retain = model.config.architecture_version >= 4 and any(policy.retain_inputs for policy in policies)
        scope = model.cached_features() if retain else nullcontext()
        lazy = model.config.architecture_version >= 4 and getattr(model, "lazy_inference", False)
        if lazy and getattr(model.config, "actor_distribution", "hierarchical") == "joint":
            raise ValueError("joint actor_distribution requires lazy_inference=False; score the full catalog")
        with scope, torch.no_grad():
            if lazy:
                from .hierarchical import select_hierarchical
                indices, log_probabilities, values, next_hidden = select_hierarchical(
                    model, observations, choices, hidden, contexts=[policy.context for policy in policies],
                    explorations=[policy.exploration for policy in policies],
                    uniforms=[None if deterministic else float(policy.rng.random()) for policy in policies],
                    deterministic=deterministic)
                logits = [None] * len(policies)
            else:
                logits, values, next_hidden = model.forward_batch(observations, choices, hidden,
                                                                 contexts=[policy.context for policy in policies])
            if retain:
                retained = [i for i, policy in enumerate(policies) if policy.retain_inputs]
                model.remember_inputs([observations[i] for i in retained], [choices[i] for i in retained])
        decisions = []
        for offset, (policy, actions, scores) in enumerate(zip(policies, choices, logits)):
            policy.hidden = next_hidden[offset:offset + 1].detach()
            if lazy:
                index, log_probability = indices[offset], log_probabilities[offset]
            else:
                probabilities = torch.softmax(scores, dim=0).cpu().numpy()
                prior = model.exploration_prior(actions).cpu().numpy()
                mixture = (1 - policy.exploration) * probabilities + policy.exploration * prior
                if deterministic and model.config.architecture_version >= 4:
                    index = model.select_deterministic(actions, mixture)
                elif deterministic and model.config.architecture_version == 3:
                    # Choose the modal family, then its modal edit. Comparing single
                    # candidates would always favor singleton wait over many routes.
                    masses = {}
                    for action, probability in zip(actions, mixture):
                        masses[action["type"]] = masses.get(action["type"], 0.0) + probability
                    kind = max(masses, key=masses.get)
                    index = max((i for i, action in enumerate(actions) if action["type"] == kind),
                                key=lambda i: mixture[i])
                else:
                    index = int(np.argmax(mixture)) if deterministic else int(policy.rng.choice(len(actions), p=mixture))
                log_probability = float(np.log(max(float(mixture[index]), 1e-12)))
            selected_plan = model.candidate_plan(actions[index])
            diagnostics = {"value": float(values[offset]) + model.potential(observations[offset]),
                           "catalog_size": len(actions)}
            if model.config.architecture_version >= 4:
                from .plans import catalog_hash, family
                duration = actions[index].get("duration", 1)
                diagnostics.update(duration=duration, family=family(actions[index]),
                                   catalog_hash=catalog_hash(actions), grammar_version=1)
                policy.hold_until = int(observations[offset].get("tick", 0)) + duration * 60
                policy.hold_observation = public_observation(observations[offset])
            policy.last_observation = public_observation(observations[offset])
            policy.last_proposal = copy.deepcopy(selected_plan)
            if model.config.architecture_version >= 5:
                policy.last_candidate = copy.deepcopy(actions[index])
                policy.confirmed_action = None
            decisions.append(Decision(selected_plan,
                                      diagnostics,
                                      {"catalog": actions, "action_index": index,
                                       "hidden": hidden[offset:offset + 1].clone(),
                                       "context": (copy.deepcopy(policy.context) if isinstance(policy.context, dict)
                                                   else list(policy.context)),
                                       "exploration": policy.exploration,
                                       "log_probability": log_probability,
                                       "value": float(values[offset])}))
        return decisions

    def value(self, observation, memory=None):
        with torch.no_grad():
            _, value, _ = self.model(observation, [{"type": "wait"}], self.hidden if memory is None else memory,
                                    contexts=[self.context])
        return float(value) + self.model.potential(observation)


def model_payload(model):
    return {"model_config": asdict(model.config), "model_state": model.state_dict()}


def build_model(config):
    if config.architecture_version == 6:
        from .pqn import RecurrentPlanQ
        return RecurrentPlanQ(config)
    if config.architecture_version >= 4:
        from .transport_model import TransportPolicyValue
        return TransportPolicyValue(config)
    return ObjectPolicyValue(config)


def policy_for_model(model, *, seed=0, exploration=0.0, retain_inputs=False, exploration_clock=None):
    if getattr(getattr(model, "config", None), "architecture_version", None) == 6:
        from .pqn import QPolicy
        return QPolicy(model, seed=seed, exploration=exploration, retain_inputs=retain_inputs,
                       exploration_clock=exploration_clock)
    if exploration_clock is not None:
        raise ValueError("a Q exploration clock cannot be used with an actor policy")
    return NeuralPolicy(model, seed=seed, exploration=exploration, retain_inputs=retain_inputs)


def load_policy(checkpoint, *, seed=0):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload.get("schema_version") != 1 or "model_state" not in payload:
        raise ValueError("unsupported policy checkpoint")
    model = build_model(ModelConfig.from_checkpoint(payload.get("model_config", {})))
    model.load_state_dict(payload["model_state"])
    model.eval()
    return policy_for_model(model, seed=seed), payload
