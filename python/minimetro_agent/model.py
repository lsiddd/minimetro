"""A small object graph encoder, recurrent policy and expected-return head.

No learned dynamics: hypothetical transport always runs in the Rust engine.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from .actions import action_features, catalog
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


def encode_objects(observation):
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


class ObjectPolicyValue(nn.Module):
    def __init__(self, config: ModelConfig | None = None):
        super().__init__()
        self.config = config or ModelConfig()
        width = self.config.width
        self.project = nn.Sequential(nn.Linear(TOKEN_DIM, width), nn.Tanh())
        self.messages = nn.ModuleList(nn.Linear(width + EDGE_DIM, width) for _ in range(self.config.graph_layers))
        self.updates = nn.ModuleList(nn.Linear(2 * width, width) for _ in range(self.config.graph_layers))
        self.memory = nn.GRUCell(width, width)
        self.action_head = nn.Sequential(nn.Linear(2 * width + 20, width), nn.Tanh(), nn.Linear(width, 1))
        self.value_head = nn.Sequential(nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 1))
        # Return scaling is fitted from complete policy trajectories, saved with
        # the checkpoint, and inverted before any planner comparison.
        self.register_buffer("return_scale", torch.tensor(10.0))

    def initial_state(self):
        return torch.zeros(1, self.config.width, device=self.return_scale.device)

    def forward(self, observation, actions, hidden=None):
        rows, identities, edges = encode_objects(public_observation(observation))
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
        hidden = self.initial_state() if hidden is None else hidden
        hidden = self.memory(nodes.mean(dim=0, keepdim=True), hidden)
        action_rows = []
        for action in actions:
            targets = []
            for identity in [("line", action.get("line")), ("station", action.get("station")),
                             ("train", action.get("train")), ("train", action.get("target"))]:
                if identity in identities:
                    targets.append(identities[identity])
            targets.extend(identities[("station", station)] for station in action.get("stops", [])
                           if ("station", station) in identities)
            local = nodes[targets].mean(dim=0) if targets else nodes.mean(dim=0)
            descriptors = torch.tensor(action_features(observation, action), dtype=torch.float32, device=device)
            action_rows.append(torch.cat((hidden[0], local, descriptors)))
        logits = self.action_head(torch.stack(action_rows)).squeeze(-1)
        value = self.value_head(hidden).squeeze() * self.return_scale
        return logits, value, hidden


class NeuralPolicy:
    name = "policy"

    def __init__(self, model, *, seed=0, exploration=0.0):
        self.model = model
        self.rng = np.random.default_rng(seed)
        self.exploration = exploration
        self.hidden = model.initial_state()

    def reset(self):
        self.hidden = self.model.initial_state()

    def reseed(self, seed):
        self.rng = np.random.default_rng(seed)

    def fork(self):
        value = NeuralPolicy(self.model, exploration=self.exploration)
        value.hidden = self.hidden.detach().clone()
        value.rng.bit_generator.state = copy.deepcopy(self.rng.bit_generator.state)
        return value

    def consume(self, observation):
        """Remember a visible frame without sampling or submitting an action."""
        with torch.no_grad():
            _, _, self.hidden = self.model(observation, [{"type": "wait"}], self.hidden)
        self.hidden = self.hidden.detach()

    def act(self, observation, *, deterministic=False):
        choices = catalog(observation)
        hidden = self.hidden.detach().clone()
        with torch.no_grad():
            logits, value, next_hidden = self.model(observation, choices, hidden)
            probabilities = torch.softmax(logits, dim=0).cpu().numpy()
        self.hidden = next_hidden.detach()
        mixture = (1 - self.exploration) * probabilities + self.exploration / len(choices)
        index = int(np.argmax(mixture)) if deterministic else int(self.rng.choice(len(choices), p=mixture))
        return Decision(plan([choices[index]]), {"value": float(value), "catalog_size": len(choices)},
                        {"catalog": choices, "action_index": index, "hidden": hidden,
                         "exploration": self.exploration})

    def value(self, observation, memory=None):
        with torch.no_grad():
            _, value, _ = self.model(observation, [{"type": "wait"}], self.hidden if memory is None else memory)
        return float(value)


def model_payload(model):
    return {"model_config": asdict(model.config), "model_state": model.state_dict()}


def load_policy(checkpoint, *, seed=0):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload.get("schema_version") != 1 or "model_state" not in payload:
        raise ValueError("unsupported policy checkpoint")
    model = ObjectPolicyValue(ModelConfig(**payload.get("model_config", {})))
    model.load_state_dict(payload["model_state"])
    model.eval()
    return NeuralPolicy(model, seed=seed), payload
