"""Public graph belief and a probabilistic, one-option world model.

The shared graph/plan grammar is identical to v7. A distinct recurrent state,
actor, critic and dynamics ensemble are trained from scratch by the v8 learner.
No predicted graph is treated as a legal future command catalog.
"""

from dataclasses import dataclass

import torch
from torch import nn

from minimetro_agent.contracts import rejected
from minimetro_agent.features.history import SUMMARY_DIM, state_summary
from minimetro_agent.features.plans import FAMILIES
from minimetro_agent.policy.config import ModelConfig
from minimetro_agent.policy.network import PlanPolicyValue


@dataclass(frozen=True)
class WorldModelConfig:
    width: int = 64
    graph_layers: int = 2
    memory_width: int = 128
    ensemble_size: int = 3
    architecture_version: int = 8
    shaping_coefficient: float = 0.0
    actor_distribution: str = "hierarchical"

    def __post_init__(self):
        ModelConfig(
            width=self.width,
            graph_layers=self.graph_layers,
            shaping_coefficient=self.shaping_coefficient,
            actor_distribution=self.actor_distribution,
        )
        if self.architecture_version != 8:
            raise ValueError("world model requires architecture 8")
        if any(type(x) is not int or x < 1 for x in (self.memory_width, self.ensemble_size)):
            raise ValueError("memory_width and ensemble_size must be positive integers")


class DynamicsHead(nn.Module):
    def __init__(self, width, memory_width):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(memory_width + width, memory_width),
            nn.LayerNorm(memory_width),
            nn.SiLU(),
            nn.Linear(memory_width, memory_width),
            nn.SiLU(),
        )
        self.latent_mean = nn.Linear(memory_width, memory_width)
        self.latent_log_std = nn.Linear(memory_width, memory_width)
        # Predict expected raw score, not exp(E[log reward]), which would bias
        # rankings for sparse, stochastic passenger rewards.
        self.reward = nn.Linear(memory_width, 1)
        self.events = nn.Linear(memory_width, 3)  # terminal, accepted, elapsed/requested
        self.summary = nn.Linear(memory_width, SUMMARY_DIM)
        nn.init.constant_(self.latent_log_std.bias, -2.0)
        nn.init.constant_(self.reward.bias, -2.0)

    def forward(self, belief, action):
        features = self.trunk(torch.cat((belief, action), -1))
        events = self.events(features)
        return {
            "mean": self.latent_mean(features).tanh(),
            "log_std": self.latent_log_std(features).clamp(-5, 0),
            "reward": torch.nn.functional.softplus(self.reward(features).squeeze(-1)),
            "terminal_logit": events[..., 0],
            "accepted_logit": events[..., 1],
            "duration_fraction": events[..., 2].sigmoid(),
            "summary": self.summary(features),
        }


class GraphWorldModel(PlanPolicyValue):
    def __init__(self, config=None):
        config = config or WorldModelConfig()
        super().__init__(config)
        width, memory = config.width, config.memory_width
        self.memory = nn.GRUCell(width, memory)
        self.family_head = nn.Linear(memory, len(FAMILIES))
        self.object_head = nn.Sequential(
            nn.Linear(memory + width, width), nn.SiLU(), nn.Linear(width, 1)
        )
        self.action_head = nn.Sequential(
            nn.Linear(memory + width, width), nn.SiLU(), nn.Linear(width, 1)
        )
        self.value_head = nn.Sequential(nn.Linear(memory, memory), nn.SiLU(), nn.Linear(memory, 1))
        self.dynamics = nn.ModuleList(
            DynamicsHead(width, memory) for _ in range(config.ensemble_size)
        )
        # Fixed output units. The learner normalizes losses, never the score objective.
        self.return_scale.fill_(100.0)

    def initial_state(self, batch_size=1):
        return self.return_scale.new_zeros((batch_size, self.memory.hidden_size))

    def predict(self, belief, actions):
        predictions = [head(belief, actions) for head in self.dynamics]
        return {name: torch.stack([row[name] for row in predictions]) for name in predictions[0]}

    def values(self, belief):
        return self.value_head(belief).squeeze(-1) * self.return_scale


@torch.no_grad()
def forecast_metrics(model, trace, decision_ticks=60):
    """Pre-outcome predictions on a frozen policy's real evaluation trajectory.

    Recorded pre-action memories are valid here because evaluation never updates
    weights. Next observations are targets only, never prediction inputs.
    """
    totals: dict[str, float] = {}
    count = known_count = 0
    for start in range(0, len(trace), 32):
        rows = trace[start : start + 32]
        training = [row["decision"].training for row in rows]
        observations = [row["observation"] for row in rows]
        encoded = model.encode_batch(observations, contexts=[row["context"] for row in training])
        hidden = torch.cat([row["hidden"].to(model.return_scale.device) for row in training])
        belief = model.memory(encoded[2], hidden)
        candidates = [[row["catalog"][row["action_index"]]] for row in training]
        actions, _, _ = model.plan_embeddings(observations, candidates, encoded)
        prediction = model.predict(belief, actions)
        rewards = belief.new_tensor([row["reward"] for row in rows])
        terminals = belief.new_tensor(
            [bool(row["next_observation"].get("terminal")) for row in rows]
        )
        accepted = belief.new_tensor([not rejected(row["outcomes"]) for row in rows])
        known = belief.new_tensor([row["outcomes"] is not None for row in rows])
        requested = belief.new_tensor(
            [decision_ticks * c[0].get("duration", 1) for c in candidates]
        )
        executed = belief.new_tensor([row["executed_ticks"] for row in rows])
        summary = belief.new_tensor([state_summary(row["next_observation"]) for row in rows])
        values = {
            "reward_mae": (prediction["reward"].mean(0) - rewards).abs(),
            "zero_reward_mae": rewards.abs(),
            "terminal_brier": (prediction["terminal_logit"].sigmoid().mean(0) - terminals).square(),
            "always_continue_brier": terminals.square(),
            "acceptance_brier": (prediction["accepted_logit"].sigmoid().mean(0) - accepted).square()
            * known,
            "always_accept_brier": (1 - accepted).square() * known,
            "duration_mae_ticks": (
                prediction["duration_fraction"].mean(0) * requested - executed
            ).abs(),
            "summary_mse": (prediction["summary"].mean(0) - summary).square().mean(-1),
        }
        count += len(rows)
        known_count += int(known.sum())
        for name, value in values.items():
            totals[name] = totals.get(name, 0.0) + float(value.sum())
    return {
        "samples": count,
        "acceptance_samples": known_count,
        **{
            name: value
            / max(1, known_count if name in {"acceptance_brier", "always_accept_brier"} else count)
            for name, value in totals.items()
        },
    }
