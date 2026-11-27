"""Recurrent model-based actor-critic with real V-trace and one-option imagination.

V-trace: https://arxiv.org/abs/1802.01561
Short real-root model rollouts: https://arxiv.org/abs/1906.08253
This is a game-specific algorithm, not a reproduction of Dreamer or MBPO.
"""

import copy
import resource
import sys
import time

import torch
from torch.nn import functional as F

from minimetro_agent.features.history import state_summary
from minimetro_agent.learning.ppo import exploration_entropy
from minimetro_agent.learning.recurrent import (
    current_prefix_memories,
    recurrent_sequences,
    recurrent_workspace,
)
from minimetro_agent.learning.replay import EpisodeReplay


def vtrace(rewards, values, next_values, log_ratios, terminals, durations, trace_lambda=0.97):
    """One independent sequence, undiscounted score and duration-aware traces.

    Truncation is not terminal. The last next_value supplies its bootstrap.
    Ratios refer to the exact stored behavior support, including rejection masks.
    """
    with torch.no_grad():
        ratios = log_ratios.clamp(max=0).exp()
        discounts = (~terminals).to(values.dtype)
        coefficients = ratios * trace_lambda**durations
        residual = values.new_zeros(())
        reversed_targets = []
        for index in range(len(rewards) - 1, -1, -1):
            delta = ratios[index] * (
                rewards[index] + discounts[index] * next_values[index] - values[index]
            )
            residual = delta + discounts[index] * coefficients[index] * residual
            reversed_targets.append(values[index] + residual)
        targets = torch.stack(reversed_targets[::-1])
        following = torch.cat((targets[1:], next_values[-1:]))
        advantages = ratios * (rewards + discounts * following - values)
        return targets, advantages, discounts * following


def sequence_beliefs(model, chunks):
    """Encode roots and their true next frames, unrolling each episode separately."""
    rows = [row for chunk in chunks for row in chunk["items"]]
    observations = [row["observation"] for row in rows]
    contexts = [row["context"] for row in rows]
    last = [chunk["items"][-1] for chunk in chunks]
    encoded = model.encode_batch(
        observations + [row["next_observation"] for row in last],
        contexts=contexts + [row["next_context"] for row in last],
    )
    prefixes = current_prefix_memories(model, [(c["trace"], c["start"]) for c in chunks])
    sequences, offset = [], 0
    for index, chunk in enumerate(chunks):
        size = len(chunk["items"])
        sequences.append(
            torch.cat(
                (
                    encoded[2][offset : offset + size],
                    encoded[2][len(rows) + index : len(rows) + index + 1],
                )
            )
        )
        offset += size
    outputs = recurrent_sequences(model.memory, sequences, torch.cat(prefixes))
    beliefs = torch.cat([value[:-1] for value in outputs])
    following = torch.cat([value[1:] for value in outputs])
    root_encoding = (encoded[0], encoded[1][: len(rows)], encoded[2][: len(rows)])
    return rows, root_encoding, beliefs, following


class WorldLearner:
    def __init__(self, model, config):
        self.model, self.config = model, config
        self.target = copy.deepcopy(model).eval().requires_grad_(False)
        self.optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
        self.replay = EpisodeReplay(
            capacity=config.replay_capacity,
            max_bytes=config.replay_bytes,
            ensemble_size=config.ensemble_size,
            seed=config.seed ^ 0x574D,
        )
        self.updates = self.imagination_updates = self.credit = 0
        self.advantage_scale = 10.0
        self.deadline = None
        self.stop_event = None

    def state_dict(self):
        return {
            "schema_version": 1,
            "target": self.target.state_dict(),
            "replay": self.replay.state_dict(),
            "updates": self.updates,
            "imagination_updates": self.imagination_updates,
            "credit": self.credit,
            "advantage_scale": self.advantage_scale,
        }

    def load_state_dict(self, state):
        if state.get("schema_version") != 1:
            raise ValueError("unsupported world learner schema")
        self.target.load_state_dict(state["target"])
        self.replay.load_state_dict(state["replay"])
        for name in ("updates", "imagination_updates", "credit", "advantage_scale"):
            setattr(self, name, state[name])

    def fit(self, traces, metrics):
        if len(traces) != len(metrics):
            raise ValueError("one metric is required per replay episode")
        for trace, metric in zip(traces, metrics):
            self.credit += self.replay.append(trace, metric)
        reports = []
        with (
            self.model.cached_features(),
            self.target.cached_features(),
            recurrent_workspace(self.model),
            recurrent_workspace(self.target),
        ):
            while self.credit >= self.config.update_every and self.replay.transitions:
                if (self.deadline is not None and time.monotonic() >= self.deadline) or (
                    self.stop_event is not None and self.stop_event.is_set()
                ):
                    break
                chunks = self.replay.sample(
                    self.config.batch_sequences, self.config.sequence_length
                )
                reports.append(self.update(chunks))
                self.credit -= self.config.update_every
        self.model.eval()
        report = (
            {key: sum(row[key] for row in reports) / len(reports) for key in reports[0]}
            if reports
            else {}
        )
        return {
            **report,
            "algorithm": "world_model",
            "optimizer_steps": len(reports),
            "total_updates": self.updates,
            "replay_transitions": self.replay.transitions,
            "replay_bytes": self.replay.bytes,
            "replay_seen": self.replay.seen,
            "replay_dropped": self.replay.dropped,
            "update_credit": self.credit,
            "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * (1 if sys.platform == "darwin" else 1024),
        }

    def update(self, chunks):
        model, config = self.model, self.config
        model.train()
        rows, encoded, beliefs, following = sequence_beliefs(model, chunks)
        observations = [row["observation"] for row in rows]
        catalogs = [row["catalog"] for row in rows]
        logits, values = model.score_batch(observations, catalogs, encoded, beliefs)
        logp = torch.stack(
            [scores.log_softmax(0)[row["action_index"]] for scores, row in zip(logits, rows)]
        )
        next_values = model.values(following)
        rewards = values.new_tensor([row["reward"] for row in rows])
        terminals = torch.tensor([row["terminal"] for row in rows], device=values.device)
        durations = values.new_tensor(
            [row["executed_ticks"] / config.decision_ticks for row in rows]
        )
        behavior = values.new_tensor([row["log_probability"] for row in rows])
        chunk_targets, chunk_advantages, chunk_next_targets = [], [], []
        offset = 0
        for chunk in chunks:
            end = offset + len(chunk["items"])
            result = vtrace(
                rewards[offset:end],
                values[offset:end],
                next_values[offset:end],
                logp.detach()[offset:end] - behavior[offset:end],
                terminals[offset:end],
                durations[offset:end],
                config.gae_lambda,
            )
            chunk_targets.append(result[0])
            chunk_advantages.append(result[1])
            chunk_next_targets.append(result[2])
            offset = end
        targets = torch.cat(chunk_targets)
        advantages = torch.cat(chunk_advantages)
        next_targets = torch.cat(chunk_next_targets)
        spread = float(advantages.square().mean().sqrt())
        self.advantage_scale = 0.99 * self.advantage_scale + 0.01 * max(1.0, spread)
        actor_loss = -(logp * advantages / self.advantage_scale).mean()
        critic_loss = F.smooth_l1_loss(values / model.return_scale, targets / model.return_scale)
        entropy_terms = [
            exploration_entropy(scores.softmax(0), model.exploration_prior(catalog))[1]
            for scores, catalog in zip(logits, catalogs)
        ]
        entropy = torch.stack(entropy_terms).mean()

        action_embeddings, _, _ = model.plan_embeddings(
            observations, [[row["candidate"]] for row in rows], encoded
        )
        predictions = model.predict(beliefs, action_embeddings)
        with torch.no_grad():
            _, _, _, target_following = sequence_beliefs(self.target, chunks)
        world_loss, diagnostics = self.world_loss(predictions, target_following, rows, rewards)
        # Ground the critic on prior predictions of REAL transitions as well as
        # observed beliefs. Otherwise imagined values are evaluated off-manifold.
        prior_values = model.values(predictions["mean"].detach())
        prior_value_loss = F.smooth_l1_loss(
            prior_values / model.return_scale,
            next_targets.unsqueeze(0).expand_as(prior_values) / model.return_scale,
        )
        imagination_weight = 0.0
        imagined_loss = values.new_zeros(())
        disagreement = 0.0
        if (
            self.replay.seen - self.replay.dropped >= config.imagination_warmup
            and config.imagination_weight
        ):
            self.imagination_updates += 1
            imagination_weight = config.imagination_weight * min(
                1.0, self.imagination_updates / config.imagination_ramp
            )
            imagined_loss, disagreement = self.imagine(rows, encoded, beliefs, values)
        loss = (
            world_loss
            + actor_loss
            + config.value_coefficient * (critic_loss + prior_value_loss)
            - config.entropy_coefficient * entropy
            + imagination_weight * imagined_loss
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite world-model loss")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0, error_if_nonfinite=True)
        self.optimizer.step()
        model.parameter_version += 1
        with torch.no_grad():
            for target, source in zip(self.target.parameters(), model.parameters()):
                target.lerp_(source, config.target_tau)
            for target, source in zip(self.target.buffers(), model.buffers()):
                target.copy_(source)
        self.target.parameter_version += 1
        self.updates += 1
        return {
            **diagnostics,
            "loss": float(loss.detach()),
            "policy_loss": float(actor_loss.detach()),
            "value_loss": float(critic_loss.detach()),
            "prior_value_loss": float(prior_value_loss.detach()),
            "imagination_loss": float(imagined_loss.detach()),
            "imagination_weight": imagination_weight,
            "model_disagreement": disagreement,
            "exploration_bonus": float(entropy.detach()),
            "gradient_norm": float(gradient),
            "value_samples": len(rows),
            "return_target_mean": float(targets.mean()),
            "advantage_scale": self.advantage_scale,
        }

    def world_loss(self, predictions, target, rows, rewards):
        mask = target.new_tensor([row["ensemble_mask"] for row in rows]).T

        def average(loss):
            return (loss * mask).sum() / mask.sum().clamp_min(1)

        std = predictions["log_std"].exp()
        latent = (
            0.5 * ((target.unsqueeze(0) - predictions["mean"]) / std).square()
            + predictions["log_std"]
        ).mean(-1)
        reward = F.mse_loss(predictions["reward"], rewards.expand_as(mask), reduction="none")
        terminal = target.new_tensor([row["terminal"] for row in rows]).expand_as(mask)
        accepted = target.new_tensor([row["accepted"] for row in rows]).expand_as(mask)
        known = target.new_tensor([row["acceptance_known"] for row in rows]).unsqueeze(0)
        terminal_loss = F.binary_cross_entropy_with_logits(
            predictions["terminal_logit"], terminal, reduction="none"
        )
        acceptance_loss = (
            F.binary_cross_entropy_with_logits(
                predictions["accepted_logit"], accepted, reduction="none"
            )
            * known
        )
        requested = target.new_tensor(
            [self.config.decision_ticks * row["candidate"].get("duration", 1) for row in rows]
        )
        executed = target.new_tensor([row["executed_ticks"] for row in rows])
        duration_loss = (predictions["duration_fraction"] - executed / requested).square()
        summary = target.new_tensor([state_summary(row["next_observation"]) for row in rows])
        summary_loss = (predictions["summary"] - summary.unsqueeze(0)).square().mean(-1)
        loss = average(
            latent + reward + terminal_loss + acceptance_loss + duration_loss + summary_loss
        )
        with torch.no_grad():
            diagnostics = {
                "world_loss": float(loss),
                "latent_rmse": float((predictions["mean"] - target).square().mean().sqrt()),
                "reward_mae": float((predictions["reward"] - rewards).abs().mean()),
                "acceptance_brier": float(
                    ((predictions["accepted_logit"].sigmoid() - accepted).square() * known).sum()
                    / (known.sum() * len(mask)).clamp_min(1)
                ),
                "terminal_brier": float(
                    (predictions["terminal_logit"].sigmoid() - terminal).square().mean()
                ),
                "duration_mae_ticks": float(
                    (predictions["duration_fraction"] * requested - executed).abs().mean()
                ),
                "summary_rmse": float(summary_loss.mean().sqrt()),
            }
        return loss, diagnostics

    def imagine(self, rows, encoded, beliefs, values):
        config = self.config
        roots = torch.randperm(len(rows), device=beliefs.device)[
            : config.imagination_roots
        ].tolist()
        choices, selected_logs = [], []
        root_observations = [rows[i]["observation"] for i in roots]
        root_catalogs = [rows[i]["catalog"] for i in roots]
        with torch.no_grad():
            root_encoding = (
                encoded[0].detach(),
                [encoded[1][i] for i in roots],
                encoded[2][roots].detach(),
            )
            embeddings, ids, objects = self.model.plan_embeddings(
                root_observations, root_catalogs, root_encoding
            )
        actor_logits, _ = self.model.score_embeddings(
            root_catalogs, embeddings, ids, objects, beliefs[roots].detach()
        )
        for root, scores in zip(roots, actor_logits):
            scores = scores.log_softmax(0)
            indices = torch.multinomial(
                scores.detach().exp(), config.imagination_actions, replacement=True
            )
            choices.append([rows[root]["catalog"][index] for index in indices.tolist()])
            selected_logs.append(scores[indices])
        # Only log probabilities have gradients. Neither the dynamics nor the
        # critic can improve this objective by inventing more rewarding futures.
        with torch.no_grad():
            actions, graph_ids, _ = self.model.plan_embeddings(
                root_observations, choices, root_encoding
            )
            predictions = self.model.predict(beliefs[roots][graph_ids].detach(), actions)
            noise = torch.randn_like(predictions["mean"][0]).unsqueeze(0)
            imagined = (predictions["mean"] + predictions["log_std"].exp() * noise).clamp(-1, 1)
            scores = predictions["reward"] + (
                1 - predictions["terminal_logit"].sigmoid()
            ) * self.target.values(imagined)
            deviation = scores.std(0, unbiased=False)
            conservative = scores.mean(0) - config.uncertainty_penalty * deviation
            advantages = (conservative - values[roots][graph_ids]) / self.advantage_scale
        loss = -(torch.cat(selected_logs) * advantages).mean()
        return loss, float(deviation.mean())
