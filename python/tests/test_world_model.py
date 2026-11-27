"""Causal model-based learning, off-policy targets and durable real replay."""

import copy
import io
import threading
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch
from minimetro_agent.artifacts.checkpoints import CheckpointStore
from minimetro_agent.cli import parser, resolve_training_config
from minimetro_agent.contracts import public_observation
from minimetro_agent.engine.native import NativeBatch
from minimetro_agent.learning.replay import EpisodeReplay
from minimetro_agent.learning.world import WorldLearner, sequence_beliefs, vtrace
from minimetro_agent.learning.world_config import WorldTrainConfig
from minimetro_agent.policy.loading import build_model, load_policy, training_model_config
from minimetro_agent.runtime.collection import Collector, option_safe_prefixes
from minimetro_agent.runtime.training import train


def tiny_config(**overrides):
    return WorldTrainConfig(
        **{
            "width": 8,
            "memory_width": 12,
            "graph_layers": 0,
            "ensemble_size": 3,
            "workers": 1,
            "simulation_workers": 1,
            "validation_every": 0,
            "sequence_length": 3,
            "batch_sequences": 2,
            "update_every": 4,
            "max_ticks": 600,
            "episodes": 2,
            "imagination_warmup": 0,
            "imagination_roots": 2,
            "imagination_actions": 2,
            "imagination_ramp": 2,
            **overrides,
        }
    )


@pytest.fixture
def real_data():
    torch.set_num_threads(1)
    torch.manual_seed(11)
    config = tiny_config()
    model = build_model(training_model_config(config))
    collector = Collector(model, config, np.random.default_rng(3))
    try:
        metrics, traces = collector.collect([0], 600, None)
    finally:
        collector.close()
    traces, metrics, _ = option_safe_prefixes(
        traces, metrics, cap=600, decision_ticks=60, model=model
    )
    assert len(traces[0]) >= 4
    return config, model, traces, metrics


def test_cli_defaults_are_algorithm_specific():
    args = vars(parser().parse_args(["train", "--algorithm", "world_model"]))
    for name in ("command", "run_dir", "resume", "print_config"):
        args.pop(name)
    assert asdict(resolve_training_config(args)) == asdict(WorldTrainConfig())
    assert resolve_training_config({}).algorithm == "recurrent_ppo"


def test_world_config_migrates_stored_ppo_fields_and_rejects_new_ones(monkeypatch):
    previous = {**asdict(WorldTrainConfig()), "ppo_epochs": 3, "minibatch_size": 256}
    monkeypatch.setattr(CheckpointStore, "read", lambda _: ({"train_config": previous}, {}))
    restored = resolve_training_config({}, resume="old-run")
    assert asdict(restored) == asdict(WorldTrainConfig())
    with pytest.raises(ValueError, match="ppo_epochs"):
        resolve_training_config({"ppo_epochs": 8}, resume="old-run")


@pytest.mark.parametrize(
    "override",
    [
        dict(device="cuda"),
        dict(ensemble_size=0),
        dict(replay_bytes=0),
        dict(target_tau=2),
        dict(imagination_weight=float("nan")),
        dict(wall_seconds=-1),
        dict(initial_checkpoint="old.pt"),
    ],
)
def test_invalid_world_configs_fail_early(override):
    with pytest.raises(ValueError):
        tiny_config(**override)


def test_vtrace_terminal_and_time_limit_are_distinct():
    rewards = torch.tensor([2.0, 3.0])
    values = torch.tensor([10.0, 20.0])
    following = torch.tensor([20.0, 7.0])
    ratios = torch.zeros(2)
    terminal, advantage, _ = vtrace(
        rewards, values, following, ratios, torch.tensor([False, True]), torch.ones(2), 1.0
    )
    torch.testing.assert_close(terminal, torch.tensor([5.0, 3.0]))
    torch.testing.assert_close(advantage, terminal - values)
    truncated, _, _ = vtrace(
        rewards, values, following, ratios, torch.tensor([False, False]), torch.ones(2), 1.0
    )
    torch.testing.assert_close(truncated, torch.tensor([12.0, 10.0]))
    corrected, _, _ = vtrace(
        rewards,
        values,
        following,
        torch.log(torch.tensor([0.5, 2.0])),
        torch.tensor([False, True]),
        torch.tensor([2.0, 1.0]),
        0.5,
    )
    torch.testing.assert_close(corrected, torch.tensor([13.875, 3.0]))


def test_replay_preserves_support_but_not_stale_memory(real_data):
    config, model, traces, metrics = real_data
    assert not model._collected_features.entries
    replay = EpisodeReplay(capacity=100, max_bytes=1000000, seed=5)
    replay.append(traces[0], metrics[0])
    rows = replay.decode(replay.episodes[0])
    for row, original in zip(rows, traces[0]):
        assert row["catalog"] == original["decision"].training["catalog"]
        assert row["log_probability"] == original["decision"].training["log_probability"]
        assert "hidden" not in row
        assert row["next_observation"] == public_observation(original["next_observation"])
    state = replay.state_dict()
    restored = EpisodeReplay(capacity=100, max_bytes=1000000, seed=99)
    restored.load_state_dict(state)
    assert replay.sample(3, 2) == restored.sample(3, 2)
    rows[-1]["next_observation"]["private_rng"] = 23
    assert "private_rng" not in replay.decode(replay.episodes[0])[-1]["next_observation"]


def test_replay_evicts_whole_episodes_and_counts_oversized_input(real_data):
    _, _, traces, metrics = real_data
    length = len(traces[0])
    replay = EpisodeReplay(capacity=length, max_bytes=1000000)
    replay.append(traces[0], metrics[0])
    replay.append(traces[0], metrics[0])
    assert len(replay.episodes) == 1 and replay.transitions == length
    assert replay.seen == 2 * length
    small = EpisodeReplay(capacity=length, max_bytes=1)
    assert small.append(traces[0], metrics[0]) == 0
    assert small.transitions == 0 and small.dropped == length


def test_world_prediction_uses_complete_action_duration_and_public_history(real_data):
    _, model, traces, metrics = real_data
    replay = EpisodeReplay()
    replay.append(traces[0], metrics[0])
    rows = replay.decode(replay.episodes[0])
    chunk = {"trace": rows, "start": 0, "items": rows[:2]}
    _, encoded, belief, _ = sequence_beliefs(model, [chunk])
    obs = [rows[0]["observation"]]
    candidate = {"type": "plan", "family": "wait", "actions": [{"type": "wait"}], "duration": 1}
    plans = [candidate, {**candidate, "duration": 4}]
    root = (encoded[0], encoded[1][:1], encoded[2][:1])
    actions, _, _ = model.plan_embeddings(obs, [plans], root)
    predicted = model.predict(belief[:1].expand(2, -1), actions)
    assert not torch.equal(predicted["mean"][:, 0], predicted["mean"][:, 1])
    altered = copy.deepcopy(rows)
    altered[1]["context"]["transition"][9:12] = [0.0, 1.0, 1.0]
    _, _, changed, _ = sequence_beliefs(
        model, [{"trace": altered, "start": 0, "items": altered[:2]}]
    )
    assert not torch.equal(belief[1], changed[1])
    private = copy.deepcopy(rows)
    for row in private:
        row["observation"]["private_rng"] = 12345
    _, _, unchanged, _ = sequence_beliefs(
        model, [{"trace": private, "start": 0, "items": private[:2]}]
    )
    torch.testing.assert_close(belief, unchanged)


def test_imagination_only_updates_actor_not_world_or_critic(real_data):
    config, model, traces, metrics = real_data
    learner = WorldLearner(model, config)
    learner.replay.append(traces[0], metrics[0])
    chunks = learner.replay.sample(1, 2)
    rows, encoded, beliefs, _ = sequence_beliefs(model, chunks)
    logits, values = model.score_batch(
        [r["observation"] for r in rows], [r["catalog"] for r in rows], encoded, beliefs
    )
    loss, _ = learner.imagine(rows, encoded, beliefs, values)
    loss.backward()
    assert all(p.grad is None for p in model.dynamics.parameters())
    assert all(p.grad is None for p in model.value_head.parameters())
    assert all(p.grad is None for p in learner.target.parameters())
    assert all(p.grad is None for p in model.project.parameters())
    assert all(p.grad is None for p in model.memory.parameters())
    assert all(p.grad is None for p in model.plan_memory.parameters())
    assert any(p.grad is not None for p in model.action_head.parameters())


def test_real_update_and_restored_next_update_match(real_data):
    config, model, traces, metrics = real_data
    learner = WorldLearner(model, config)
    result = learner.fit(traces, metrics)
    assert result["optimizer_steps"] >= 1 and result["imagination_weight"] > 0
    assert all(torch.isfinite(p).all() for p in model.parameters())
    stream = io.BytesIO()
    torch.save(
        {
            "model": model.state_dict(),
            "learner": learner.state_dict(),
            "optimizer": learner.optimizer.state_dict(),
            "rng": torch.get_rng_state(),
        },
        stream,
    )
    stream.seek(0)
    state = torch.load(stream, weights_only=True)
    restored_model = build_model(training_model_config(config))
    restored = WorldLearner(restored_model, config)
    restored_model.load_state_dict(state["model"])
    restored.load_state_dict(state["learner"])
    restored.optimizer.load_state_dict(state["optimizer"])
    chunks = learner.replay.sample(2, 3)
    other_chunks = restored.replay.sample(2, 3)
    assert chunks == other_chunks
    torch.set_rng_state(state["rng"])
    a = learner.update(chunks)
    torch.set_rng_state(state["rng"])
    b = restored.update(other_chunks)
    assert a == b
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, restored_model.state_dict()[name], atol=0, rtol=0)


def test_train_resume_and_inference_roundtrip(tmp_path):
    config = tiny_config(episodes=1)
    directory = tmp_path / "world"
    train(config, directory=directory)
    first, _ = CheckpointStore(directory).read()
    policy, _ = load_policy(directory)
    assert policy.model.config.architecture_version == 8
    assert policy.hidden.shape == (1, config.memory_width)
    with NativeBatch([10002]) as engine:
        action = policy.act(engine.observe()[0], deterministic=True)
        assert action.plan["actions"]
    train(replace(config, episodes=2), resume=directory)
    second, _ = CheckpointStore(directory).read()
    assert second["world_learner"]["replay"]["seen"] > first["world_learner"]["replay"]["seen"]
    assert second["world_learner"]["updates"] > first["world_learner"]["updates"]
    assert second["completed_episodes"] == 2
    stopped = threading.Event()
    stopped.set()
    train(replace(config, episodes=3), resume=directory, stop_event=stopped)
    third, _ = CheckpointStore(directory).read()
    assert third["world_learner"]["replay"] == second["world_learner"]["replay"]


def test_forecast_predictions_do_not_consume_future_targets(real_data, monkeypatch):
    from minimetro_agent.policy.world_model import forecast_metrics

    config, model, traces, _ = real_data
    inputs = []
    original = model.predict

    def capture(belief, actions):
        inputs.append((belief.clone(), actions.clone()))
        return original(belief, actions)

    monkeypatch.setattr(model, "predict", capture)
    first = [traces[0][0]]
    second = copy.deepcopy(first)
    second[0]["reward"] += 100
    second[0]["next_observation"]["terminal"] = True
    a = forecast_metrics(model, first, config.decision_ticks)
    b = forecast_metrics(model, second, config.decision_ticks)
    for x, y in zip(inputs[0], inputs[1]):
        torch.testing.assert_close(x, y)
    assert a["reward_mae"] != b["reward_mae"]


def test_rejected_plan_is_a_real_transition_not_rewritten_as_wait(real_data):
    _, _, traces, metrics = real_data
    trace = copy.deepcopy(traces[0])
    trace[0]["outcomes"] = {"accepted": False, "applied": 0, "reason": "fixture refusal"}
    trace[0]["reward"] = 7.0
    replay = EpisodeReplay()
    replay.append(trace, metrics[0])
    row = replay.decode(replay.episodes[0])[0]
    assert not row["accepted"] and row["reward"] == 7.0
    assert row["candidate"] == trace[0]["decision"].training["catalog"][row["action_index"]]
    assert row["next_observation"] == public_observation(trace[0]["next_observation"])


def test_wall_budget_and_checkpoint_replay_are_restored(tmp_path):
    config = tiny_config(episodes=1, wall_seconds=1e-6)
    train(config, directory=tmp_path)
    payload, _ = CheckpointStore(tmp_path).read()
    assert payload["completed_episodes"] == 0
    assert payload["elapsed_training_seconds"] > config.wall_seconds
    train(replace(config, wall_seconds=30), resume=tmp_path)
    payload, _ = CheckpointStore(tmp_path).read()
    assert payload["completed_episodes"] == 1
    assert payload["world_learner"]["replay"]["seen"] > 0


def test_held_out_evaluation_records_forecasts_and_censored_score(tmp_path):
    import json

    from minimetro_agent.artifacts.store import read_jsonl
    from minimetro_agent.runtime.evaluation import evaluate, paired_comparison

    config = tiny_config(episodes=1)
    train(config, directory=tmp_path / "train")
    output = evaluate(
        agent="policy",
        seeds=[200001],
        checkpoint=tmp_path / "train",
        directory=tmp_path / "eval",
        max_ticks=600,
    )
    summary = json.loads((output / "summary.json").read_text())
    forecasts = read_jsonl(output / "forecasts.jsonl")
    assert forecasts[0]["samples"] > 0
    assert 0 <= forecasts[0]["acceptance_brier"] <= 1
    assert summary["world_forecast"]["scope"] == "held_out_real_transitions_before_conditioning"
    metrics = read_jsonl(output / "metrics.jsonl")
    assert metrics[0]["truncated"]
    assert paired_comparison(metrics, metrics)["conclusion"] == "inconclusive"
