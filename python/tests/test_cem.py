from dataclasses import asdict, replace

import pytest
import torch
from minimetro_agent.artifacts.checkpoints import CheckpointStore
from minimetro_agent.engine.native import NativeBatch
from minimetro_agent.learning.cem import CemLearner, CemTrainConfig
from minimetro_agent.policy.linear import LinearConfig, LinearPlanModel, LinearPlanPolicy
from minimetro_agent.policy.loading import export_policy, load_policy, model_payload
from minimetro_agent.runtime.configuration import resolve_config
from minimetro_agent.runtime.training import train


def population(config):
    policy_config = LinearConfig(catalog_limit=config.catalog_limit, route_context=config.route_context)
    return CemLearner(LinearPlanModel(policy_config), config)


def test_fresh_runs_use_route_context_and_old_generations_resume_with_their_original_features(monkeypatch):
    previous = asdict(CemTrainConfig())
    del previous["route_context"]
    monkeypatch.setattr(CheckpointStore, "read", lambda _: ({"train_config": previous}, {}))
    current = resolve_config({"algorithm": "cem"})
    assert current.route_context
    old = resolve_config({}, resume="old-run")
    assert not old.route_context and old.resume_changes(previous) == {}
    with pytest.raises(ValueError, match="route_context"):
        current.resume_changes(previous)


def test_paired_city_scores_drive_the_update_and_split_elite_ties():
    config = CemTrainConfig(population_size=4, scenarios_per_candidate=2, elite_fraction=0.5)
    learner = population(config)
    original = learner.population.clone()
    _, seeds = learner.propose(8)
    assert seeds[:4] == [seeds[0]] * 4
    assert seeds[4:] == [seeds[4]] * 4
    assert seeds[0] != seeds[4]
    # Means 3, 2, 2, 1. The tied boundary gets half of the second elite slot each.
    scores = [2, 1, 1, 0, 4, 3, 3, 2]
    metrics = [dict(seed=seed, terminal=True, score=score) for seed, score in zip(seeds, scores)]
    assert learner.fit([], metrics[:3])["optimizer_steps"] == 0
    result = learner.fit([], metrics[3:])
    assert result["optimizer_steps"] == 1
    target = (2 * original[0] + original[1] + original[2]) / 4
    torch.testing.assert_close(learner.model.weights, 0.8 * target)


def test_an_uninformative_game_does_not_collapse_population_variance():
    learner = population(CemTrainConfig(population_size=2, scenarios_per_candidate=1))
    _, seeds = learner.propose(2)
    before = learner.spread.clone()
    result = learner.fit([], [dict(seed=seed, terminal=True, score=0) for seed in seeds])
    assert result["optimizer_steps"] == 0
    assert torch.equal(learner.spread, before)
    assert torch.count_nonzero(learner.model.weights) == 0


def test_rejects_mismatched_or_partial_evaluations_before_accepting_any_scores():
    learner = population(CemTrainConfig(population_size=2, scenarios_per_candidate=1))
    _, seeds = learner.propose(2)
    valid = dict(seed=seeds[0], terminal=True, score=12)
    for invalid in ({**valid, "seed": 0}, {**valid, "terminal": False, "ticks": 17}):
        with pytest.raises(ValueError):
            learner.fit([], [valid, invalid])
        assert learner.remaining_candidates == 2


def test_interrupted_generation_resumes_through_training_and_deployment(tmp_path):
    config = CemTrainConfig(
        episodes=8,
        workers=2,
        population_size=4,
        scenarios_per_candidate=1,
        decision_ticks=120,
        max_ticks=1200,
        validation_every=0,
        seed=60,
    )
    full = train(config, directory=tmp_path / "full")
    run = train(replace(config, episodes=3), directory=tmp_path / "resumed")
    state, _ = CheckpointStore(run).read()
    assert len(state["cem_learner"]["scores"]) == 3
    train(config, resume=run)
    expected, _ = CheckpointStore(full).read()
    resumed, _ = CheckpointStore(run).read()
    torch.testing.assert_close(
        resumed["model_state"]["weights"], expected["model_state"]["weights"], rtol=0, atol=0
    )
    for field in ("population", "spread"):
        assert torch.equal(resumed["cem_learner"][field], expected["cem_learner"][field])
    assert resumed["cem_learner"]["seeds"] == expected["cem_learner"]["seeds"]
    policy, _ = load_policy(run)
    assert isinstance(policy, LinearPlanPolicy) and policy.decision_ticks == 120
    with NativeBatch([4]) as engine:
        frame = engine.observe()[0]
        first = policy.act(frame)
        policy.reset()
        assert policy.act({**frame, "private_rng": object()}).plan == first.plan
        assert len(first.plan["actions"]) >= 1


def test_inference_export_reloads_only_actor_and_deployment_conditions(tmp_path):
    model = LinearPlanModel(LinearConfig())
    model.weights.fill_(2.0)
    raw = {
        "schema_version": 2,
        **model_payload(model),
        "train_config": {"decision_ticks": 300, "city": "Paris"},
        "optimizer_state": {"unrelated": torch.zeros(10000)},
        "completed_episodes": 40,
    }
    source, output = tmp_path / "training.pt", tmp_path / "policy.pt"
    torch.save(raw, source)
    export_policy(source, output)
    policy, metadata = load_policy(output)
    torch.testing.assert_close(policy.model.weights, model.weights)
    assert policy.decision_ticks == 300 and metadata["train_config"]["city"] == "Paris"
    assert metadata["completed_episodes"] == 40 and "optimizer_state" not in metadata
    assert output.stat().st_size < source.stat().st_size
    with pytest.raises(FileExistsError):
        export_policy(source, output)


def test_route_context_weights_learn_either_preference_and_old_checkpoints_still_load(tmp_path):
    old = LinearPlanModel(LinearConfig())
    payload = {"schema_version": 2, **model_payload(old)}
    del payload["model_config"]["route_context"]
    encoded = tmp_path / "old.pt"
    torch.save(payload, encoded)
    restored, _ = load_policy(encoded)
    assert not restored.model.config.route_context
    enhanced = LinearPlanModel(LinearConfig(route_context=True))
    with NativeBatch([1]) as batch:
        observation = batch.observe()[0]
        wait = old.candidates(observation)[0]
    choices = [
        {**wait, "public_cost": {"estimated_additional_tunnels": count, "tunnel_budget": 1}}
        for count in (0, 3)
    ]
    torch.testing.assert_close(restored.model(observation, choices), enhanced(observation, choices))
    for weight, preferred in ((1.0, 1), (-1.0, 0)):
        enhanced.weights[-1] = weight
        assert int(enhanced(observation, choices).argmax()) == preferred
