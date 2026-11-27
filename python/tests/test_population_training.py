"""Population return ranking, checkpoint boundaries, and interaction budgets."""

from dataclasses import replace

from minimetro_agent.artifacts.checkpoints import CheckpointStore
from minimetro_agent.artifacts.store import read_jsonl
from minimetro_agent.learning.cem import CemTrainConfig
from minimetro_agent.runtime.training import train


def config(**overrides):
    return replace(
        CemTrainConfig(workers=2, simulation_workers=1, max_ticks=600, population_size=4,
                       scenarios_per_candidate=1, validation_every=0),
        **overrides,
    )


def test_shortened_budget_slot_never_enters_population_rankings(tmp_path):
    cfg = config(training_tick_budget=1201, record_behavior=True)
    train(cfg, directory=tmp_path)
    payload, _ = CheckpointStore(tmp_path).read()
    assert payload["completed_episodes"] == 3
    assert len(payload["cem_learner"]["scores"]) == 2
    assert payload["learning_ledger"]["consumed_ticks"] == 1201
    assert payload["learning_ledger"]["used_learning_ticks"] == 1200
    assert payload["learning_ledger"]["discarded_tail_ticks"] == 1
    assert payload["learning_ledger"]["skipped_learning_batches"] == 1
    assert "optimizer_state" not in payload
    learning = read_jsonl(tmp_path / "learning.jsonl")
    assert learning[-1]["reason"] == "shortened_population_evaluation"
    replay = read_jsonl(tmp_path / "episodes" / "000002.jsonl")
    sample = next(row["behavior"] for row in replay if row["type"] == "decision")
    assert sample["catalog"][sample["action_index"]]["actions"]
    assert sample["catalog_hash"] and sample["log_probability"] == 0
    assert "hidden" not in sample

    train(replace(cfg, training_tick_budget=1801), resume=tmp_path)
    restored, _ = CheckpointStore(tmp_path).read()
    assert len(restored["cem_learner"]["scores"]) == 3
    assert restored["cem_learner"]["scores"][:2] == payload["cem_learner"]["scores"]
    assert restored["learning_ledger"]["used_learning_ticks"] == 1800


def test_horizon_extension_restarts_incomplete_population_and_validates_scores(tmp_path):
    cfg = config(episodes=2, validation_every=100, validation_episodes=1)
    train(cfg, directory=tmp_path)
    original, _ = CheckpointStore(tmp_path).read()
    assert len(original["cem_learner"]["scores"]) == 2
    validation = original["value_calibration"]
    assert validation["evaluation_complete"] and len(validation["scores"]) == 1
    assert not validation["validated"] and "rmse" not in validation
    train(replace(cfg, max_ticks=1200), resume=tmp_path)
    updated, _ = CheckpointStore(tmp_path).read()
    assert updated["cem_learner"]["scores"] == []
    assert updated["completed_episodes"] == 2
    assert updated["value_calibration"]["reason"] == "evaluation_horizon_changed"
    assert updated["protected_checkpoints"]
