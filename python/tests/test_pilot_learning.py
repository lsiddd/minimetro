"""Budget conservation and paired inference for the standalone learning pilot."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/pilot_learning.py"
SPEC = importlib.util.spec_from_file_location("pilot_learning", SCRIPT)
pilot = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pilot)


@pytest.mark.parametrize("budget,workers,horizon", [(1, 16, 36000), (17, 4, 3),
                                                    (115200, 4, 36000), (257, 16, 60)])
def test_tick_budget_is_exact_even_when_some_games_end_before_their_cap(budget, workers, horizon):
    remaining, batches = budget, 0
    while remaining:
        size, cap = pilot.batch_budget(remaining, workers, horizon)
        assert size >= 1 and cap >= 1
        # Alternate natural early endings and censored survivors. Unused ticks
        # must remain available for subsequent collections, including a tiny tail.
        metrics = [{"ticks": max(1, cap // 2) if (index + batches) % 2 else cap,
                    "terminal": bool((index + batches) % 2), "bootstrap_value": 3.0}
                   for index in range(size)]
        spent = pilot.consumed_ticks(metrics, size=size, cap=cap, remaining=remaining)
        remaining -= spent
        batches += 1
        assert batches <= budget
    assert remaining == 0


@pytest.mark.parametrize("rows", [
    [{"ticks": 0, "terminal": True}],
    [{"ticks": 11, "terminal": True}],
    [{"ticks": 9, "terminal": False, "bootstrap_value": 1.0}],
    [{"ticks": 10, "terminal": False, "bootstrap_value": None}],
    [{"ticks": 10, "terminal": False, "bootstrap_value": float("nan")}],
])
def test_invalid_or_unbootstrapped_collections_are_rejected(rows):
    with pytest.raises(RuntimeError):
        pilot.consumed_ticks(rows, size=1, cap=10, remaining=10)


def test_budget_validation_rejects_per_slot_cap_that_could_overspend():
    with pytest.raises(RuntimeError):
        pilot.consumed_ticks([{"ticks": 1, "terminal": True}] * 2,
                             size=2, cap=10, remaining=19)


def test_bootstrap_preserves_pairing_for_constant_improvements():
    first = np.array([[0, 1, 4, 100], [3, 4, 5, 200], [5, 6, 8, 300]], dtype=float)
    report = pilot.paired_bootstrap(first, first + 7, samples=500)
    assert report["mean_difference"] == 7
    assert report["mean_difference_ci95"] == [7, 7]
    assert report["mean_training_iqm_difference"] == 7
    assert report["mean_training_iqm_difference_ci95"] == [7, 7]


def test_training_clusters_are_resampled_instead_of_treating_games_as_independent():
    first = np.zeros((3, 32))
    second = np.array([[-10] * 32, [0] * 32, [10] * 32])
    report = pilot.paired_bootstrap(first, second, samples=10000)
    assert report["mean_difference"] == 0
    assert report["mean_difference_ci95"][0] <= -6
    assert report["mean_difference_ci95"][1] >= 6
    assert report["per_training_seed_mean_differences"] == [-10, 0, 10]


def test_iqm_uses_middle_half_and_ignores_extreme_quartiles():
    assert pilot.iqm([0, 4, 8, 100]) == 6
    assert pilot.iqm([4]) == 4


def test_randomized_arm_order_alternates_and_is_reproducible():
    order = pilot.balanced_order([42, 137, 271], 71129)
    assert order == pilot.balanced_order([42, 137, 271], 71129)
    assert len(set(order)) == 6
    first_arms = [order[index][1] for index in range(0, 6, 2)]
    assert first_arms[0] != first_arms[1] != first_arms[2]
    for index in range(0, 6, 2):
        assert order[index][0] == order[index + 1][0]
        assert order[index][1] != order[index + 1][1]


def test_protocol_printing_cannot_start_training_or_create_output(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(pilot, "source_snapshot", lambda: {"sha256": "fixed", "files": {}})

    def forbidden(*args, **kwargs):
        raise AssertionError("training requires --execute")

    monkeypatch.setattr(pilot, "train_arm", forbidden)
    output = tmp_path / "pilot"
    protocol = pilot.main(["--output", str(output)])
    assert json.loads(capsys.readouterr().out) == json.loads(json.dumps(protocol))
    assert not output.exists()
    first, second = (protocol["configs"][name] for name in pilot.ARMS)
    assert {key for key in first if first[key] != second[key]} == {"auxiliary_updates"}
    assert first["width"] == 128 and first["graph_layers"] == 4
    assert not first["search"] and first["validation_every"] == 0


def test_execute_refuses_existing_output_before_training(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "source_snapshot", lambda: {"sha256": "fixed", "files": {}})
    with pytest.raises(FileExistsError):
        pilot.main(["--execute", "--output", str(tmp_path)])


def test_source_drift_invalidates_run(monkeypatch):
    monkeypatch.setattr(pilot, "source_snapshot", lambda: {"sha256": "changed", "files": {}})
    with pytest.raises(RuntimeError, match="changed during"):
        pilot.assert_sources_unchanged({"sha256": "original", "files": {}})


def test_runner_conserves_budget_and_reuses_owners_without_running_learning(tmp_path, monkeypatch):
    owners, calls = [], []

    class FixtureModel(torch.nn.Linear):
        def __init__(self, config):
            super().__init__(1, 1)
            self.config = config

        def potential(self, observation):
            return 0.0

    def collect(policies, *, seeds, episodes, max_ticks, engine=None, **kwargs):
        if engine is None:
            engine = SimpleNamespace(closed=False)
            engine.close = lambda: setattr(engine, "closed", True)
            owners.append(engine)
        assert not engine.closed
        calls.append((len(policies), max_ticks))
        metrics = [{"episode": episode, "seed": seed, "terminal": index % 2 == 0,
                    "ticks": max(1, max_ticks // 2) if index % 2 == 0 else max_ticks,
                    "score": 1.0, "bootstrap_value": 3.0}
                   for index, (seed, episode) in enumerate(zip(seeds, episodes))]
        traces = [[{"executed_ticks": row["ticks"], "observation": {"tick": 0, "score": 0},
                    "decision": SimpleNamespace(training={"catalog": [{"duration": 1}], "value": 0.0})}]
                  for row in metrics]
        return metrics, traces, engine

    monkeypatch.setattr(pilot, "assert_sources_unchanged", lambda source: None)
    monkeypatch.setattr(pilot, "build_model", FixtureModel)
    monkeypatch.setattr(pilot, "NeuralPolicy", lambda *args, **kwargs: SimpleNamespace())
    monkeypatch.setattr(pilot, "DiverseReplay", lambda *args, **kwargs: SimpleNamespace(add=lambda *a, **kw: None))
    monkeypatch.setattr(pilot, "play_batch", collect)
    # No environment stepping, backpropagation or optimizer updates in this test.
    def forbidden(*args):
        raise AssertionError("an empty learning prefix must not run PPO or replay auxiliaries")

    monkeypatch.setattr(pilot, "fit_hybrid", forbidden)
    config = pilot.TrainConfig(workers=4, max_ticks=3)
    directory = tmp_path / "arm"
    _, report = pilot.train_arm(directory, config, tick_budget=11, excluded_seeds=set(), source={})
    assert report["real_training_ticks"] == 11
    assert report["used_learning_ticks"] == 0 and report["discarded_tail_ticks"] == 11
    assert report["skipped_learning_batches"] == 3
    assert report["extra_simulated_ticks"] == 0
    assert calls == [(4, 2), (4, 1), (1, 1)]
    assert len(owners) == 2 and all(owner.closed for owner in owners)
    curve = [json.loads(line) for line in (directory / "curve.jsonl").read_text().splitlines()]
    assert [row["real_training_ticks"] for row in curve] == [6, 10, 11]
    assert curve[-1]["remaining_ticks"] == 0
    for name, ticks in (("initial.pt", 0), ("final.pt", 11)):
        payload = torch.load(directory / name, map_location="cpu", weights_only=True)
        assert payload["training_engine_ticks"] == ticks
        assert payload["used_learning_ticks"] == 0 and payload["discarded_tail_ticks"] == ticks
        assert payload["resume_supported"] is False


def test_main_deduplicates_initial_and_public_references_on_identical_test_seeds(tmp_path, monkeypatch):
    calls, loads = [], []
    monkeypatch.setattr(pilot, "source_snapshot", lambda: {"sha256": "fixed", "files": {}})
    monkeypatch.setattr(pilot, "state_hash", lambda model: f"seed-{model.seed}")

    def train(directory, config, **kwargs):
        directory.mkdir(parents=True)
        arm = directory.name
        return SimpleNamespace(seed=config.seed, role=arm), {
            "initial_state_sha256": f"seed-{config.seed}", "final_state_sha256": f"{config.seed}:{arm}"}

    def load(path):
        loads.append(path)
        seed = int(path.parent.parent.name.removeprefix("seed-"))
        return SimpleNamespace(model=SimpleNamespace(seed=seed, role="initial")), {}

    def evaluation(score, seeds, **kwargs):
        return {"objective": "score_at_horizon", "environment_ticks": len(seeds), "wall_seconds": .1,
                "metrics": [{"seed": seed, "score": score, "ticks": 1, "terminal": True} for seed in seeds]}

    def evaluate_model(model, *, seeds, **kwargs):
        calls.append((model.role, model.seed, tuple(seeds), kwargs["deterministic"]))
        return evaluation({"initial": 2, "ppo_v4": 3, "auxiliary_v4": 4}[model.role], seeds)

    def evaluate_public(factory, *, seeds, **kwargs):
        name = type(factory(seeds[0])).__name__
        calls.append((name, None, tuple(seeds), kwargs["deterministic"]))
        return evaluation(1 if name == "HeuristicPolicy" else 2, seeds)

    monkeypatch.setattr(pilot, "train_arm", train)
    monkeypatch.setattr(pilot, "load_policy", load)
    monkeypatch.setattr(pilot, "evaluate_model", evaluate_model)
    monkeypatch.setattr(pilot, "evaluate_policies", evaluate_public)
    output = tmp_path / "pilot"
    pilot.main(["--execute", "--output", str(output), "--training-seeds", "7,8",
                "--test-seeds", "980001,980002", "--bootstrap-samples", "100", "--threads", "1"])
    assert len(loads) == 2
    assert sum(row[0] == "initial" for row in calls) == 4
    assert sum(row[0] == "HeuristicPolicy" for row in calls) == 1
    assert sum(row[0] == "FeasibleHeuristicPolicy" for row in calls) == 1
    assert all(row[2] == (980001, 980002) for row in calls)
    comparisons = json.loads((output / "comparisons.json").read_text())
    assert comparisons["stochastic"]["versus_initial"]["ppo_v4"]["mean_difference"] == 1
    assert comparisons["stochastic"]["versus_public_references"]["ppo_v4"]["heuristic"]["mean_difference"] == 2
    ledger = [json.loads(line) for line in (output / "evaluation-ledger.jsonl").read_text().splitlines()]
    assert len(ledger) == 14 and all(row["outside_training_budget"] for row in ledger)
    status = json.loads((output / "status.json").read_text())
    assert status["status"] == "completed" and status["evaluation_ticks_outside_training_budget"] == 28
