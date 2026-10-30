"""Pure protocol/publication tests: no simulator, native binding or ML imports."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

SPEC = importlib.util.spec_from_file_location(
    "matched_scratch_driver", Path(__file__).resolve().parents[2] / "scripts/run_matched_scratch.py")
driver = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(driver)
START = datetime(2026, 10, 31, tzinfo=timezone.utc)


def stamp(seconds):
    return (START + timedelta(seconds=seconds)).isoformat()


def process(seconds=240):
    return dict(started_at=stamp(0), ended_at=stamp(seconds), wall_seconds=seconds)


def publication(seconds, count=16, ticks=100000):
    return dict(updated_at=stamp(seconds), episode=count - 1, batch_start=count - 16, batch_size=16,
                learning_ledger=dict(consumed_ticks=ticks, used_learning_ticks=ticks - 10,
                                     discarded_tail_ticks=10, raw_decisions=count * 10,
                                     used_learning_decisions=count * 10 - 1, discarded_tail_decisions=1))


def protocol(monkeypatch, tmp_path, phase="confirm"):
    monkeypatch.setattr(driver, "snapshot", lambda *args: {"fixture": "no native or ML access"})
    return driver.make_protocol(tmp_path / "source", tmp_path / "output", "/venv/bin/python",
                                tmp_path / "evaluate.py", phase=phase)


def test_confirm_uses_three_new_seeds_literal_selected_settings_and_latin_blocks(monkeypatch, tmp_path):
    plan = protocol(monkeypatch, tmp_path)
    assert plan["training_seeds"] == [104729, 130363, 155921]
    assert plan["primary_endpoint"]["scenario_seeds"] == list(range(981001, 981033))
    assert plan["secondary_endpoint"]["wall_budget_seconds"] == 150
    assert plan["resources"]["expected_cpu_affinity"] == list(range(8))
    assert len(plan["jobs"]) == 9
    for block in range(3):
        jobs = plan["jobs"][3 * block:3 * block + 3]
        assert len({job["training_seed"] for job in jobs}) == 1
        assert {job["family"] for job in jobs} == {"ppo-v4", "ppo-v5", "pqn-v6"}
    for family in ("ppo-v4", "ppo-v5", "pqn-v6"):
        jobs = [job for job in plan["jobs"] if job["family"] == family]
        assert {index % 3 for index, job in enumerate(plan["jobs"]) if job["family"] == family} == {0, 1, 2}
        assert {job["training_seed"] for job in jobs} == set(plan["training_seeds"])
        for job in jobs:
            cfg, argv = job["config"], job["train_argv"]
            assert cfg["seed"] == job["training_seed"]
            assert cfg["training_tick_budget"] == 2304000
            assert argv[argv.index("--seed") + 1] == str(job["training_seed"])
            assert "--episodes" not in argv and "--forever" not in argv
            assert str(job["training_seed"]) in job["run_dir"]
            assert not cfg["compile_model"] and not cfg["search"]
            if family == "pqn-v6":
                assert cfg["q_trace"] == "peng" and cfg["q_lambda"] == .95
                assert cfg["q_epsilon_decay_decisions"] == 2000 and not cfg["lazy_inference"]
                assert "--no-lazy-inference" in argv
            else:
                assert cfg["gae_lambda"] == (.97 if family == "ppo-v4" else 1.)
                assert cfg["entropy_coefficient"] == .005 and cfg["lazy_inference"]
                assert "--lazy-inference" in argv


def test_screen_remains_nine_settings_and_its_original_seed_budget_scenarios(monkeypatch, tmp_path):
    plan = protocol(monkeypatch, tmp_path, "screen")
    assert len(plan["jobs"]) == 9 and plan["secondary_endpoint"] is None
    assert plan["primary_endpoint"]["scenario_seeds"] == list(range(980001, 980017))
    for family in ("ppo-v4", "ppo-v5", "pqn-v6"):
        jobs = [job for job in plan["jobs"] if job["family"] == family]
        assert {job["setting_index"] for job in jobs} == {0, 1, 2}
        assert all(job["config"]["seed"] == 617 and job["config"]["training_tick_budget"] == 576000 for job in jobs)


def test_wall_deadline_includes_exact_boundary_but_excludes_one_microsecond_later():
    rows = [publication(100), publication(150, 32, 200000), publication(150.000001, 48, 300000)]
    selected = driver.select_wall_checkpoint(rows, process(), 150.)
    assert selected["completed_episodes"] == 32
    assert selected["checkpoint_available_seconds"] == 150 and selected["slack_seconds"] == 0
    assert selected["next_publication_seconds"] == 150.000001
    assert selected["publication_interval_seconds"] == pytest.approx(.000001)
    assert selected["learning_ledger"]["consumed_ticks"] == 200000
    rows[1]["learning_ledger"]["consumed_ticks"] = 9
    assert selected["learning_ledger"]["consumed_ticks"] == 200000


def test_wall_selection_uses_timezone_aware_offsets_and_final_tick_cap():
    row = publication(50)
    row["updated_at"] = (START + timedelta(seconds=50)).astimezone(timezone(timedelta(hours=-3))).isoformat()
    selected = driver.select_wall_checkpoint([row], process(60), 150.)
    assert selected["checkpoint_available_seconds"] == 50 and selected["slack_seconds"] == 100
    assert selected["final_batch_selected"] and selected["training_process_finished_before_deadline"]
    assert selected["next_publication_seconds"] is None


@pytest.mark.parametrize("rows,training", [
    ([publication(-1)], process()), ([publication(100), publication(99, 32)], process()),
    ([publication(100), publication(100, 32)], process()), ([publication(241)], process()),
    ([publication(100)], {**process(), "wall_seconds": 230}),
    ([{**publication(100), "updated_at": "2026-10-31T00:01:40"}], process()),
    ([{**publication(100), "episode": 99}], process())])
def test_invalid_publication_clocks_or_count_evidence_never_select_future_weights(rows, training):
    with pytest.raises(ValueError):
        driver.select_wall_checkpoint(rows, training, 150.)


def test_no_published_batch_has_no_inferred_initial_checkpoint_fallback():
    selected = driver.select_wall_checkpoint([publication(200)], process(), 150.)
    assert not selected["available"] and selected["first_publication_seconds"] == 200
    assert "completed_episodes" not in selected and "checkpoint_path" not in selected


def test_wall_snapshot_copies_selected_version_and_never_live_final_checkpoint(tmp_path):
    job = dict(run_dir=str(tmp_path / "job/run"), job_parent=str(tmp_path / "job"),
               run_prefix="pqn-raw-seed", training_seed=104729,
               config=dict(training_tick_budget=2304000))
    root = Path(job["run_dir"])
    (root / "checkpoints").mkdir(parents=True)
    (root / "checkpoint.pt").write_bytes(b"future final weights")
    selected = driver.select_wall_checkpoint([publication(100)], process(), 150)
    with pytest.raises(ValueError, match="selected wall checkpoint is missing"):
        driver.freeze_wall_checkpoint(job, selected)
    (root / "checkpoints/episode-000016.pt").write_bytes(b"published selected weights")
    result = driver.freeze_wall_checkpoint(job, selected)
    assert Path(result["checkpoint_path"]).read_bytes() == b"published selected weights"
    assert result["checkpoint_sha256"] == hashlib.sha256(b"published selected weights").hexdigest()
    assert "104729" in result["checkpoint_path"] and not result["tick_budget_capped"]
    with pytest.raises(FileExistsError):
        driver.freeze_wall_checkpoint(job, selected)


def test_checkpoint_validator_reads_selected_path_and_publication_ledger_using_fake_torch(monkeypatch, tmp_path, capsys):
    path = tmp_path / "published.pt"
    path.write_bytes(b"full checkpoint fixture")
    cfg = dict(algorithm="pqn", architecture_version=6, seed=104729, training_tick_budget=2304000)
    ledger = dict(publication(100)["learning_ledger"], prior_usage_unknown=False, prior_completed_episodes=0)
    payload = {**dict.fromkeys(("model_state", "numpy_rng", "python_rng", "torch_rng"), {}),
               "schema_version": 1, "train_config": cfg, "model_config": dict(architecture_version=6),
               "optimizer_state": {"state": {}}, "completed_episodes": 16, "learning_ledger": ledger}
    seen = []

    def load(selected, **kwargs):
        seen.append(selected)
        return payload

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(load=load))
    boundary = dict(consumed_ticks=100000, completed_episodes=16, learning_ledger=ledger, require_updates=False)
    monkeypatch.setattr(sys, "argv", ["validator", str(path), json.dumps(cfg), json.dumps(boundary)])
    exec(compile(driver.CHECKPOINT, "checkpoint_validation", "exec"), {})
    result = json.loads(capsys.readouterr().out)
    assert seen == [path] and result["learning_ledger"]["consumed_ticks"] == 100000
    assert result["epsilon_clock"]["final_decisions"] == ledger["raw_decisions"]
    boundary["learning_ledger"] = {**ledger, "raw_decisions": 999}
    monkeypatch.setattr(sys, "argv", ["validator", str(path), json.dumps(cfg), json.dumps(boundary)])
    with pytest.raises(ValueError, match="ledger differs"):
        exec(compile(driver.CHECKPOINT, "checkpoint_validation", "exec"), {})


def test_validate_logs_uses_job_budget_instead_of_screen_constant(tmp_path):
    root = tmp_path / "run"
    (root / "checkpoints").mkdir(parents=True)
    data = b"checkpoint fixture"
    (root / "checkpoints/episode-000002.pt").write_bytes(data)
    ledger = dict(consumed_ticks=456)
    (root / "manifest.json").write_text(json.dumps(dict(status="completed", completed_episodes=2)))
    rows = {
        "metrics": [dict(episode=0, ticks=200, terminal=True), dict(episode=1, ticks=256, terminal=True)],
        "learning": [dict(episode=0, optimizer_steps=1), dict(episode=1, optimizer_steps=0)],
        "performance": [dict(episode=1, batch_start=0, batch_size=2, collection_cap_ticks=1000,
                             environment_ticks=456, learning_ledger=ledger, learner_seconds=1., collection_seconds=2.)]}
    for name, records in rows.items():
        (root / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
    result = driver.validate_logs(dict(run_dir=str(root), config=dict(training_tick_budget=456, max_ticks=1000)),
                                  dict(completed_episodes=2, learning_ledger=ledger,
                                       checkpoint_sha256=hashlib.sha256(data).hexdigest()))
    assert result["batches"] == 1 and result["optimizer_steps"] == 1


def test_paired_statistics_resample_training_clusters_and_shared_scenario_columns():
    first = [[float(index + row) for index in range(32)] for row in range(3)]
    second = [[value + 7 for value in row] for row in first]
    result = driver.paired_iqm_bootstrap(first, second, samples=20)
    assert result["difference_second_minus_first"] == 7 and result["ci95"] == [7, 7]
    assert result["training_clusters"] == 3 and result["scenario_columns"] == 32


def test_confirmation_does_not_invent_a_wall_comparison_if_a_seed_has_no_checkpoint(monkeypatch, tmp_path):
    plan = protocol(monkeypatch, tmp_path)
    plan["statistics"]["bootstrap_samples"] = 10
    records = [dict(family=job["family"], training_seed=job["training_seed"], endpoints={
        "fixed_ticks": dict(available=True, scores=[1.] * 32), "wall_clock": dict(available=False)})
        for job in plan["jobs"]]
    result = driver.summarize_confirmation(plan, records)
    assert len(result["fixed_ticks"]["pairwise"]) == 3
    assert len(result["wall_clock"]["missing_complete_family_matrices"]) == 3
    assert "pairwise" not in result["wall_clock"]


def test_affinity_parser_and_embedded_probe_are_valid_without_importing_ml():
    assert driver.parse_cpu_affinity("0-3,6,7") == [0, 1, 2, 3, 6, 7]
    with pytest.raises(Exception):
        driver.parse_cpu_affinity("7-2")
    compile(driver.PROBE, "parameter_probe", "exec")
