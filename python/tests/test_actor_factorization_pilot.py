"""Actor pilot protocol tests use fixtures and stdlib mocks, never ML/engine."""
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import pytest

SPEC = importlib.util.spec_from_file_location(
    "actor_factorization_driver", Path(__file__).resolve().parents[2] / "scripts/run_actor_factorization_pilot.py")
driver = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(driver)


def protocol(monkeypatch, tmp_path):
    monkeypatch.setattr(driver.core, "snapshot", lambda *args: {"fixture": "no native or ML"})
    return driver.make_protocol(tmp_path / "source", tmp_path / "output", "/venv/bin/python", tmp_path / "eval.py")


def test_only_actor_distribution_and_required_scoring_path_differ_within_each_seed(monkeypatch, tmp_path):
    plan = protocol(monkeypatch, tmp_path)
    assert len(plan["jobs"]) == 6
    assert plan["training_seeds"] == [6229, 8713, 9901]
    for seed in plan["training_seeds"]:
        jobs = {job["family"]: job for job in plan["jobs"] if job["training_seed"] == seed}
        first, second = (jobs[mode]["config"] for mode in driver.MODES)
        assert {key for key in first if first[key] != second[key]} == {"actor_distribution", "lazy_inference"}
        assert first["actor_distribution"] == "hierarchical" and first["lazy_inference"] is True
        assert second["actor_distribution"] == "joint" and second["lazy_inference"] is False
        for mode, job in jobs.items():
            cfg, argv = job["config"], job["train_argv"]
            assert cfg["seed"] == seed and cfg["training_tick_budget"] == 576000
            assert cfg["architecture_version"] == 4 and cfg["algorithm"] == "hybrid"
            assert cfg["width"] == 64 and cfg["graph_layers"] == 2
            assert [cfg[key] for key in ("sequence_length", "minibatch_size", "burn_in")] == [64, 256, 16]
            assert cfg["learning_rate"] == .0003 and cfg["gae_lambda"] == .97 and cfg["entropy_coefficient"] == .005
            assert cfg["gamma"] == 1 and cfg["shaping_coefficient"] == cfg["auxiliary_updates"] == cfg["teacher_coefficient"] == 0
            assert not cfg["search"] and not cfg["compile_model"] and cfg["validation_every"] == 0
            assert [cfg[key] for key in ("workers", "simulation_workers", "catalog_workers", "threads")] == [16, 4, 4, 1]
            assert cfg["max_ticks"] == 36000
            assert argv[argv.index("--actor-distribution") + 1] == mode
            assert argv[argv.index("--training-tick-budget") + 1] == "576000"
            assert ("--lazy-inference" if mode == "hierarchical" else "--no-lazy-inference") in argv
            assert "--episodes" not in argv and "--forever" not in argv and "--initial-checkpoint" not in argv


def test_order_is_seed_paired_deterministic_and_balanced_as_close_as_three_blocks_allow():
    state = random.getstate()
    order = driver.job_order()
    assert order == driver.job_order() and random.getstate() == state
    assert len(order) == len(set((mode, seed) for mode, seed, _ in order)) == 6
    for block in range(3):
        rows = order[2 * block:2 * block + 2]
        assert {row[0] for row in rows} == set(driver.MODES)
        assert len({row[1] for row in rows}) == 1 and {row[2] for row in rows} == {block}
    counts = [sum(order[2 * block][0] == mode for block in range(3)) for mode in driver.MODES]
    assert sorted(counts) == [1, 2]


def test_new_scenarios_same_decoder_two_endpoints_and_disjoint_cpu_declaration(monkeypatch, tmp_path):
    plan = protocol(monkeypatch, tmp_path)
    assert plan["primary_endpoint"]["scenario_seeds"] == list(range(982001, 982017))
    assert plan["primary_endpoint"]["deployment"] == "same existing hierarchical modal decoder for both actor distributions"
    assert plan["secondary_endpoint"]["wall_budget_seconds"] == 150
    assert "checkpoint publication boundaries" in plan["secondary_endpoint"]["resolution"]
    assert "shortfall" in plan["secondary_endpoint"]["budget_capped"]
    resources = plan["resources"]
    assert resources["expected_cpu_affinity"] == list(range(8))
    assert resources["background_cpu_affinity"] == list(range(8, 12))
    assert not set(resources["expected_cpu_affinity"]) & set(resources["background_cpu_affinity"])
    assert "not complete hardware isolation" in resources["hardware_isolation"]
    assert plan["final_test"]["seeds"] == list(range(990001, 990065))
    assert not set(plan["primary_endpoint"]["scenario_seeds"]) & set(plan["final_test"]["seeds"])


def test_actor_wrapper_and_shared_launcher_are_both_hashed(tmp_path, monkeypatch):
    source = tmp_path / "source"
    (source / "python/minimetro_agent").mkdir(parents=True)
    (source / "python/minimetro_agent/native.so").write_bytes(b"mock native binary, never imported")
    evaluator, wrapper = tmp_path / "eval.py", tmp_path / "pilot.py"
    evaluator.write_text("# fixture evaluator")
    wrapper.write_text("# wrapper one")
    monkeypatch.setattr(driver, "__file__", str(wrapper))
    initial = driver.snapshot(source, evaluator)
    wrapper.write_text("# wrapper two")
    after = driver.snapshot(source, evaluator)
    assert initial["actor_pilot_sha256"] != after["actor_pilot_sha256"]
    assert {key: value for key, value in initial.items() if key != "actor_pilot_sha256"} == {
        key: value for key, value in after.items() if key != "actor_pilot_sha256"}
    assert "launcher_sha256" in initial and "evaluator_sha256" in initial


def test_prepare_is_idempotent_and_refuses_changed_protocol_or_dirty_output(monkeypatch, tmp_path):
    plan = protocol(monkeypatch, tmp_path)
    path = driver.prepare(plan)
    original = path.read_bytes()
    assert driver.prepare(plan) == path and path.read_bytes() == original
    recorded = json.loads(original)
    assert recorded["protocol_sha256"] == hashlib.sha256(driver.core.canonical(plan)).hexdigest()
    modified = deepcopy(plan)
    modified["training_tick_budget_per_job"] += 1
    with pytest.raises(ValueError, match="different protocol"):
        driver.prepare(modified)
    dirty = tmp_path / "dirty"
    dirty.mkdir()
    (dirty / "unrelated.txt").write_text("do not overwrite")
    with pytest.raises(ValueError, match="empty output"):
        driver.prepare({**plan, "output": str(dirty)})


def records(plan, *, wall=True):
    return [dict(family=job["family"], training_seed=job["training_seed"],
                 training_wall_seconds=120., training_resources={"user_cpu_seconds": 100.},
                 learning_ledger={"consumed_ticks": 576000}, endpoints={
                     "fixed_ticks": dict(available=True, scores=[float(index + (7 if job["family"] == "joint" else 0))
                                                                   for index in range(16)]),
                     "wall_clock": dict(available=wall, **({"scores": [float(index + (7 if job["family"] == "joint" else 0))
                                                                        for index in range(16)],
                                                              "slack_seconds": 30., "tick_budget_capped": True,
                                                              "learning_ledger": {"consumed_ticks": 576000}}
                                                             if wall else {}))}) for job in plan["jobs"]]


def test_paired_summary_has_only_the_two_actor_modes_and_both_endpoint_matrices(monkeypatch, tmp_path):
    plan = protocol(monkeypatch, tmp_path)
    plan["statistics"]["bootstrap_samples"] = 20
    summary = driver.summarize(plan, records(plan))
    for name in ("fixed_ticks", "wall_clock"):
        endpoint = summary[name]
        assert endpoint["missing_complete_mode_matrices"] == []
        assert set(endpoint["score_matrices"]) == set(driver.MODES)
        delta = endpoint["joint_minus_hierarchical"]
        assert delta["difference_second_minus_first"] == 7 and delta["ci95"] == [7, 7]
        assert delta["training_clusters"] == 3 and delta["scenario_columns"] == 16
        assert endpoint["training_seed_order"] == [6229, 8713, 9901]
    assert len(summary["training_resources"]) == 6
    assert all(row["wall_checkpoint"]["tick_budget_capped"] for row in summary["training_resources"])
    assert "no global superiority" in summary["scope"]


def test_missing_wall_checkpoint_never_creates_unpaired_wall_inference(monkeypatch, tmp_path):
    plan = protocol(monkeypatch, tmp_path)
    plan["statistics"]["bootstrap_samples"] = 10
    rows = records(plan)
    rows[0]["endpoints"]["wall_clock"] = {"available": False}
    summary = driver.summarize(plan, rows)
    assert "joint_minus_hierarchical" in summary["fixed_ticks"]
    assert summary["wall_clock"]["missing_complete_mode_matrices"] == [rows[0]["family"]]
    assert "joint_minus_hierarchical" not in summary["wall_clock"]


@pytest.mark.parametrize("failure", ["duplicate", "unexpected_seed", "unexpected_mode", "short", "nonfinite"])
def test_bad_result_identity_or_scenario_matrix_is_rejected(monkeypatch, tmp_path, failure):
    plan = protocol(monkeypatch, tmp_path)
    rows = records(plan)
    if failure == "duplicate":
        rows.append(deepcopy(rows[0]))
    elif failure == "unexpected_seed":
        rows[0]["training_seed"] = 123
    elif failure == "unexpected_mode":
        rows[0]["family"] = "ppo-v5"
    elif failure == "short":
        rows[0]["endpoints"]["fixed_ticks"]["scores"].pop()
    else:
        rows[0]["endpoints"]["fixed_ticks"]["scores"][0] = float("nan")
    with pytest.raises(ValueError):
        driver.summarize(plan, rows)


def test_execute_binds_adapter_checks_statistics_and_restores_core_on_exception(monkeypatch, tmp_path):
    plan = protocol(monkeypatch, tmp_path)
    saved = {name: getattr(driver.core, name) for name in ("snapshot", "summarize_confirmation", "PROBE", "CHECKPOINT")}

    def execute(stored):
        assert stored is plan
        assert driver.core.snapshot(Path(plan["source"]), Path(plan["evaluator"])) == plan["snapshot"]
        assert driver.core.summarize_confirmation is driver.summarize
        assert "actor_distribution=cfg['actor_distribution']" in driver.core.PROBE
        assert "wrong actor model metadata" in driver.core.CHECKPOINT
        raise RuntimeError("fixture; no subprocess was launched")

    monkeypatch.setattr(driver.core, "execute", execute)
    with pytest.raises(RuntimeError, match="fixture"):
        driver.execute(plan)
    assert all(getattr(driver.core, name) is value for name, value in saved.items())


def test_actor_checkpoint_metadata_is_checked_using_fake_torch(monkeypatch, tmp_path, capsys):
    path = tmp_path / "fake.pt"
    path.write_bytes(b"fixture, not torch data")
    cfg = dict(algorithm="hybrid", architecture_version=4, actor_distribution="joint")
    ledger = dict(consumed_ticks=123, used_learning_ticks=123, discarded_tail_ticks=0,
                  raw_decisions=4, used_learning_decisions=4, discarded_tail_decisions=0,
                  prior_usage_unknown=False, prior_completed_episodes=0)
    payload = {**dict.fromkeys(("model_state", "numpy_rng", "python_rng", "torch_rng", "replay_state",
                              "prediction_calibration"), {}), "schema_version": 1,
               "model_config": dict(architecture_version=4, actor_distribution="joint"),
               "train_config": cfg, "optimizer_state": {"state": {1: {}}},
               "completed_episodes": 2, "learning_ledger": ledger}
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(load=lambda *args, **kwargs: payload))
    monkeypatch.setattr(sys, "argv", ["validator", str(path), json.dumps(cfg),
                                       json.dumps(dict(consumed_ticks=123, require_updates=True))])
    exec(compile(driver.checkpoint_program(), "fixture_validator", "exec"), {})
    assert json.loads(capsys.readouterr().out)["learning_ledger"] == ledger
    payload["model_config"]["actor_distribution"] = "hierarchical"
    with pytest.raises(ValueError, match="wrong actor model metadata"):
        exec(compile(driver.checkpoint_program(), "fixture_validator", "exec"), {})
    payload["model_config"]["actor_distribution"] = "joint"
    payload["model_state"] = {"bad_weight": SimpleNamespace(finite=False)}
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        load=lambda *args, **kwargs: payload,
        isfinite=lambda tensor: SimpleNamespace(all=lambda: tensor.finite)))
    with pytest.raises(ValueError, match="nonfinite model tensor"):
        exec(compile(driver.checkpoint_program(), "fixture_validator", "exec"), {})


def test_prepare_cli_never_executes_without_flag(monkeypatch, tmp_path):
    source, output = tmp_path / "source", tmp_path / "out"
    (source / "python/minimetro_agent").mkdir(parents=True)
    (source / "python/minimetro_agent/model.py").write_text("# fixture")
    (source / "scripts").mkdir()
    (source / "scripts/evaluate_scratch_checkpoints.py").write_text("# fixture")
    monkeypatch.setattr(driver.core, "snapshot", lambda *args: {"fixture": "no native or ML"})
    monkeypatch.setattr(driver, "execute", lambda *_: pytest.fail("prepare must never launch"))
    assert driver.main(["--source", str(source), "--output", str(output)]) == 0
    assert (output / "protocol.json").is_file()


def test_embedded_preflight_is_syntax_valid_without_importing_torch():
    compile(driver.PROBE, "actor_preflight", "exec")
    compile(driver.checkpoint_program(), "actor_checkpoint", "exec")
