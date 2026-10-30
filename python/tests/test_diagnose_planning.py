"""Safety and ranking checks for privileged planning diagnostics."""
from contextlib import redirect_stderr
import io
from pathlib import Path
import random
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from diagnose_planning import (candidate, exact_branches, parse_args, rank_diagnostics,
                               sample_arm, signature)
from minimetro_agent.contracts import plan
from minimetro_agent.native import NativeBatch, native_module
from minimetro_agent.plans import key


def test_rank_diagnostics_do_not_reward_an_arbitrary_tie_break():
    metrics = rank_diagnostics([0., 10., 20.], [1., 1., 1.], wait_index=0)
    assert metrics["kendall_tau_b"] is None
    assert metrics["strict_comparable_pairs"] == 0
    assert metrics["predicted_top_tie_count"] == 3
    assert metrics["predicted_top_uniform_tie_regret"] == 10.
    assert metrics["predicted_top_regret_range"] == [0., 20.]
    assert metrics["predicted_top_optimal_fraction"] == pytest.approx(1 / 3)


def test_rank_diagnostics_detect_complete_reversal_and_wait_relative_error():
    metrics = rank_diagnostics([0., 10., 20.], [20., 10., 0.], wait_index=0)
    assert metrics["kendall_tau_b"] == -1.
    assert metrics["strict_pairwise_agreement"] == 0.
    assert metrics["predicted_top_uniform_tie_regret"] == 20.
    assert metrics["action_effect_mae_vs_wait"] == 20.


def test_exact_branch_restores_original_tokens_when_rollout_fails():
    class FailingEngine:
        calls = []

        def checkpoint(self):
            return [17, 23]

        def restore(self, tokens):
            self.calls.append(tokens)
            return [{"tick": 60}, {"tick": 60}]

        def step(self, *_):
            raise RuntimeError("injected branch failure")

    engine = FailingEngine()
    with pytest.raises(RuntimeError, match="injected branch failure"):
        exact_branches(engine, [candidate(plan()["actions"])], [60], 60)
    assert engine.calls == [[17, 17], [17, 23]]


def test_proposal_sampling_is_reproducible_unique_and_retains_common_baselines():
    common = [candidate(plan()["actions"], "wait")]
    pool = common + [candidate([{"type": "choose_upgrade", "index": index}], "upgrade") for index in range(8)]
    first = sample_arm(pool, common, 5, random.Random(71))
    second = sample_arm(pool, common, 5, random.Random(71))
    assert first == second
    assert len(set(map(key, first))) == 5
    assert first[0] == common[0]


def test_cli_limits_prevent_oversized_scenario_batches_and_off_grid_horizons(tmp_path):
    output = str(tmp_path / "result.json")
    with redirect_stderr(io.StringIO()):
        with pytest.raises(SystemExit):
            parse_args(["--output", output, "--candidates", "65", "--particles", "2"])
        with pytest.raises(SystemExit):
            parse_args(["--output", output, "--horizons", "61"])


def test_native_exact_diagnostic_does_not_contaminate_real_future():
    try:
        native_module()
    except RuntimeError as error:
        pytest.skip(str(error))
    with NativeBatch([1001, 1001]) as engine:
        initial = engine.observe()
        original = engine.checkpoint()
        expected = engine.step([plan(), plan()], [120, 0])
        engine.restore(original)
        choices = [candidate(plan()["actions"]),
                   candidate([{"type": "set_line", "line": 0, "stops": [row["id"] for row in initial[0]["stations"]],
                               "closed": False}], "route")]
        exact_branches(engine, choices, [60, 120], 60)
        assert signature(engine.observe()) == signature(initial)
        assert engine.step([plan(), plan()], [120, 0]) == expected


def test_intermediate_horizons_preserve_continuation_across_upgrade():
    from minimetro_agent.policies import HeuristicPolicy

    with NativeBatch([1001, 1001]) as engine:
        state = engine.observe()[0]
        while state["tick"] < 4800 and not state.get("terminal"):
            action = HeuristicPolicy().act(state).plan
            state = engine.step([action, plan()], [min(60, 4800 - state["tick"]), 0])["observations"][0]
        assert state["tick"] == 4800
        choices = [candidate(plan()["actions"]), candidate(HeuristicPolicy().act(state).plan["actions"])]
        multiple, multiple_ledger = exact_branches(engine, choices, [720, 1800, 3600], 60)
        single, single_ledger = exact_branches(engine, choices, [3600], 60)
        assert multiple[3600] == single[3600]
        assert multiple_ledger["executed_ticks"] == single_ledger["executed_ticks"]
