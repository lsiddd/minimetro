"""Pure control tests: no Torch, learned model, native simulator or rollout."""
from copy import deepcopy
import pickle
import random
from types import SimpleNamespace

import pytest

from minimetro_agent import one_option
from minimetro_agent.contracts import Decision, plan
from minimetro_agent.episodes import record_feedback
from minimetro_agent.one_option import OneOptionConfig, OneOptionPlanner


def observation(tick=0):
    return {"schema_version": 1, "map": "London", "mode": "Normal", "tick": tick,
            "score": 0, "terminal": False, "elapsed_seconds": tick / 60,
            "stations": [{"id": 1, "x": 0., "y": 0., "shape": "Circle", "queue": [], "pressure": 0.},
                         {"id": 2, "x": 100., "y": 0., "shape": "Square", "queue": [], "pressure": 0.}],
            "lines": [{"index": 0, "stops": [1, 2], "closed": False}], "trains": [],
            "stock": {"locomotives": 1, "carriages": 0, "tunnels": 3,
                      "interchanges": 0, "unlocked_lines": 1}}


def catalog():
    return [{"type": "plan", "actions": [{"type": "set_line", "line": 0, "stops": [2, 1], "closed": False}],
             "family": "replace", "duration": 1, "grammar_version": 1},
            {"type": "plan", "actions": [{"type": "wait"}], "family": "wait",
             "duration": 4, "grammar_version": 1}]


class FakePolicy:
    def __init__(self, seed=7, *, chosen=0):
        self.model = SimpleNamespace(config=SimpleNamespace(architecture_version=4))
        self.actions = catalog()
        self.rng, self.chosen = random.Random(seed), chosen
        self.hidden, self.context, self.hold_until = 0, [0.] * 32, -1
        self.last_proposal, self.last_observation = plan(), None
        self.hold_observation = None
        self.calls = 0

    def reset(self):
        self.hidden, self.context, self.hold_until = 0, [0.] * 32, -1

    def reseed(self, seed):
        self.rng.seed(seed)

    def fork(self):
        return deepcopy(self)

    def act(self, obs, *, deterministic=False):
        self.calls += 1
        draw = self.rng.random()
        index = self.chosen if self.chosen is not None else int(draw > .5)
        actions = self.actions
        hidden = self.hidden
        self.hidden += 1
        selected = actions[index]
        self.hold_until = obs["tick"] + selected["duration"] * 60
        self.last_proposal = deepcopy(plan(selected["actions"]))
        self.last_observation = deepcopy(obs)
        return Decision(self.last_proposal,
                        {"duration": selected["duration"], "family": selected["family"]},
                        {"catalog": actions, "action_index": index, "hidden": hidden,
                         "context": list(self.context), "log_probability": draw})

    def observe_transition(self, before, decision, after, outcomes, ticks):
        self.context = [0.] * 32
        self.context[9:12] = [float(outcomes.get("accepted", True)), float(not outcomes.get("accepted", True)), 1.]
        self.context[12] = ticks


class FakeBelief:
    def __init__(self, calibrated=True):
        self.diagnostics = {"calibrated": calibrated}
        self.updates = []

    def update(self, obs, previous):
        self.updates.append((deepcopy(obs), deepcopy(previous)))

    def scenario_seeds(self, count):
        return [17, 29][:count]

    def reset(self):
        self.updates.clear()

    def close(self):
        pass


class FakeBatch:
    def __init__(self, observations, *, interrupt_at=None, terminal_at=None, stall_after=None,
                 reject_route=False, mismatch=False, clock=None):
        self.states = deepcopy(observations)
        if mismatch:
            self.states[0]["stock"]["locomotives"] += 1
        self.commands = [None] * len(observations)
        self.interrupt_at, self.terminal_at, self.stall_after = interrupt_at, terminal_at, stall_after
        self.reject_route, self.clock = reject_route, clock
        self.calls, self.closed = [], False

    def observe(self):
        return deepcopy(self.states)

    def close(self):
        self.closed = True

    def step(self, plans, ticks):
        ticks = [ticks] * len(plans) if isinstance(ticks, int) else ticks
        self.calls.append((deepcopy(plans), list(ticks)))
        if self.clock:
            self.clock[0] += .01
        outcomes, executed = [], []
        for index, (proposal, requested) in enumerate(zip(plans, ticks)):
            if self.commands[index] is None:
                self.commands[index] = deepcopy(proposal)
            route = self.commands[index]["actions"][0]["type"] == "set_line"
            accepted = not (self.reject_route and route)
            state = self.states[index]
            advance = requested
            for cap in (self.terminal_at, self.stall_after):
                if cap is not None:
                    advance = min(advance, max(0, cap - state["tick"]))
            state["tick"] += advance
            state["elapsed_seconds"] = state["tick"] / 60
            # Distinct controlled returns make wait4 preferable to route1.
            state["score"] += advance / 60 if not route else 0.
            if self.interrupt_at is not None and state["tick"] >= self.interrupt_at:
                state["stations"][0]["pressure"] = .8
            if self.terminal_at is not None and state["tick"] >= self.terminal_at:
                state["terminal"] = True
            outcomes.append({"accepted": accepted})
            executed.append(advance)
        return {"observations": self.observe(), "outcomes": outcomes, "executed_ticks": executed}


def wrapper(monkeypatch, *, config=None, policy=None, belief=None, calibration=None, **engine_options):
    batches, inputs, leaves = [], [], []

    def factory(observations, seeds):
        inputs.append((deepcopy(observations), list(seeds)))
        result = FakeBatch(observations, **engine_options)
        batches.append(result)
        return result

    agent = OneOptionPlanner(policy or FakePolicy(), config=config or OneOptionConfig(candidates=2),
                             factory=factory, belief=belief or FakeBelief(),
                             calibration=calibration or {"validated": True, "gamma": 1., "deterministic": False})
    monkeypatch.setattr(agent, "_proposal_probabilities", lambda obs, ref: [1 / len(ref.training["catalog"])] * len(ref.training["catalog"]))

    def values(observations, policies):
        leaves.extend((deepcopy(obs), deepcopy(policy.context)) for obs, policy in zip(observations, policies))
        return [0.] * len(observations)

    monkeypatch.setattr(agent, "_leaf_values", values)
    return agent, batches, inputs, leaves


def forbidden(*args, **kwargs):
    raise AssertionError("this path must not be invoked")


def test_reference_only_is_bitwise_passthrough_without_belief_or_future_calls(monkeypatch):
    direct, inner = FakePolicy(chosen=None), FakePolicy(chosen=None)
    agent = OneOptionPlanner(inner, config=OneOptionConfig(candidates=1), factory=forbidden)
    monkeypatch.setattr(agent, "_ensure_belief", forbidden)
    monkeypatch.setattr(agent, "_proposal_probabilities", forbidden)
    monkeypatch.setattr(agent, "_leaf_values", forbidden)
    for tick in range(0, 2400, 240):
        obs, after = observation(tick), observation(tick + 240)
        left, right = direct.act(obs), agent.act(obs)
        assert pickle.dumps(left) == pickle.dumps(right)
        assert pickle.dumps(direct.rng.getstate()) == pickle.dumps(inner.rng.getstate())
        assert direct.hidden == inner.hidden and direct.hold_until == inner.hold_until
        record_feedback(direct, obs, left, after, {"accepted": True}, 240)
        record_feedback(agent, obs, right, after, {"accepted": True}, 240)
        assert direct.context == inner.context


def test_reference_only_reset_and_close_do_not_touch_an_unused_belief():
    belief = SimpleNamespace(reset=forbidden, close=forbidden)
    agent = OneOptionPlanner(FakePolicy(), config=OneOptionConfig(candidates=1), belief=belief)
    agent.reset()
    agent.close()


def test_reseed_keeps_reference_only_actor_stream_exact_without_extra_draws(monkeypatch):
    direct, inner = FakePolicy(chosen=None), FakePolicy(chosen=None)
    agent = OneOptionPlanner(inner, config=OneOptionConfig(candidates=1), factory=forbidden)
    monkeypatch.setattr(agent, "_ensure_belief", forbidden)
    direct.reseed(980001 ^ 0x5A17)
    agent.reseed(980001 ^ 0x5A17)
    direct.reset()
    agent.reset()
    assert pickle.dumps(direct.act(observation())) == pickle.dumps(agent.act(observation()))
    assert direct.rng.getstate() == inner.rng.getstate()


def test_reseed_makes_search_independent_of_preceding_scenarios_and_sharding(monkeypatch):
    class FakePool:
        def __init__(self, workers):
            pass

        def __call__(self, observations, seeds):
            rows = observations if isinstance(observations, list) else [observations for _ in seeds]
            return FakeBatch(rows)

        def close(self):
            pass

    monkeypatch.setattr(one_option, "ScenarioPool", FakePool)

    def make():
        policy = FakePolicy()
        policy.actions += [{**deepcopy(catalog()[1]), "duration": duration} for duration in (1, 2, 3, 5, 6)]
        agent, _, _, _ = wrapper(monkeypatch, policy=policy,
                                  config=OneOptionConfig(require_calibration=False))
        agent.belief, agent._custom_belief = None, False
        return agent

    previous, fresh = make(), make()
    previous.reseed(980001 ^ 0x5A17)
    previous.reset()
    previous.act(observation())
    for agent in (previous, fresh):
        agent.reseed(980002 ^ 0x5A17)
        agent.reset()
    a, b = previous.act(observation()), fresh.act(observation())
    for name in ("candidate_catalog_indices", "scenario_seeds", "candidate_returns"):
        assert a.diagnostics[name] == b.diagnostics[name]
    assert a.plan == b.plan and previous.rng.getstate() == fresh.rng.getstate()
    assert previous.policy.rng.getstate() == fresh.policy.rng.getstate()


def test_complete_duration4_bootstraps_at240_and_search_has_no_actor_likelihood(monkeypatch):
    agent, batches, inputs, leaves = wrapper(monkeypatch)
    before = deepcopy(agent.policy.actions)
    actual = agent.act({**observation(), "private_seed": 999})
    assert actual.diagnostics["duration"] == 4 and not actual.training
    assert sorted(obs["tick"] for obs, _ in leaves) == [60, 60, 240, 240]
    assert actual.diagnostics["option_executed_ticks"] == [60, 60, 240, 240]
    assert actual.diagnostics["simulated_ticks"] == 600
    assert agent.policy.calls == 1 and agent.policy.hidden == 1 and agent.policy.hold_until == 240
    assert all("private_seed" not in obs for values, _ in inputs for obs in values)
    assert agent.policy.actions == before
    assert actual.diagnostics["family"] == "wait"
    baseline = FakePolicy()
    baseline.act(observation())
    assert agent.policy.rng.getstate() == baseline.rng.getstate()


def test_k4_keeps_distinct_durations_for_identical_wait_commands(monkeypatch):
    policy = FakePolicy()
    policy.actions += [{**deepcopy(catalog()[1]), "duration": duration} for duration in (1, 2)]
    agent, _, _, leaves = wrapper(monkeypatch, policy=policy, config=OneOptionConfig())
    decision = agent.act(observation())
    assert len(decision.diagnostics["candidate_catalog_indices"]) == 4
    assert sorted(decision.diagnostics["candidate_durations"]) == [1, 1, 2, 4]
    assert sorted(obs["tick"] for obs, _ in leaves) == [60, 60, 60, 60, 120, 120, 240, 240]


def test_public_belief_transport_is_counted_separately_from_search(monkeypatch):
    agent, _, _, _ = wrapper(monkeypatch, config=OneOptionConfig(candidates=2, require_calibration=False))
    counted = one_option._CountedPool(lambda observations, seeds: FakeBatch(
        [deepcopy(observations) for _ in seeds]), agent.ledger, "belief")
    agent.belief = one_option.PublicBelief(particles=2, seed=71, factory=counted)
    before = observation()
    first = agent.act(before)
    after = observation(240)
    after["score"] = 4.
    record_feedback(agent, before, first, after, {"accepted": True}, 240)
    second = agent.act(after)
    ledger = second.diagnostics["planning_ledger"]
    assert ledger["belief_ticks"] == 480
    assert ledger["search_ticks"] == 600
    assert second.diagnostics["simulated_ticks"] == 1080


def test_failed_previous_live_command_is_not_assumed_applied_by_belief(monkeypatch):
    agent, _, _, _ = wrapper(monkeypatch, config=OneOptionConfig(candidates=1))
    before, after = observation(), observation(60)
    attempted = agent.act(before)
    record_feedback(agent, before, attempted, after, {"accepted": False}, 60)
    agent.config = OneOptionConfig(candidates=2)
    agent.act(after)
    assert agent.belief.updates[-1][1] == plan()


def test_public_interrupt_is_a_valid_earlier_option_boundary(monkeypatch):
    agent, _, _, leaves = wrapper(monkeypatch, interrupt_at=120)
    decision = agent.act(observation())
    assert sorted(obs["tick"] for obs, _ in leaves) == [60, 60, 120, 120]
    assert decision.diagnostics["option_boundaries_complete"]


def test_terminal_leaves_never_query_value(monkeypatch):
    agent, _, _, _ = wrapper(monkeypatch, terminal_at=30)
    monkeypatch.setattr(agent, "_leaf_values", forbidden)
    decision = agent.act(observation())
    assert decision.diagnostics["leaf_value_queries"] == 0
    assert decision.diagnostics["simulated_ticks"] == 120


def test_rejected_reference_advances_time_and_remains_a_comparable_baseline(monkeypatch):
    agent, batches, _, leaves = wrapper(monkeypatch, reject_route=True)
    decision = agent.act(observation())
    assert decision.diagnostics["improved_reference"]
    assert decision.diagnostics["option_executed_ticks"] == [60, 60, 240, 240]
    assert [context[10] for obs, context in leaves if obs["tick"] == 60] == [1., 1.]
    assert batches[0].calls[0][1] == [60] * 4


def test_stalled_midoption_never_queries_hypothetical_leaf(monkeypatch):
    agent, _, _, _ = wrapper(monkeypatch, stall_after=120)
    monkeypatch.setattr(agent, "_leaf_values", forbidden)
    decision = agent.act(observation())
    assert decision.diagnostics["fallback"] == "incomplete_option_boundary"
    assert decision.plan == plan(catalog()[0]["actions"])
    assert decision.diagnostics["simulated_ticks"] == 360


@pytest.mark.parametrize("unsupported", ["missing_station", "empty_train_route"])
def test_unsupported_public_states_fall_back_before_factory(monkeypatch, unsupported):
    agent, batches, _, _ = wrapper(monkeypatch)
    obs = observation()
    if unsupported == "missing_station":
        obs["lines"][0]["stops"] = [1, 99, 2]
    else:
        obs["lines"][0]["stops"] = []
        obs["trains"] = [{"id": 7, "line": 0, "carriages": 0}]
    decision = agent.act(obs)
    assert not batches and decision.diagnostics["fallback"] in {
        "incomplete_public_geometry", "visible_train_without_active_route"}
    assert agent.policy.calls == 1


def test_zero_step_resource_mismatch_does_not_select_a_branch(monkeypatch):
    agent, batches, _, _ = wrapper(monkeypatch, mismatch=True)
    decision = agent.act(observation())
    assert decision.diagnostics["fallback"] == "public_projection_mismatch"
    assert not batches[0].calls and decision.diagnostics["simulated_ticks"] == 0


def test_expired_search_accounts_ticks_and_preserves_reference_actor_rng(monkeypatch):
    clock = [0.]
    monkeypatch.setattr(one_option, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    agent, _, _, _ = wrapper(monkeypatch, clock=clock)
    agent.budget_ms = 1.
    direct = FakePolicy()
    expected = direct.act(observation())
    monkeypatch.setattr(agent, "_leaf_values", forbidden)
    decision = agent.act(observation())
    assert decision.diagnostics["fallback"] == "deadline"
    assert decision.plan == expected.plan and decision.diagnostics["simulated_ticks"] == 600
    assert agent.policy.rng.getstate() == direct.rng.getstate()
    assert agent.policy.last_proposal == direct.last_proposal == expected.plan
    assert agent.policy.hold_until == direct.hold_until
    assert agent.policy.last_observation == direct.last_observation
    assert decision.diagnostics["duration"] == expected.diagnostics["duration"]
    assert not decision.training  # Search wrapper is evaluation-only, including fallbacks.


def test_value_gate_and_belief_gate_do_not_silently_change_to_r_only(monkeypatch):
    agent, batches, _, _ = wrapper(monkeypatch)
    agent.calibration = {}
    assert agent.act(observation()).diagnostics["fallback"] == "value_uncalibrated"
    assert not batches
    agent.calibration = {"validated": True}
    agent.belief.diagnostics["calibrated"] = False
    assert agent.act(observation(240)).diagnostics["fallback"] == "belief_uncalibrated"
    assert not batches


def test_r_only_is_explicit_and_never_uses_leaf_network(monkeypatch):
    agent, _, _, _ = wrapper(monkeypatch, config=OneOptionConfig(candidates=2, use_value=False))
    monkeypatch.setattr(agent, "_leaf_values", forbidden)
    result = agent.act(observation())
    assert result.diagnostics["leaf_value_queries"] == 0
    assert result.diagnostics["r_only_duration_confound"]
    assert result.diagnostics["value_validation_scope"] == "own_policy_return_forecasts_not_action_ranking"


@pytest.mark.parametrize("ticks", [1, 30, 59, 61, 120])
def test_one_option_rejects_clocks_not_supported_by_the_policy_hold(ticks):
    with pytest.raises(ValueError, match="decision_ticks=60"):
        OneOptionConfig(decision_ticks=ticks)


@pytest.mark.parametrize("field", ["tick", "score", "map", "mode", "terminal", "station_id", "shape", "interchange"])
def test_zero_step_signature_catches_exact_public_fields_but_not_censored_poses(field):
    original, changed = observation(), observation()
    if field == "station_id":
        changed["stations"][0]["id"] = 99
    elif field in {"shape", "interchange"}:
        changed["stations"][0][field] = "Triangle" if field == "shape" else True
    else:
        changed[field] = {"tick": 1, "score": 1., "map": "Paris", "mode": "Extreme", "terminal": True}[field]
    assert one_option.projection_signature(original) != one_option.projection_signature(changed)
    changed = deepcopy(original)
    changed["stations"][0].update(x=10., y=20., queue=["Square"], pressure=.5)
    assert one_option.projection_signature(original) == one_option.projection_signature(changed)


def test_no_human_control_heuristic_is_called(monkeypatch):
    from minimetro_agent.policies import HeuristicPolicy
    monkeypatch.setattr(HeuristicPolicy, "act", forbidden)
    agent, _, _, _ = wrapper(monkeypatch)
    assert agent.act(observation()).diagnostics["option_boundaries_complete"]


def test_cli_opt_in_keeps_legacy_mode_default_and_rejects_incompatible_evaluation_mode(monkeypatch):
    from minimetro_agent.cli import parser
    from minimetro_agent.evaluation import evaluate
    assert parser().parse_args(["evaluate"]).planner_mode == "sampled"
    args = parser().parse_args(["evaluate", "--agent", "planner", "--planner-mode", "one-option",
                                "--one-option-candidates", "1", "--one-option-particles", "2"])
    assert args.planner_mode == "one-option" and args.one_option_candidates == 1
    with pytest.raises(ValueError, match="headless evaluation"):
        evaluate(agent="planner", seeds=[1], planner_mode="one-option", realtime=True)
    with pytest.raises(ValueError, match="headless evaluation"):
        evaluate(agent="policy", seeds=[1], planner_mode="one-option")
    from minimetro_agent import evaluation
    monkeypatch.setattr(evaluation, "make_policy", forbidden)
    with pytest.raises(ValueError, match="decision_ticks=60"):
        evaluate(agent="planner", seeds=[1], planner_mode="one-option", decision_ticks=30)


def test_evaluation_reseeds_the_whole_wrapper_for_each_scenario_without_simulating(monkeypatch, tmp_path):
    from minimetro_agent import evaluation
    seeds, saved = [], {}

    class TrackingPlanner(OneOptionPlanner):
        def reseed(self, seed):
            seeds.append(seed)
            super().reseed(seed)

    class Store:
        def __init__(self, directory, *, kind, config):
            self.path = tmp_path
            saved.update(config)

        def finish(self, **kwargs):
            pass

    def episode(policy, **kwargs):
        assert isinstance(policy, TrackingPlanner)
        return {"score": 0., "terminal": True, "truncated": False,
                "decision_ms_p95": 0., "planning_ticks": 0}, []

    monkeypatch.setattr(evaluation, "make_policy", lambda *args, **kwargs: FakePolicy())
    monkeypatch.setattr(evaluation, "RunStore", Store)
    monkeypatch.setattr(evaluation, "play_episode", episode)
    monkeypatch.setattr(evaluation, "atomic_json", lambda *args: None)
    monkeypatch.setattr(one_option, "OneOptionPlanner", TrackingPlanner)
    evaluation.evaluate(agent="planner", seeds=[31, 19], planner_mode="one-option", directory=tmp_path)
    assert seeds == [31 ^ 0x5A17, 19 ^ 0x5A17]
    assert saved["planner_mode"] == "one-option" and saved["planner"]["candidates"] == 4


@pytest.mark.parametrize("version", [2, 3, 5, 6])
def test_unsupported_model_architectures_fail_before_any_native_factory(version):
    policy = FakePolicy()
    policy.model.config.architecture_version = version
    with pytest.raises(ValueError, match="architecture4"):
        OneOptionPlanner(policy, factory=forbidden)
