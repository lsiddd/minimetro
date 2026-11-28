from concurrent.futures import Future

import pytest
from minimetro_agent.contracts import RULES_VERSION, Decision, plan
from minimetro_agent.runtime import realtime as realtime


class Clock:
    now = 0.0

    def perf_counter(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class Engine:
    instances = []
    change_revision = False

    def __init__(self, seeds):
        self.tick = 0
        self.commits = []
        self.instances.append(self)

    def observe(self):
        return [{"schema_version": 2, "rules_version": RULES_VERSION, "tick": self.tick,
                 "elapsed_seconds": self.tick / 60, "score": 0,
                 "revision": 2 if self.change_revision and self.tick else 1,
                 "terminal": False, "upgrade_offers": [], "stations": [],
                 "trains": [], "lines": [], "stock": {}}]

    def step(self, plans, n_ticks):
        if n_ticks == 0:
            self.commits.append((self.tick, plans[0]))
        self.tick += n_ticks
        return {"observations": self.observe(), "executed_ticks": [n_ticks],
                "outcomes": [{"accepted": True, "applied": 1, "reason": None}]}


class Policy:
    def reset(self):
        pass

    def act(self, observation, *, deterministic=False):
        return Decision(plan())


def setup_clock(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(realtime.time, "perf_counter", clock.perf_counter)
    monkeypatch.setattr(realtime.time, "sleep", clock.sleep)
    Engine.instances = []
    Engine.change_revision = False
    return clock


def test_pending_inference_does_not_stop_transport_or_hide_deadline(monkeypatch):
    setup_clock(monkeypatch)

    class PendingPool:
        def __init__(self, **kwargs):
            pass

        def submit(self, *args):
            return Future()

        def shutdown(self, **kwargs):
            pass

    monkeypatch.setattr(realtime, "ThreadPoolExecutor", PendingPool)
    metrics, _ = realtime.play_realtime_episode(Policy(), seed=1, max_ticks=6,
                                               budget_ms=20, engine_factory=Engine)
    assert metrics["ticks"] == 6
    assert metrics["deadline_misses"] == 1
    assert metrics["pending_at_end"]
    assert not Engine.instances[0].commits


class ImmediatePool:
    def __init__(self, **kwargs):
        pass

    def submit(self, function, *args):
        future = Future()
        future.set_result(function(*args))
        return future

    def shutdown(self, **kwargs):
        pass


def test_structural_wakeup_retries_discard_without_delaying_heartbeat(monkeypatch):
    clock = setup_clock(monkeypatch)
    requests = []
    feedback = []

    class Track(Policy):
        def confirm_previous(self, obs, previous, previous_outcome=None):
            feedback.append(previous_outcome)

        def act(self, obs, **kwargs):
            requests.append(obs["tick"])
            return Decision(plan())

    class NewStation(Engine):
        def observe(self):
            obs = super().observe()[0]
            if self.tick:
                obs.update(revision=2, stations=[{"id": 7, "x": 2, "y": 1, "shape": "Circle",
                                                 "pressure": 0, "queue": []}])
            return [obs]

        def step(self, proposals, n_ticks):
            result = super().step(proposals, n_ticks)
            if not n_ticks:
                result["outcomes"] = [{"accepted": False, "applied": 0}]
            return result

    class Pool(ImmediatePool):
        def submit(self, fn, *args):
            future = super().submit(fn, *args)
            if len(requests) == 1:
                future.done = lambda: clock.now >= 0.035
            return future

    monkeypatch.setattr(realtime, "ThreadPoolExecutor", Pool)
    metrics, _ = realtime.play_realtime_episode(Track(), seed=22, decision_ticks=300,
                                                max_ticks=62, engine_factory=NewStation)
    assert requests == [0, 6, 60]
    assert feedback == [None, "discarded", "rejected"]
    assert metrics["stale_decisions"] == 1 and metrics["rejected_decisions"] == 2


def test_native_zoom_updates_preserve_inflight_responses_and_regular_heartbeats(monkeypatch):
    from minimetro_agent.engine.native import NativeBatch

    clock = setup_clock(monkeypatch)
    ticks = []

    class Track(Policy):
        def act(self, observation, **kwargs):
            ticks.append(observation["tick"])
            return Decision(plan())

    class Delayed(ImmediatePool):
        def submit(self, fn, *args):
            future = super().submit(fn, *args)
            ready = clock.now + 0.042  # several genuine simulation ticks pass during inference
            future.done = lambda: clock.now >= ready
            return future

    def growing_city(seeds):
        batch = NativeBatch(seeds)
        first = batch.step([plan()], 1203)["observations"][0]
        next_obs = batch.step([plan()], 6)["observations"][0]
        assert first["revision"] != next_obs["revision"]
        assert realtime.native.public_structure_compatible(first, next_obs)
        return batch

    monkeypatch.setattr(realtime, "ThreadPoolExecutor", Delayed)
    metrics, _ = realtime.play_realtime_episode(
        Track(), seed=801337, decision_ticks=300, max_ticks=67, engine_factory=growing_city,
    )
    assert ticks == [1209, 1269]
    assert metrics["decisions"] == 2 and metrics["stale_decisions"] == 0


def test_current_completed_response_is_applied_at_its_actual_tick(monkeypatch):
    setup_clock(monkeypatch)

    monkeypatch.setattr(realtime, "ThreadPoolExecutor", ImmediatePool)
    metrics, _ = realtime.play_realtime_episode(Policy(), seed=1, max_ticks=6,
                                               budget_ms=200, engine_factory=Engine)
    assert metrics["decisions"] == 1
    assert metrics["ticks"] == 6
    assert metrics["deadline_misses"] == 0
    assert Engine.instances[0].commits == [(0, plan())]


def test_realtime_requests_the_selected_city(monkeypatch):
    setup_clock(monkeypatch)
    monkeypatch.setattr(realtime, "ThreadPoolExecutor", ImmediatePool)

    class CityEngine(Engine):
        def __init__(self, seeds, *, city):
            super().__init__(seeds)
            self.city = city

        def observe(self):
            return [{**super().observe()[0], "map": self.city}]

    metrics, _ = realtime.play_realtime_episode(Policy(), seed=1, city="Lagos",
                                                max_ticks=2, engine_factory=CityEngine)
    assert metrics["map"] == "Lagos"


def test_late_policy_completion_during_a_slow_simulation_step_counts_as_a_miss(monkeypatch):
    clock = setup_clock(monkeypatch)

    class SlowStep(Engine):
        def step(self, plans, ticks):
            if ticks and not self.tick:
                clock.now += 0.08
            return super().step(plans, ticks)

    class ReadyDuringStep:
        def done(self):
            return clock.now >= 0.05

        def result(self):
            return Decision(plan())

    class Pool(ImmediatePool):
        def submit(self, *args):
            return ReadyDuringStep()

    monkeypatch.setattr(realtime, "ThreadPoolExecutor", Pool)
    metrics, _ = realtime.play_realtime_episode(Policy(), seed=1, max_ticks=5,
                                                budget_ms=50, engine_factory=SlowStep)
    assert metrics["decisions"] == 1
    assert metrics["deadline_misses"] == 1
    assert not Engine.instances[0].commits


def test_a_pending_action_cannot_be_applied_after_the_episode_horizon(monkeypatch):
    setup_clock(monkeypatch)

    class ReadyAtHorizon:
        def done(self):
            return Engine.instances[0].tick == 2

        def result(self):
            return Decision(plan())

    class Pool(ImmediatePool):
        def submit(self, *args):
            return ReadyAtHorizon()

    monkeypatch.setattr(realtime, "ThreadPoolExecutor", Pool)
    metrics, _ = realtime.play_realtime_episode(Policy(), seed=1, max_ticks=2, engine_factory=Engine)
    assert metrics["ticks"] == 2 and metrics["pending_at_end"]
    assert not Engine.instances[0].commits


def test_geometry_changed_during_inference_discards_the_response(monkeypatch):
    clock = setup_clock(monkeypatch)
    Engine.change_revision = True

    class DelayedFuture:
        def done(self):
            return clock.now >= 0.03

        def result(self):
            return Decision(plan())

    class DelayedPool:
        def __init__(self, **kwargs):
            pass

        def submit(self, *args):
            return DelayedFuture()

        def shutdown(self, **kwargs):
            pass

    monkeypatch.setattr(realtime, "ThreadPoolExecutor", DelayedPool)
    metrics, _ = realtime.play_realtime_episode(Policy(), seed=1, max_ticks=6,
                                               budget_ms=200, engine_factory=Engine)
    assert metrics["stale_decisions"] == 1
    assert not Engine.instances[0].commits


def test_unresolved_upgrade_ends_realtime_evaluation(monkeypatch):
    setup_clock(monkeypatch)
    monkeypatch.setattr(realtime, "ThreadPoolExecutor", ImmediatePool)

    class UpgradeEngine(Engine):
        def observe(self):
            return [{**super().observe()[0], "upgrade_offers": ["Line", "Carriage"]}]

        def step(self, plans, n_ticks):
            assert len(self.commits) < 32, "the evaluation failed to detect the stall"
            return super().step(plans, n_ticks)

    with pytest.raises(RuntimeError, match="unresolved for 32 decisions"):
        realtime.play_realtime_episode(Policy(), seed=1, max_ticks=6, engine_factory=UpgradeEngine)


def test_neural_options_follow_the_episode_decision_interval_and_forks(monkeypatch):
    from minimetro_agent.policy.loading import ModelConfig, NeuralPolicy, build_model

    network = build_model(ModelConfig(width=8, graph_layers=0))
    policy = NeuralPolicy(network)
    selected_ticks = []

    def candidates(observation):
        selected_ticks.append(observation["tick"])
        return [{"type": "plan", "actions": plan()["actions"], "family": "wait", "duration": 2}]

    monkeypatch.setattr(network, "candidates", candidates)
    setup_clock(monkeypatch)
    monkeypatch.setattr(realtime, "ThreadPoolExecutor", ImmediatePool)
    realtime.play_realtime_episode(
        policy, seed=1, decision_ticks=2, max_ticks=7, budget_ms=200, engine_factory=Engine
    )
    assert selected_ticks == [0, 4]
    fork = policy.fork()
    observation = Engine.instances[0].observe()[0]
    assert fork.act(observation).diagnostics["holding"]
    fork.act({**observation, "tick": 8})
    assert fork.hold_until == 12


def test_restored_policy_holds_for_its_training_interval_and_reacts_to_new_station(
    tmp_path, monkeypatch
):
    import torch
    from minimetro_agent.policy.loading import ModelConfig, build_model, load_policy, model_payload

    model = build_model(ModelConfig(width=8, graph_layers=0))
    checkpoint = tmp_path / "trained.pt"
    torch.save({"schema_version": 2, "train_config": {"decision_ticks": 300},
                **model_payload(model)}, checkpoint)
    policy, _ = load_policy(checkpoint)
    policy.reset()  # the desktop service starts a new session
    choices = [{"type": "plan", "actions": plan()["actions"], "family": "wait", "duration": 1}]
    monkeypatch.setattr(policy.model, "candidates", lambda obs: choices)
    start = Engine([1]).observe()[0]
    policy.act(start)
    assert policy.hold_until == 300
    before = {**start, "tick": 60}
    policy.confirm_previous(before, plan())
    assert policy.act(before).diagnostics["holding"]
    station = {"id": 1, "x": 10, "y": 5, "shape": "Square", "queue": [], "pressure": 0}
    changed = {**start, "tick": 120, "stations": [station]}
    policy.confirm_previous(changed, plan())
    assert not policy.act(changed).diagnostics.get("holding")
    assert policy.hold_until == 420
