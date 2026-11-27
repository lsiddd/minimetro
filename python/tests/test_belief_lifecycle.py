"""Persistent scenario owners must finish before their service is closed."""
import threading

from minimetro_agent.runtime import service as service


def test_background_belief_close_waits_for_update_and_drops_owner(monkeypatch):
    entered, release, closed = threading.Event(), threading.Event(), threading.Event()

    class Belief:
        seeds = [7]
        weights = [1.0]
        diagnostics = {}

        def update(self, *_args):
            entered.set()
            assert release.wait(timeout=3)

        def close(self):
            closed.set()

    monkeypatch.setattr(service, "PublicBelief", Belief)
    background = service.BackgroundBelief()
    background.submit(1, {"tick": 0}, None)
    assert entered.wait(timeout=3)
    done = threading.Event()
    closing = threading.Thread(target=lambda: (background.close(), done.set()))
    closing.start()
    assert not done.wait(timeout=0.02)
    release.set()
    closing.join(timeout=3)
    assert done.is_set() and closed.is_set() and not background.thread.is_alive()
    background.close()


def test_public_filter_and_rollouts_do_not_share_a_scenario_pool():
    from minimetro_agent.policy.baselines import HeuristicPolicy
    from minimetro_agent.runtime.planner import SampledPlanner
    planner = SampledPlanner(HeuristicPolicy())
    try:
        assert planner.factory is not planner.belief.factory
        assert planner.factory.workers == planner.belief.factory.workers == 1
    finally:
        planner.close()


def test_same_tick_edit_refreshes_scenarios_without_adding_prediction_evidence():
    from minimetro_agent.runtime.belief import PublicBelief

    builds = []

    class Forecast:
        def __init__(self, observation, seeds):
            self.closed = False
            builds.append(self)

        def close(self):
            self.closed = True

    belief = PublicBelief(factory=Forecast)
    try:
        belief.update({"tick": 60, "revision": 1})
        belief.update({"tick": 60, "revision": 1})
        assert len(builds) == 1
        belief.update({"tick": 60, "revision": 2})
        assert len(builds) == 2 and builds[0].closed
        assert belief.updates == 0
        assert belief.last_observation["revision"] == 2
    finally:
        belief.close()


def test_failed_rebuild_can_retry_identical_frame_with_fresh_scenarios():
    from unittest.mock import Mock

    import pytest
    from minimetro_agent.runtime.belief import PublicBelief

    first, recovered = Mock(), Mock()
    first.step.return_value = {"observations": [{"tick": 1}]}
    factory = Mock(side_effect=[first, ValueError("cannot reconstruct"), recovered])
    belief = PublicBelief(particles=1, factory=factory)
    try:
        belief.update({"tick": 0})
        with pytest.raises(ValueError, match="cannot reconstruct"):
            belief.update({"tick": 1})
        first.close.assert_called_once()
        belief.update({"tick": 1})
        assert belief.predictions is recovered
        assert belief.updates == 0
    finally:
        belief.close()
    recovered.close.assert_called_once()
