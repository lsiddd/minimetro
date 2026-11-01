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
    from minimetro_agent.runtime.planner import SampledPlanner
    from minimetro_agent.policy.baselines import HeuristicPolicy
    planner = SampledPlanner(HeuristicPolicy())
    try:
        assert planner.factory is not planner.belief.factory
        assert planner.factory.workers == planner.belief.factory.workers == 1
    finally:
        planner.close()
