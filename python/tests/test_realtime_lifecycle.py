"""A pending realtime decision cannot overlap the following episode's reset."""
import threading
import time

from minimetro_agent.contracts import Decision, plan
from minimetro_agent.runtime.realtime import play_realtime_episode


class TickEngine:
    def __init__(self, seeds):
        self.tick = 0
        self.closed = False

    def observe(self):
        return [{"tick": self.tick, "score": 0, "terminal": False, "revision": 0}]

    def step(self, plans, ticks):
        self.tick += ticks
        return {"observations": self.observe(), "outcomes": [{"accepted": True}]}

    def close(self):
        self.closed = True


class SlowStatefulPolicy:
    def __init__(self):
        self.active = threading.Event()
        self.resets_while_active = 0
        self.completed = 0

    def reset(self):
        self.resets_while_active += int(self.active.is_set())

    def act(self, observation, **kwargs):
        self.active.set()
        time.sleep(.04)
        self.completed += 1
        self.active.clear()
        return Decision(plan())


def test_pending_inference_finishes_before_policy_reuse_and_engine_closes():
    engines = []

    def factory(seeds):
        engine = TickEngine(seeds)
        engines.append(engine)
        return engine

    policy = SlowStatefulPolicy()
    for seed in (1, 2):
        metrics, _ = play_realtime_episode(policy, seed=seed, max_ticks=1, engine_factory=factory)
        assert metrics["pending_at_end"]
        assert not policy.active.is_set()
    assert policy.completed == 2
    assert policy.resets_while_active == 0
    assert all(engine.closed for engine in engines)
