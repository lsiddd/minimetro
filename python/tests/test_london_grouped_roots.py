from types import SimpleNamespace

import numpy as np
from minimetro_agent.learning import london_endgame_roots as module


def test_paired_completions_are_adjacent_and_roots_close_on_early_exit(monkeypatch):
    pools = []

    class Roots:
        def __init__(self, net, seeds, config, reuses):
            self.seeds = seeds
            self.reuses = reuses
            self.calls = 0
            self.closed = False
            self.opening_decisions = 300
            self.opening_cpu_seconds = 2
            self.continuation_cpu_seconds = 0
            pools.append(self)

        def collect(self, net):
            self.calls += 1
            self.continuation_cpu_seconds += 1
            episodes = [(seed, self.calls) for seed in self.seeds]
            rows = [dict(seed=seed, call=self.calls) for seed in self.seeds]
            return episodes, rows

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.closed = True

    monkeypatch.setattr(module, "LondonEndgameRoots", Roots)
    config = SimpleNamespace(games=6, group_size=2, endgame_reuses=4)
    iterator = module.grouped_root_batches(object(), config, np.random.default_rng(71))
    try:
        first, second, third = (next(iterator) for _ in range(3))
        for episodes, rows, stats in (first, second, third):
            assert [(r["seed"], r["call"]) for r in rows] == episodes
            assert len(episodes) == 6 and len(set(s for s, _ in episodes)) == 3
            for i in (0, 2, 4):
                assert episodes[i][0] == episodes[i + 1][0]
                assert episodes[i + 1][1] == episodes[i][1] + 1
                assert episodes[i][0] >= 4_000_000
            assert stats["continuation_cpu_seconds"] == 2
        assert [r["seed"] for r in first[1]] == [r["seed"] for r in second[1]]
        assert {r["seed"] for r in first[1]}.isdisjoint(r["seed"] for r in third[1])
        assert [batch[2]["fresh_training_cities"] for batch in (first, second, third)] == [3, 0, 3]
        assert [batch[2]["opening_decisions_simulated"] for batch in (first, second, third)] == [
            300,
            0,
            300,
        ]
        assert pools[0].closed and not pools[1].closed
    finally:
        iterator.close()
    assert all(p.closed for p in pools)
