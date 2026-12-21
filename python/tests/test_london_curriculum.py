import numpy as np
import pytest
import torch
from minimetro_agent.engine.native import native_module
from minimetro_agent.learning.london_curriculum import PrefixArchive, replay_prefixes
from minimetro_agent.policy.london_attention import (
    STOCK,
    WAIT,
    History,
    LondonAttention,
    frame,
    to_plan,
)


def test_archived_prefix_reaches_identical_city_and_public_history(tmp_path):
    seed = 6501742
    archive = PrefixArchive(tmp_path / "roots", bin_ticks=100)
    one = native_module().SimBatch([seed], 1, "London")
    two = native_module().SimBatch([seed], 1, "London")
    try:
        h = History()
        o = one.observe_objects()[0]
        episode = []
        states = {}
        for index in range(8):
            f = frame(o, h)
            action = [STOCK, 0, 0, 1, 0, 0] if index == 0 else [WAIT, 0, 0, 0, 0, 0]
            episode.append((f, action, 0, 0, 0, 0))
            states[o["tick"]] = o
            p = to_plan(o, action)
            r = one.step_active([0], [p], [100])
            h.observe(o["tick"], p, r["outcomes"][0]["accepted"])
            o = r["observations"][0]
        archive.add(seed, episode)
        root = archive.sample(1, np.random.default_rng(30))[0]
        histories = [History()]
        r = replay_prefixes(two, two.observe_objects(), histories, [root], 100)
        assert r[0] == states[root.tick] and histories[0].line == {0: 0}
        with pytest.raises(ValueError, match="training seeds"):
            archive.add(850001, episode)
    finally:
        one.close()
        two.close()


def test_tempered_on_policy_action_replays_its_exact_probability():
    b = native_module().SimBatch([6503765], 1, "London")
    net = LondonAttention(32, 4, 1)
    try:
        obs = b.observe_objects()[0]
        f = frame(obs, History())
        torch.manual_seed(5)
        a, p, _, _ = net.decide([f], behavior_temperature=0.41)
        _, q, _, _ = net.decide([f], a, behavior_temperature=0.41)
        torch.testing.assert_close(p, q)
    finally:
        b.close()
