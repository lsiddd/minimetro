from contextlib import closing

import pytest
from minimetro_agent.contracts import plan
from minimetro_agent.engine.native import native_module


def initial(seed=42):
    with closing(native_module().SimBatch([seed], 1, "London")) as batch:
        return batch.observe_objects(controls=True)[0]


def test_independent_public_worlds_need_no_live_simulator_or_hidden_inputs():
    root = initial()
    seeds = [23, 23, 64, 97]
    contaminated = dict(root, seed=999, checkpoint=987, random=[1, 2, 3])
    contaminated["stations"] = [dict(s, hidden_births=[17]) for s in root["stations"]]
    forks = native_module().fork_public_belief
    with closing(forks(root, seeds, 4)) as worlds, closing(forks(contaminated, seeds)) as repeat:
        assert worlds.observe_objects(controls=True) == [root] * 4
        args = (list(range(4)), [plan()] * 4, [4200] * 4)
        step = worlds.step_active(*args, controls=True)
        assert step == repeat.step_active(*args, controls=True)
        a, b, c, d = step["observations"]
        assert a == b
        assert len({o["revision"] for o in (a, c, d)}) > 1


def test_public_beliefs_reject_invalid_batch_and_incompatible_rules():
    root = initial()
    forks = native_module().fork_public_belief
    for seeds, workers in (([], 1), ([1] * 257, 1), ([1], 0), ([1], 257)):
        with pytest.raises(RuntimeError):
            forks(root, seeds, workers)
    with pytest.raises(RuntimeError, match="rules"):
        forks(dict(root, rules_version=0), [1])
