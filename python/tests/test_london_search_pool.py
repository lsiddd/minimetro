from contextlib import closing
from dataclasses import replace

import numpy as np
import torch
from minimetro_agent.engine.native import native_module
from minimetro_agent.learning.london_search_pool import search_batch, search_workers
from minimetro_agent.policy.london_attention import frame
from minimetro_agent.policy.london_controls import LondonControlAttention
from minimetro_agent.policy.london_search import SearchConfig, public_search_rng, search_control


@torch.inference_mode()
def test_parallel_search_keeps_parent_memory_and_replays_in_submission_order():
    torch.manual_seed(30)
    model = LondonControlAttention(16, 4, 1, True)
    config = SearchConfig(workers=4)
    with closing(native_module().SimBatch([23, 42, 73])) as source:
        cities = source.observe_objects(controls=True)
    cities[1].update(upgrade_offers=["Line", "Carriage"])
    cities[2].update(tick=7310, elapsed_seconds=7310 / 60)

    def request(i):
        history = model.new_history()
        return frame(cities[i], history), history, public_search_rng(457, i)

    params = dict(temperature=0.8, compact=True)
    rng = torch.get_rng_state()
    requests = [request(i) for i in range(len(cities))]
    with search_workers(model, config, len(cities)) as pool:
        assert pool is not None
        results = list(search_batch(model, requests, config, pool, **params))
    for i, result in enumerate(results):
        root, history, stream = request(i)
        expected = search_control(
            model, root, history, stream, replace(config, workers=1), **params
        )
        np.testing.assert_array_equal(result.actions, expected.actions)
        np.testing.assert_array_equal(result.tree.q, expected.tree.q)
        np.testing.assert_array_equal(result.tree.policy, expected.tree.policy)
        np.testing.assert_array_equal(result.tree.visits, expected.tree.visits)
        assert result.tree.selected == expected.tree.selected
        assert result.simulated_ticks == expected.simulated_ticks
        assert result.decisions == expected.decisions
        saved, owner, _ = requests[i]
        assert saved.legal.keys() == root.legal.keys()
        assert owner.pending is not None and owner.pending.hidden is not None
        np.testing.assert_array_equal(owner.pending.hidden, history.pending.hidden)
    assert torch.equal(torch.get_rng_state(), rng)
