import pytest
import torch
from ablate_london_attention import neutralize_attention
from minimetro_agent.engine.native import native_module
from minimetro_agent.learning.london_search_pool import search_workers
from minimetro_agent.policy.london_attention import frame
from minimetro_agent.policy.london_controls import LondonControlAttention
from minimetro_agent.policy.london_search import SearchConfig


def test_ablation_is_temporary_and_does_not_change_checkpoint_weights():
    model = LondonControlAttention(16, 4, 1).eval()
    batch = native_module().SimBatch([830001], 1, "London")
    try:
        f = frame(batch.observe_objects(controls=True)[0], model.new_history())
    finally:
        batch.close()
    with torch.no_grad():
        before = model.encode([f])[0]
        with pytest.raises(RuntimeError, match="interrupt"), neutralize_attention(model):
            with search_workers(model, SearchConfig(workers=4), 2) as pool:
                assert pool is None
            assert not torch.equal(before, model.encode([f])[0])
            raise RuntimeError("interrupt")
        assert torch.equal(before, model.encode([f])[0])
