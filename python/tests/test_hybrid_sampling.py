"""Fresh auxiliary targets must represent the complete collection batch."""
from types import SimpleNamespace

import torch

from minimetro_agent.contracts import Decision
from minimetro_agent.hybrid import fresh_auxiliary_loss
from minimetro_agent.training import TrainConfig


def test_fresh_auxiliary_budget_is_applied_after_sampling_all_episodes(monkeypatch):
    traces = []
    for episode in range(8):
        trace = []
        for index in range(8):
            trace.append({"observation": {"tick": index * 60, "episode": episode, "score": index},
                          "next_observation": {"tick": (index + 1) * 60, "score": index + 1,
                                               "terminal": index == 7},
                          "reward": 1., "executed_ticks": 60,
                          "decision": Decision({}, training={"catalog": [{"type": "wait"}],
                                                               "action_index": 0, "context": [0.] * 32})})
        traces.append(trace)
    observed = []

    def auxiliary(observations, *_args, **_kwargs):
        observed.extend(observations)
        return {"value_quantiles": torch.zeros(len(observations), 16, requires_grad=True),
                "horizons": torch.zeros(len(observations), 6, requires_grad=True)}

    network = SimpleNamespace(return_scale=torch.tensor(10.), auxiliary=auxiliary)
    monkeypatch.setattr("minimetro_agent.hybrid.current_prefix_memories",
                        lambda model, requests: [torch.zeros(1, 2) for _ in requests])
    monkeypatch.setattr(torch, "randperm", lambda count: torch.arange(count - 1, -1, -1))
    loss = fresh_auxiliary_loss(network, traces, [{"terminal": True}] * 8,
                               TrainConfig(auxiliary_batch_size=4))
    assert len(observed) == 4
    assert {row["episode"] for row in observed} == {7}
    assert {row["tick"] for row in observed} == {240, 300, 360, 420}
    assert torch.isfinite(loss)
    loss.backward()
