"""On-disk accelerated episode formats consumed by replay and run readers."""

from types import SimpleNamespace

import pytest
from minimetro_agent.artifacts.store import RunStore, read_jsonl
from minimetro_agent.contracts import RULES_VERSION, SCHEMA_VERSION, Decision, plan
from minimetro_agent.runtime import collection


@pytest.mark.parametrize("batched", [False, True], ids=["individual", "batch"])
def test_episode_records_preserve_each_collectors_observation_and_timing(
    tmp_path, monkeypatch, batched
):
    before = {"rules_version": RULES_VERSION, "tick": 3, "score": 2}
    retained = {**before, "retained": True}
    after = {"tick": 4, "score": 5, "terminal": True}
    outcome = {"accepted": True, "applied": 1}
    decision = Decision(plan(), training={"observation": retained})

    class Engine:
        def reset(self, seeds):
            return [before]

        def observe(self):
            return [before]

        def step(self, plans, ticks):
            assert ticks == [1]
            return {"observations": [after], "outcomes": [outcome]}

        def close(self):
            pass

    policy = SimpleNamespace(reset=lambda: None, act=lambda *a, **kw: decision)
    monkeypatch.setattr(collection, "time", SimpleNamespace(perf_counter=lambda: 10.0))
    store = RunStore(tmp_path)
    path = tmp_path / "episodes" / "000007.jsonl"
    callbacks = []

    def on_decision(observation, choice, last_plan):
        callbacks.append((observation, choice, last_plan, [r["type"] for r in read_jsonl(path)]))

    settings = dict(decision_ticks=1, max_ticks=1, store=store)
    if batched:
        results, traces, _ = collection.play_batch(
            [policy], seeds=[42], episodes=[7], callbacks=[on_decision], engine=Engine(), **settings
        )
        metrics, trace = results[0], traces[0]
    else:
        metrics, trace = collection.play_episode(
            policy,
            seed=42,
            episode=7,
            on_decision=on_decision,
            engine_factory=lambda _: Engine(),
            **settings,
        )

    header, recorded, result = read_jsonl(path)
    assert callbacks == [(before, decision, plan(), ["episode"])]
    assert header == {
        "type": "episode",
        "schema_version": SCHEMA_VERSION,
        "rules_version": RULES_VERSION,
        "seed": 42,
        "map": "London",
        "mode": "Normal",
    }
    expected = {
        "type": "decision",
        "tick": 3,
        "plan": decision.plan,
        "observation": retained if batched else before,
        "diagnostics": {},
        "outcomes": outcome,
        "executed_ticks": 1,
        "reward_segments": [{"offset_ticks": 0, "reward": 3.0}],
        "behavior": None,
    }
    if batched:
        expected["decision_ms"] = 0.0
    assert recorded == expected
    assert trace[0]["observation"] == expected["observation"]
    assert result == {"type": "result", **metrics}
    assert read_jsonl(tmp_path / "metrics.jsonl") == [metrics]
    assert ("collection_timing" in metrics) == batched
    assert metrics["decisions"] == 1 and metrics["score"] == 5


def test_compact_records_keep_replay_and_full_behavior_is_opt_in():
    import torch
    from minimetro_agent.runtime.episode_records import decision_record

    behavior = {"catalog": [{"type": "wait"}], "action_index": 0, "log_probability": 0,
                "value": 1.5, "exploration": 0.0, "context": [], "hidden": torch.zeros(1, 8)}
    decision = Decision(plan(), {"grammar_version": 1, "catalog_hash": "hash"}, behavior)
    args = dict(tick=10, observation={"tick": 10}, outcomes={"accepted": True},
                executed_ticks=60, reward_segments=[{"offset_ticks": 0, "reward": 2}])
    compact = decision_record(decision, **args)
    full = decision_record(decision, **args, include_behavior=True)
    assert compact["behavior"] is None
    assert full["behavior"]["catalog"] == behavior["catalog"]
    assert compact == {**full, "behavior": None}
    assert decision.training == behavior
