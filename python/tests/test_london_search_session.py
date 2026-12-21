from contextlib import closing
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from minimetro_agent.engine.native import RULES_VERSION, native_module
from minimetro_agent.policy.loading import export_policy, load_policy
from minimetro_agent.policy.london_attention import frame, to_plan
from minimetro_agent.policy.london_control_actions import Control, control_ticks
from minimetro_agent.policy.london_controls import LondonControlAttention
from minimetro_agent.policy.london_search import SearchConfig, public_search_rng, search_control
from minimetro_agent.policy.london_session import LondonAttentionSession


def checkpoint(version=2):
    model = LondonControlAttention(16, 4, 1, legality=True, control_version=version)
    return dict(
        architecture="london_attention_v1",
        rules=RULES_VERSION,
        interval=25,
        iteration=1,
        config=model.config,
        model=model.state_dict(),
        evaluation_temperature=0.42,
        evaluation_rng=948,
    )


def test_export_preserves_public_search_and_legacy_checkpoints_default_to_actor(tmp_path):
    raw, standalone = tmp_path / "last.pt", tmp_path / "inference.pt"
    payload = checkpoint()
    torch.save(payload, raw)
    policy, _ = load_policy(raw)
    assert getattr(policy.model, "evaluation_search", None) is None

    config = SearchConfig(simulations=16, workers=2, seconds=28, scale=4.2, shaping=0.3)
    payload["evaluation_search"] = asdict(config)
    torch.save(payload, raw)
    export_policy(raw, standalone)
    for path in (raw, standalone):
        policy, saved = load_policy(path)
        assert saved["evaluation_policy"]["search"] == asdict(config)
        assert policy.model.evaluation_search == config
        assert policy.model.evaluation_rng == 948
        assert policy.temperature == 0.42
        assert policy.event_clock and policy.decision_ticks == 25


@pytest.mark.parametrize(
    "version,search",
    [(1, {}), (2, True), (2, {"unknown": 3}), (2, {"simulations": 12}), (2, {"seconds": 60})],
)
def test_invalid_desktop_search_never_silently_changes_policy(tmp_path, version, search):
    path = tmp_path / "bad.pt"
    torch.save(dict(checkpoint(version), evaluation_search=search), path)
    with pytest.raises(ValueError, match="search"):
        load_policy(path)


def initial():
    with closing(native_module().SimBatch([6_501_241], 1)) as batch:
        return batch.observe_objects(controls=True)[0]


def test_loaded_session_executes_the_same_public_search_as_direct_evaluation(tmp_path):
    torch.manual_seed(17)
    path = tmp_path / "last.pt"
    search = SearchConfig(simulations=16, workers=2)
    torch.save(dict(checkpoint(), evaluation_search=asdict(search)), path)
    session, _ = load_policy(path)
    obs = initial()
    history = session.model.new_history()
    expected = search_control(
        session.model,
        frame(obs, history),
        history,
        public_search_rng(948, 0),
        search,
        temperature=0.42,
    )
    decision = session.act(obs)
    assert decision.plan == to_plan(obs, expected.action)
    assert decision.diagnostics["advance_ticks"] == control_ticks(expected.action)
    assert decision.diagnostics["search_simulations"] == search.simulations
    assert session.search_step == 0 and not session.history.memory
    assert session.history.pending.hidden is not None


def test_search_rng_advances_only_on_acknowledged_choices_and_resets_per_episode(monkeypatch):
    model = LondonControlAttention(16, 4, 1, legality=True).eval()
    model.evaluation_search = SearchConfig(simulations=16)
    a, b = LondonAttentionSession(model), LondonAttentionSession(model)
    seen = []

    def search(actor, root, history, rng, config, *, temperature):
        assert config is model.evaluation_search and temperature == 1.0
        assert "seed" not in root.public
        seen.append((history is a.history, rng.random()))
        return SimpleNamespace(
            action=np.array([Control.ADVANCE, 0, 0, 0, 0, 2]),
            tree=SimpleNamespace(visits=np.array([16])),
        )

    monkeypatch.setattr("minimetro_agent.policy.london_session.search_control", search)
    obs = dict(initial(), seed=123)
    d = a.act(obs, deterministic=False)
    assert d.diagnostics["advance_ticks"] == 200
    a.confirm_previous(obs, d.plan, "discarded")
    retry = a.act(obs)
    a.confirm_previous(obs, retry.plan, "accepted")
    a.confirm_previous(obs, retry.plan, "accepted")
    assert a.search_step == 1
    _, next_a = LondonAttentionSession.act_batch([b, a], [obs, obs])
    a.observe_transition(obs, next_a, obs, {"accepted": False}, 0)
    assert a.search_step == 2 and b.search_step == 0
    a.reset()
    a.act(obs)
    first, second = [public_search_rng(model.evaluation_rng, i).random() for i in range(2)]
    assert seen == [(True, first), (True, first), (False, first), (True, second), (True, first)]
