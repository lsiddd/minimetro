from dataclasses import asdict

import pytest
import torch
from minimetro_agent.engine.native import RULES_VERSION
from minimetro_agent.policy.loading import export_policy, load_policy
from minimetro_agent.policy.london_controls import LondonControlAttention
from minimetro_agent.policy.london_search import SearchConfig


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
