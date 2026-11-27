"""From-scratch runs can optimize delivered passengers without strategy shaping."""

import pytest
from minimetro_agent.policy.loading import ModelConfig, build_model, model_payload


def test_raw_score_mode_has_zero_potential_independent_of_the_observation():
    model = build_model(
        ModelConfig(width=8, graph_layers=0, architecture_version=7, shaping_coefficient=0.0)
    )
    assert model.potential({"terminal": False, "score": 27}) == 0.0
    assert model.potential({"terminal": True, "score": 53}) == 0.0
    restored = build_model(ModelConfig.from_checkpoint(model_payload(model)["model_config"]))
    assert restored.config.shaping_coefficient == 0.0
    assert restored.potential({"terminal": False}) == 0.0


@pytest.mark.parametrize("coefficient", [-1, float("nan"), float("inf")])
def test_model_rejects_invalid_shaping_coefficient(coefficient):
    with pytest.raises(ValueError, match="raw rewards"):
        ModelConfig(shaping_coefficient=coefficient)
