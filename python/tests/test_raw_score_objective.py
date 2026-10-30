"""From-scratch runs can optimize delivered passengers without strategy shaping."""
import pytest

from minimetro_agent import model as models
from minimetro_agent.model import ModelConfig, build_model, model_payload


def test_raw_score_mode_never_consults_service_potential(monkeypatch):
    def forbidden(_observation):
        raise AssertionError("raw score training consulted strategy shaping")

    monkeypatch.setattr(models, "action_context", forbidden)
    model = build_model(ModelConfig(width=8, graph_layers=0, architecture_version=4,
                                    shaping_coefficient=0.0))
    assert model.potential({"terminal": False}) == 0.0
    restored = build_model(ModelConfig.from_checkpoint(model_payload(model)["model_config"]))
    assert restored.config.shaping_coefficient == 0.0
    assert restored.potential({"terminal": False}) == 0.0


def test_old_checkpoint_preserves_original_shaping_default():
    assert ModelConfig.from_checkpoint({"width": 8, "architecture_version": 4}).shaping_coefficient == 1.0


@pytest.mark.parametrize("coefficient", [-1, float("nan"), float("inf")])
def test_model_rejects_invalid_shaping_coefficient(coefficient):
    with pytest.raises(ValueError, match="shaping coefficient"):
        ModelConfig(shaping_coefficient=coefficient)
