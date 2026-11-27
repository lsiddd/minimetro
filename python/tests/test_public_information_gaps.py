"""Public-information witnesses and explicit summary-projection limitations."""
from copy import deepcopy

from minimetro_agent.features.history import transition_context
from minimetro_agent.policy.network import PlanPolicyValue


def test_distinct_known_transfers_have_equal_public_frames_but_different_futures(pending_transfer_witness):
    witness = pending_transfer_witness
    assert witness["a"] != witness["b"]
    assert witness["after_a"]["outcomes"][0]["accepted"]
    assert witness["after_b"]["outcomes"][0]["accepted"]
    assert witness["after_a"]["executed_ticks"] == witness["after_b"]["executed_ticks"] == [60]
    assert witness["after_a"]["observations"] == witness["after_b"]["observations"]
    assert witness["future_a"]["observations"] != witness["future_b"]["observations"]


def test_transition_summary_requires_separate_operand_memory(pending_transfer_witness):
    witness = pending_transfer_witness
    contexts = [transition_context(witness["before"], witness[name],
                                   witness["after_" + name]["observations"][0],
                                   witness["after_" + name]["outcomes"][0], 60)
                for name in ("a", "b")]
    # The fixed summary is intentionally compact; causal policy history stores
    # the complete previous candidate separately (see test_causal_action_memory).
    assert contexts[0] == contexts[1]
    assert witness["a"] != witness["b"]


def test_graph_encoder_preserves_visible_fifo_head_when_multisets_match():
    observation = {"stations": [{"id": 1, "x": 0., "y": 0., "shape": "Circle",
                                  "queue": ["Triangle", "Square"], "pressure": 0., "interchange": False}],
                   "lines": [], "trains": [], "stock": {}}
    other = deepcopy(observation)
    other["stations"][0]["queue"] = ["Square", "Triangle"]
    assert observation["stations"][0]["queue"] != other["stations"][0]["queue"]
    assert PlanPolicyValue._graph_features(observation) != PlanPolicyValue._graph_features(other)
