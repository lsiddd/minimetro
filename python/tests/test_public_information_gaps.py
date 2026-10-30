"""Public-information witnesses; xfails document current encoder omissions.

The engine witness must continue to pass after learning-side memory fixes.
Non-strict xfails state desired information-preservation properties without
blocking the suite while the current architecture is being corrected.
"""
from copy import deepcopy
from itertools import combinations
import math

import pytest

from minimetro_agent.contracts import plan
from minimetro_agent.native import NativeBatch, native_module
from minimetro_agent.transport_features import transition_context
from minimetro_agent.transport_model import TransportPolicyValue


@pytest.fixture(scope="module")
def pending_transfer_witness():
    try:
        native_module()
    except RuntimeError as error:
        pytest.skip(str(error))
    with NativeBatch([57001]) as engine:
        visible = engine.observe()[0]
        stations = visible["stations"]
        first, second = max(combinations(stations, 2),
                            key=lambda pair: math.hypot(pair[0]["x"] - pair[1]["x"],
                                                        pair[0]["y"] - pair[1]["y"]))
        other = next(row for row in stations if row["id"] not in (first["id"], second["id"]))
        route = [first["id"], second["id"], other["id"]]
        setup = plan([{"type": "set_line", "line": 0, "stops": route, "closed": False},
                      {"type": "set_line", "line": 1, "stops": route[:2], "closed": False}])
        initial = engine.step([setup], 120)
        assert initial["outcomes"][0]["accepted"]
        before = initial["observations"][0]
        trains = {row["line"]: row["id"] for row in before["trains"]}
        checkpoint = engine.checkpoint()
        command_a = plan([{"type": "move_train", "train": trains[0], "line": 1}])
        command_b = plan([{"type": "move_train", "train": trains[1], "line": 0}])
        branch_a = engine.step([command_a], 60)
        future_a = engine.step([plan()], 1800)
        engine.restore(checkpoint)
        branch_b = engine.step([command_b], 60)
        future_b = engine.step([plan()], 1800)
        return {"before": before, "a": command_a, "b": command_b,
                "after_a": branch_a, "after_b": branch_b,
                "future_a": future_a, "future_b": future_b}


def test_distinct_known_transfers_have_equal_public_frames_but_different_futures(pending_transfer_witness):
    witness = pending_transfer_witness
    assert witness["a"] != witness["b"]
    assert witness["after_a"]["outcomes"][0]["accepted"]
    assert witness["after_b"]["outcomes"][0]["accepted"]
    assert witness["after_a"]["executed_ticks"] == witness["after_b"]["executed_ticks"] == [60]
    assert witness["after_a"]["observations"] == witness["after_b"]["observations"]
    assert witness["future_a"]["observations"] != witness["future_b"]["observations"]


@pytest.mark.xfail(strict=False, reason="The current context projection records action types but loses operands; a policy may separately retain full action memory.")
def test_context_projection_preserves_which_known_transfer_was_requested(pending_transfer_witness):
    witness = pending_transfer_witness
    contexts = [transition_context(witness["before"], witness[name],
                                   witness["after_" + name]["observations"][0],
                                   witness["after_" + name]["outcomes"][0], 60)
                for name in ("a", "b")]
    assert contexts[0] != contexts[1]


@pytest.mark.xfail(strict=False, reason="Architecture v4 pools visible passenger destinations and discards their known FIFO order.")
def test_graph_encoder_preserves_visible_fifo_head_when_multisets_match():
    observation = {"stations": [{"id": 1, "x": 0., "y": 0., "shape": "Circle",
                                  "queue": ["Triangle", "Square"], "pressure": 0., "interchange": False}],
                   "lines": [], "trains": [], "stock": {}}
    other = deepcopy(observation)
    other["stations"][0]["queue"] = ["Square", "Triangle"]
    assert observation["stations"][0]["queue"] != other["stations"][0]["queue"]
    assert TransportPolicyValue._graph_features(observation) != TransportPolicyValue._graph_features(other)
