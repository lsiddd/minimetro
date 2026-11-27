import gc
from copy import deepcopy

import pytest
import torch
from minimetro_agent.features.graph import encode_objects
from minimetro_agent.features.plan_features import reference_plan_features
from minimetro_agent.features.prepared import PreparedFeatures, freeze
from minimetro_agent.policy.loading import ModelConfig, build_model


def test_mutable_input_bypasses_cache_and_immutable_input_owns_its_snapshot():
    source = {"stations": [{"id": 1, "x": 0, "y": 0, "queue": []}]}
    frozen = freeze(source)
    cache = PreparedFeatures()
    assert cache.get("graph", (frozen,), lambda: encode_objects(frozen)) == encode_objects(source)
    source["stations"][0]["x"] = 30
    assert frozen["stations"][0]["x"] == 0
    with pytest.raises(TypeError):
        frozen["stations"][0]["x"] = 90
    assert cache.get("graph", (source,), lambda: encode_objects(source)) != encode_objects(frozen)
    copied = deepcopy(frozen)
    copied["stations"][0]["x"] = 90
    assert frozen["stations"][0]["x"] == 0


def test_cache_enforces_total_byte_budget_and_rejects_autograd():
    cache = PreparedFeatures(max_bytes=2048, max_entries=100)
    for index in range(30):
        cache.get("test", (freeze({"id": index}),), lambda: torch.zeros(128))
        assert cache.bytes <= 2048
    assert len(cache.entries) < 30
    with pytest.raises(ValueError, match="autograd"):
        cache.get("bad", (freeze({}),), lambda: torch.ones(1, requires_grad=True) * 2)


def test_immutable_catalog_is_measured_once_and_bounded_on_transfer(monkeypatch):
    from minimetro_agent.features import prepared

    catalog = freeze([{"type": "wait"}] * 10)
    original_size = prepared.byte_size
    measured = []

    def counted(value, seen=None):
        if value is catalog:
            measured.append(value)
        return original_size(value, seen)

    monkeypatch.setattr(prepared, "byte_size", counted)
    source = PreparedFeatures()
    source.get("first", (catalog,), lambda: [1, 2])
    source.get("second", (catalog,), lambda: [3, 4])
    assert len(measured) == 1

    def unexpected(*args):
        pytest.fail("transferring a measured entry must reuse its byte count")

    monkeypatch.setattr(prepared, "byte_size", unexpected)
    target = PreparedFeatures(max_bytes=source.bytes - 1)
    target.transfer_from(source)
    assert target.get("second", (catalog,), unexpected) == [3, 4]
    assert len(target.entries) == 1 and target.bytes < source.bytes

def test_offscreen_station_is_a_gap_in_observation_and_plan_edges():
    visible = {"stations": [{"id": i, "x": i * 10, "y": 0} for i in (1, 2)],
               "lines": [{"index": 0, "stops": [1, 99, 2], "closed": False}]}
    _, identities, edges = encode_objects(visible)
    assert not any(features[2] for _, _, features in edges)
    model = build_model(ModelConfig(width=8, graph_layers=0))
    candidates = [{"type": "plan", "family": "extend", "actions": [
        {"type": "set_line", "line": 0, "stops": [1, 99, 2], "closed": False}]}]
    for prepare in (reference_plan_features, model._plan_features):
        features = prepare(visible, candidates, identities)
        assert features["segment_starts"].numel() == 0
        gc.collect()
        assert features["descriptors"].shape == (1, 36)


def test_fifo_and_unordered_overflow_are_distinct_public_inputs():
    first = {"stations": [{"id": 1, "x": 0, "y": 0, "queue_visible_count": 1,
                           "queue": ["Circle", "Square", "Triangle"]}]}
    same = deepcopy(first)
    same["stations"][0]["queue"][1:] = ["Triangle", "Square"]
    assert encode_objects(first) == encode_objects(same)
    different = deepcopy(first)
    different["stations"][0]["queue"] = ["Square", "Circle", "Triangle"]
    assert encode_objects(first) != encode_objects(different)
