"""Frozen native trajectories preserve every observation, reward and outcome."""
import gzip
import json
from ctypes import c_float
from math import pi
from pathlib import Path

import pytest
from minimetro_agent.contracts import plan
from minimetro_agent.engine.native import NativeBatch, native_module

PI_F32 = c_float(pi).value


def canonical_reference_heading(record):
    # Older captures used both endpoints for the same westward heading.
    if "carriages" in record and record.get("angle") == -PI_F32:
        record["angle"] = PI_F32
    return record


with gzip.open(Path(__file__).parent / "fixtures/native-regression-rules-v2.json.gz", "rt") as stream:
    FIXTURE = json.load(stream, object_hook=canonical_reference_heading)


@pytest.mark.parametrize("episode", FIXTURE["episodes"], ids=lambda episode: str(episode["seed"]))
def test_native_matches_frozen_states_rewards_and_checkpoint_branches(episode):
    try:
        native_module()
    except RuntimeError as error:
        pytest.skip(str(error))
    with NativeBatch([episode["seed"]]) as engine:
        assert engine.observe() == [episode["initial"]]
        for index, row in enumerate(episode["records"]):
            if row.get("operation") == "checkpoint_branch":
                tokens = engine.checkpoint()
                assert engine.step([plan()], row["ticks"]) == row["expected_branch"], index
                assert engine.restore(tokens) == row["expected_restore"], index
            else:
                assert engine.step([row["plan"]], row["ticks"]) == row["expected"], index
