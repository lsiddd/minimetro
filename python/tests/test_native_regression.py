"""Frozen native trajectories preserve every observation, reward and outcome."""
import gzip
import json
from pathlib import Path

import pytest

from minimetro_agent.contracts import plan
from minimetro_agent.engine.native import NativeBatch, native_module


with gzip.open(Path(__file__).parent / "fixtures/native-regression-v1.json.gz", "rt") as stream:
    FIXTURE = json.load(stream)


def legacy_observables(value):
    # Representation v2 adds explicitly public fields and a geometry-sensitive
    # revision. Every pre-existing game field is compared against the frozen v1 run.
    if isinstance(value, dict):
        return {key: legacy_observables(item) for key, item in value.items()
                if key not in {"schema_version", "revision", "queue_visible_count", "shinkansen", "shinkansens"}}
    return [legacy_observables(item) for item in value] if isinstance(value, list) else value


@pytest.mark.parametrize("episode", FIXTURE["episodes"], ids=lambda episode: str(episode["seed"]))
def test_native_matches_frozen_states_rewards_and_checkpoint_branches(episode):
    try:
        native_module()
    except RuntimeError as error:
        pytest.skip(str(error))
    with NativeBatch([episode["seed"]]) as engine:
        assert legacy_observables(engine.observe()) == legacy_observables([episode["initial"]])
        for index, row in enumerate(episode["records"]):
            if row.get("operation") == "checkpoint_branch":
                tokens = engine.checkpoint()
                assert legacy_observables(engine.step([plan()], row["ticks"])) == legacy_observables(row["expected_branch"]), index
                assert legacy_observables(engine.restore(tokens)) == legacy_observables(row["expected_restore"]), index
            else:
                assert legacy_observables(engine.step([row["plan"]], row["ticks"])) == legacy_observables(row["expected"]), index
