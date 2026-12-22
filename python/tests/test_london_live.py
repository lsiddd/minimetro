import json
from collections import Counter
from types import SimpleNamespace

import pytest
from minimetro_agent.artifacts.london_live import LondonLive
from minimetro_agent.artifacts.london_resume import training_settings


def test_public_live_samples_separate_real_choices_from_simulations_and_pause(tmp_path):
    obs = dict(
        score=20,
        tick=2000,
        terminal=False,
        seed=739,
        stations=[
            dict(
                id=1,
                x=7,
                y=2,
                pressure=0.75,
                shape="Square",
                queue=["Circle"],
                queue_visible_count=3,
            )
        ],
        lines=[dict(index=1, stops=[1, 2], closed=False)],
        trains=[dict(x=1, y=5, line=1, passengers=[])],
    )
    stats = [SimpleNamespace(moves=3, refused=1)]
    counts = [Counter({14: 10})]
    searches = [Counter(simulations=320, full_roots=3)]

    def read():
        return json.loads((tmp_path / "live.json").read_text())

    with LondonLive(tmp_path) as live:
        live.begin(3, 20, 640, 12, False)
        live.observe([obs], counts, searches, [1], stats)
        sample = read()
        assert sample["decisions"] == 30 and sample["batch_decisions"] == 10
        assert sample["simulations"] == 960 and sample["batch_simulations"] == 320
        assert sample["pressure"] == 0.75 and sample["mean"] == 20
        assert sample["full_fraction"] == 0.3 and sample["simulations_per_root"] == 32
        city = sample["cities"][0]
        assert city["waiting"] == 3 and "seed" not in city and "passengers" not in city["trains"][0]
        counts[0][14] += 1
        live.observe([obs], counts, searches, [2], stats, final=True)
        live.optimizing(2, 4, 4, 0.45)
        assert read()["batch_loss"] == 0.45
        live.validating("sampled", 2)
        live.validation_progress([dict(score=8), None], [Counter({13: 24}), Counter({13: 10})])
        status = read()
        assert status["validation_completed"] == 1 and status["validation_decisions"] == 34
        assert status["decisions"] == 31 and status["simulations"] == 960
    assert read()["status"] == "completed"
    assert [
        json.loads(line)["decisions"]
        for line in (tmp_path / "history.jsonl").read_text().splitlines()
    ] == [30, 31]
    assert training_settings(SimpleNamespace(live=True, seed=1)) == {"seed": 1}


def test_interrupted_training_marks_its_live_status_without_swallowing_the_error(tmp_path):
    with pytest.raises(ValueError), LondonLive(tmp_path):
        raise ValueError("test failure")
    snapshot = json.loads((tmp_path / "live.json").read_text())
    assert snapshot["status"] == "failed" and snapshot["error"] == "test failure"
