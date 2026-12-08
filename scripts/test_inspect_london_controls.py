import gzip
import json

import pytest
from inspect_london_controls import inspect


def test_choices_use_the_current_menu_and_only_acknowledged_edits_count(tmp_path, monkeypatch):
    file = tmp_path / "2.json.gz"
    steps = [
        dict(
            plan=dict(actions=[dict(type="choose_upgrade", index=1)]),
            accepted=True,
            tick=100,
            score=0,
        ),
        dict(
            plan=dict(actions=[dict(type="set_line", line=1, stops=[2, 3, 4], closed=False)]),
            accepted=True,
            tick=200,
            score=1,
        ),
        dict(
            plan=dict(actions=[dict(type="install_interchange", station=3)]),
            accepted=False,
            tick=250,
            score=1,
        ),
    ]
    file.write_bytes(gzip.compress(json.dumps(dict(seed=2, interval=100, steps=steps)).encode()))
    frames = [
        [
            dict(
                tick=0,
                score=0,
                terminal=False,
                rules_version=6,
                upgrade_offers=["Carriage", "Tunnels"],
                stock={"tunnels": 3},
            ),
            None,
        ]
    ]
    for i, (s, free) in enumerate(zip(steps, [5, 4, 4])):
        frames.append(
            [
                dict(
                    tick=s["tick"],
                    score=s["score"],
                    terminal=i == 2,
                    upgrade_offers=[],
                    stock={"tunnels": free},
                ),
                dict(accepted=s["accepted"]),
            ]
        )

    def output(*args, **kw):
        return ("\n".join(json.dumps(row) for row in frames) + "\n").encode()

    monkeypatch.setattr("inspect_london_controls.subprocess.check_output", output)
    v = inspect(file, "runner")
    assert v["weekly_choices"] == {"tunnels": 1}
    assert v["accepted"] == {"choose_upgrade": 1, "set_line": 1}
    assert v["set_line_without_train"] == {3: 1} and not v["set_line_with_train"]
    assert v["first_observed_tunnel_allocation"] == {"tick": 200, "granted": 5, "available": 4}
    frames[-1][0]["score"] = 2
    with pytest.raises(ValueError, match="diverged"):
        inspect(file, "runner")
