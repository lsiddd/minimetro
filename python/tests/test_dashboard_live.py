from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
from minimetro_agent import dashboard
from streamlit.testing.v1 import AppTest


@pytest.fixture(autouse=True)
def restore_main_module():
    # AppTest leaves its temporary script as __main__, which spawn would run in workers.
    main = sys.modules["__main__"]
    try:
        yield
    finally:
        sys.modules["__main__"] = main


def dashboard_app(directory):
    from minimetro_agent.dashboard import main
    main(directory)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def make_run(root, name="train-live", *, status="running", completed=42):
    directory = root / name
    write_json(directory / "manifest.json", {
        "run_id": name, "kind": "train", "status": status,
        "config": {"forever": True}, "environment": {},
    })
    write_json(directory / "progress.json", {
        "phase": "collecting", "completed_episodes": completed,
        "current_episodes": [completed, completed + 1],
        "updated_at": "2026-10-24T18:00:00+00:00", "forever": True,
    })
    (directory / "metrics.jsonl").write_text(json.dumps({
        "episode": completed - 1, "score": 12, "ticks": 600, "decision_ms_p95": 4,
    }) + "\n", encoding="utf-8")
    return directory


def make_episode(directory, number):
    path = directory / "episodes" / f"{number:06d}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "type": "decision", "tick": number * 60,
        "observation": {"stations": [], "lines": []},
        "plan": {"actions": [{"type": "wait"}]}, "diagnostics": {},
    }) + "\n", encoding="utf-8")
    return path


def app_for(root):
    return AppTest.from_function(dashboard_app, args=(str(root),), default_timeout=15).run()


def metrics(app):
    return {value.label: value.value for value in app.metric}


def test_continuous_progress_refreshes_without_rerun_loops_and_displays_stop_states(tmp_path, monkeypatch):
    intervals = []
    original_fragment = dashboard.st.fragment

    def capture_fragment(*, run_every):
        intervals.append(run_every)
        return original_fragment(run_every=run_every)

    monkeypatch.setattr(dashboard.st, "fragment", capture_fragment)
    directory = make_run(tmp_path)
    app = app_for(tmp_path)
    assert not app.exception
    assert metrics(app)["Episódios concluídos"] == "42"
    assert metrics(app)["Estado"] == "Em execução"
    assert any("Treino contínuo" in caption.value for caption in app.caption)
    assert any("43, 44" in caption.value for caption in app.caption)
    assert app.sidebar.toggle[0].value is True
    assert intervals[-1] == 2

    with (directory / "metrics.jsonl").open("a", encoding="utf-8") as file:
        file.write(json.dumps({"episode": 42, "score": 24, "ticks": 1200}) + "\n")
        file.write('{"episode":43')  # A partial live append must not crash refresh.
    write_json(directory / "progress.json", {
        "phase": "optimizing", "completed_episodes": 43, "current_episodes": [],
    })
    app.run()
    assert not app.exception
    assert metrics(app)["Episódios concluídos"] == "43"
    assert metrics(app)["Passageiros / episódio (recentes)"] == "18.0"
    assert metrics(app)["Ticks simulados (recentes)"] == "1,800"

    write_json(directory / "progress.json", {
        "phase": "stopping", "completed_episodes": 43, "stop_requested": True,
    })
    app.run()
    assert not app.exception
    assert metrics(app)["Estado"] == "Parando com segurança"
    manifest = json.loads((directory / "manifest.json").read_text())
    manifest.update(status="interrupted", graceful_stop=True)
    write_json(directory / "manifest.json", manifest)
    app.sidebar.toggle[0].set_value(False).run()
    assert not app.exception
    assert metrics(app)["Estado"] == "Interrompido com checkpoint"
    assert app.sidebar.toggle[0].value is False
    assert intervals[-1] is None


def test_run_selection_is_stable_when_new_runs_arrive_or_status_changes(tmp_path):
    first = make_run(tmp_path, "a-run")
    make_run(tmp_path, "z-run")
    app = app_for(tmp_path)
    app.sidebar.selectbox[0].select(str(first)).run()
    assert not app.exception
    assert app.sidebar.selectbox[0].value == str(first)
    make_run(tmp_path, "zz-new-run")
    manifest = json.loads((first / "manifest.json").read_text())
    manifest["status"] = "interrupted"
    write_json(first / "manifest.json", manifest)
    app.run()
    assert not app.exception
    assert app.sidebar.selectbox[0].value == str(first)
    assert metrics(app)["Estado"] == "Interrompido"


def test_decision_files_are_loaded_only_in_the_replay_view_and_retention_is_safe(tmp_path, monkeypatch):
    directory = make_run(tmp_path)
    oldest = make_episode(directory, 1)
    make_episode(directory, 2)
    reads = []
    original = dashboard.read_jsonl_tail

    def traced(path, **kwargs):
        reads.append(Path(path))
        return original(path, **kwargs)

    monkeypatch.setattr(dashboard, "read_jsonl_tail", traced)
    app = app_for(tmp_path)
    assert not app.exception
    assert not any(path.parent.name == "episodes" for path in reads)
    app.radio[0].set_value("Decisões e replay").run()
    assert not app.exception
    assert any(path.parent.name == "episodes" for path in reads)
    episode = next(value for value in app.selectbox if value.label == "Episódio")
    episode.select(str(oldest)).run()
    assert not app.exception
    oldest.unlink()
    newest = make_episode(directory, 3)
    app.run()
    assert not app.exception
    episode = next(value for value in app.selectbox if value.label == "Episódio")
    assert episode.value == str(newest)
    assert any("saiu da retenção" in value.value for value in app.info)


def test_empty_dashboard_can_discover_a_run_on_a_later_refresh(tmp_path):
    app = app_for(tmp_path)
    assert not app.exception
    assert any("Nenhuma run" in value.value for value in app.info)
    make_run(tmp_path, completed=3)
    app.run()
    assert not app.exception
    assert metrics(app)["Episódios concluídos"] == "3"


def test_launcher_run_hint_waits_for_the_manifest_and_applies_only_once(tmp_path):
    existing = make_run(tmp_path, "z-existing")
    app = AppTest.from_function(dashboard_app, args=(str(tmp_path),), default_timeout=15)
    app.query_params["run"] = "a-launched"
    app.run()
    assert not app.exception
    assert app.sidebar.selectbox[0].value == str(existing)
    launched = make_run(tmp_path, "a-launched", completed=2)
    app.run()
    assert not app.exception
    assert app.sidebar.selectbox[0].value == str(launched)
    assert metrics(app)["Episódios concluídos"] == "2"
    app.sidebar.selectbox[0].select(str(existing)).run()
    app.run()
    assert not app.exception
    assert app.sidebar.selectbox[0].value == str(existing)


def test_jsonl_tail_bounds_rows_and_bytes_and_ignores_partial_records(tmp_path):
    path = tmp_path / "metrics.jsonl"
    records = b"".join(json.dumps({"episode": episode}).encode() + b"\n" for episode in range(30))
    path.write_bytes(b"discarded-prefix" * 10000 + b"\n" + records + b'{"episode":999')
    rows, clipped = dashboard.read_jsonl_tail(path, limit=3, max_bytes=512)
    assert [row["episode"] for row in rows] == [27, 28, 29]
    assert clipped
    assert dashboard.completed_episodes({}, {}, rows) == 30
    assert dashboard.read_jsonl_tail(tmp_path / "absent.jsonl") == ([], False)
