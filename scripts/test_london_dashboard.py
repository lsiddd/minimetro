import json
import os
from http.client import HTTPConnection
from threading import Thread

import london_dashboard as dashboard
import pytest


def write(path, **data):
    path.write_text(json.dumps(data), encoding="utf-8")


def test_dashboard_waits_for_run_and_caches_only_current_summaries(tmp_path, monkeypatch):
    run = tmp_path / "training"
    monitor = dashboard.Dashboard(run)
    empty = monitor.status()
    assert not empty["running"] and empty["error"] is None
    assert empty["protocol"] == empty["live"] == {}
    assert empty["history"] == empty["updates"] == empty["validation"] == empty["checkpoints"] == []

    run.mkdir()
    write(run / "protocol.json", config={"games": 64})
    write(run / "live.json", pid=os.getpid(), status="running")
    write(run / "update-10000.json", training_episodes=[{"seed": 45}], train_mean=123)
    write(run / "update-9999.json", losses=[1, 2])
    write(run / "dev-10000.json", mean=99, episodes=[{}])
    write(run / "dev-0000.json", mean=42, moves=6, weekly_choices={"line": 4})
    write(run / "dev-other.json", mean=18)
    (run / "training.pt").write_bytes(b"weights")
    (run / "best.pt").symlink_to(run / "training.pt")
    first = monitor.status()
    assert first["protocol"] == {"config": {"games": 64}}
    assert first["running"] and first["error"] is None
    assert first["updates"] == [
        {"update": 9999, "losses": [1, 2]},
        {"update": 10000, "train_mean": 123},
    ]
    assert first["validation"] == [
        {"update": 0, "mean": 42, "moves": 6},
        {"update": 10000, "mean": 99},
    ]
    assert first["checkpoints"] == [
        {"name": "training.pt", "mtime": (run / "training.pt").stat().st_mtime, "size": 7}
    ]
    reads = []
    original = dashboard._read

    def track(path):
        reads.append(path.name)
        return original(path)

    monkeypatch.setattr(dashboard, "_read", track)
    monitor.status()
    assert not reads
    write(run / "new", mean=77)
    (run / "new").replace(run / "dev-0000.json")
    (run / "update-9999.json").unlink()
    refreshed = monitor.status()
    assert reads == ["dev-0000.json"]
    assert refreshed["validation"][0] == {"update": 0, "mean": 77}
    assert refreshed["updates"] == first["updates"][1:]


def test_history_discards_partial_rows_and_refreshes_after_append(tmp_path):
    history = tmp_path / "history.jsonl"
    history.write_text("".join(json.dumps({"time": t}) + "\n" for t in range(1442)) + '{"time":')
    monitor = dashboard.Dashboard(tmp_path)
    rows = monitor.status()["history"]
    assert len(rows) == 1440 and rows[0] == {"time": 2} and rows[-1] == {"time": 1441}
    with history.open("a") as stream:
        stream.write("1442}\n")
    assert monitor.status()["history"][-1] == {"time": 1442}


@pytest.mark.parametrize("status", ["completed", "paused", "stopped", "failed"])
def test_terminal_state_overrides_a_live_pid(tmp_path, status):
    write(tmp_path / "live.json", status=status, pid=os.getpid(), error="failed\nat update 8")
    result = dashboard.Dashboard(tmp_path).status()
    assert result["running"] is False
    assert result["error"] == ("failed at update 8" if status == "failed" else None)


def test_disappeared_training_process_reports_an_error(tmp_path, monkeypatch):
    def missing(pid, signal):
        assert (pid, signal) == (123, 0)
        raise ProcessLookupError

    monkeypatch.setattr(os, "kill", missing)
    write(tmp_path / "live.json", status="running", pid=123)
    result = dashboard.Dashboard(tmp_path).status()
    assert not result["running"] and result["error"]


def test_server_exposes_only_page_and_strict_status_on_loopback(tmp_path, monkeypatch):
    page = tmp_path / "panel.html"
    page.write_bytes(b"<title>London</title>")
    monkeypatch.setattr(dashboard, "PAGE", page)
    (tmp_path / "live.json").write_text('{"loss":NaN,"lr":1e999,"eta":Infinity}')
    (tmp_path / "last.pt").write_bytes(b"private")
    with dashboard.create_server(tmp_path, 0) as server:
        assert server.server_address[0] == "127.0.0.1"
        thread = Thread(target=server.serve_forever, args=(0.01,))
        thread.start()

        def request(path, method="GET", **headers):
            client = HTTPConnection(*server.server_address, timeout=3)
            try:
                client.request(method, path, headers=headers)
                response = client.getresponse()
                assert response.getheader("Access-Control-Allow-Origin") is None
                return response.status, response.read()
            finally:
                client.close()

        try:
            assert request("/") == (200, page.read_bytes())
            code, body = request("/api/status")
            assert code == 200
            assert json.loads(body)["live"] == {"loss": None, "lr": None, "eta": None}
            for path in ("/last.pt", "/../live.json", "/panel.html", "/api/status/../last.pt"):
                assert request(path)[0] == 404
            assert request("/api/status", "POST")[0] == 501
            assert request("/api/status", Host="external.example")[0] == 403
        finally:
            server.shutdown()
            thread.join(timeout=3)


def test_validation_keeps_paired_scores_but_omits_per_city_payload(tmp_path):
    write(
        tmp_path / "dev-0005.json",
        mean=21,
        greedy_mean=8,
        sampled_mean=12,
        search_mean=21,
        paired={"greedy": dict(episodes=[{}])},
    )
    row = dashboard.Dashboard(tmp_path).status()["validation"][0]
    assert row == dict(update=5, mean=21, greedy_mean=8, sampled_mean=12, search_mean=21)
