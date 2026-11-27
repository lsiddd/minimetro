"""Launcher lifecycle checks with fake processes: no browser, server or training."""
from __future__ import annotations

import signal
from dataclasses import asdict
from pathlib import Path

import pytest


class FakeDashboard:
    url = "http://127.0.0.1:19847"

    def __init__(self):
        self.closed = 0

    def close(self):
        self.closed += 1


def config():
    from minimetro_agent.runtime.training import TrainConfig
    return TrainConfig(episodes=1,  workers=1, validation_every=0)


def test_stop_signals_first_requests_stop_second_interrupts_and_restores_handlers():
    from minimetro_agent.runtime.session import StopSignals
    previous = {kind: signal.getsignal(kind) for kind in (signal.SIGINT, signal.SIGTERM)}
    with StopSignals() as stop:
        assert not stop.event.is_set()
        stop.request_stop(signal.SIGINT, None)
        assert stop.event.is_set()
        with pytest.raises(KeyboardInterrupt):
            stop.request_stop(signal.SIGINT, None)
    for kind, handler in previous.items():
        assert signal.getsignal(kind) == handler


def test_launch_prints_ready_url_before_browser_and_always_closes_owned_dashboard(tmp_path, capsys):
    from minimetro_agent.runtime.session import launch
    dashboard = FakeDashboard()
    sequence = []
    run = tmp_path / "run"

    def factory(runs_dir, log_path, *, port):
        sequence.append("ready")
        assert Path(runs_dir) == run.parent
        assert Path(log_path).parent == run
        assert port == 19847
        return dashboard

    def browser(url):
        sequence.append("browser")
        assert url == dashboard.url
        assert dashboard.url in capsys.readouterr().out
        return True

    def trainer(value, *, directory, resume, stop_event):
        sequence.append("trainer")
        assert Path(directory) == run.resolve()
        assert resume is None
        assert not stop_event.is_set()
        return Path(directory)

    result = launch(config(), directory=run, port=19847, trainer=trainer,
                    dashboard_factory=factory, browser_opener=browser)
    assert result == run.resolve()
    assert sequence == ["ready", "browser", "trainer"]
    assert dashboard.closed == 1


@pytest.mark.parametrize("failure", [RuntimeError("training failed"), KeyboardInterrupt()])
def test_launch_closes_its_dashboard_after_training_failure(tmp_path, failure):
    from minimetro_agent.runtime.session import launch
    dashboard = FakeDashboard()

    def trainer(*args, **kwargs):
        raise failure

    with pytest.raises(type(failure)):
        launch(config(), directory=tmp_path / "run", trainer=trainer,
               dashboard_factory=lambda *args, **kwargs: dashboard, open_browser=False)
    assert dashboard.closed == 1


def test_failed_dashboard_start_does_not_open_browser_or_start_training(tmp_path):
    from minimetro_agent.runtime.session import launch
    called = []

    def factory(*args, **kwargs):
        raise RuntimeError("health check failed")

    with pytest.raises(RuntimeError, match="health check failed"):
        launch(config(), directory=tmp_path / "run", dashboard_factory=factory,
               browser_opener=lambda *args: called.append("browser"),
               trainer=lambda *args, **kwargs: called.append("trainer"))
    assert not called


def test_no_browser_option_still_runs_training_and_closes_dashboard(tmp_path):
    from minimetro_agent.runtime.session import launch
    dashboard = FakeDashboard()
    result = launch(config(), directory=tmp_path / "run", open_browser=False,
                    dashboard_factory=lambda *args, **kwargs: dashboard,
                    browser_opener=lambda *args: pytest.fail("browser must remain unopened"),
                    trainer=lambda *args, **kwargs: Path(kwargs["directory"]))
    assert result == (tmp_path / "run").resolve()
    assert dashboard.closed == 1


@pytest.mark.parametrize(
    ("settings", "description"),
    [
        ({"training_tick_budget": 75, "wall_seconds": 9}, "75 ticks simulados ou 9 s de treino acumulado"),
        ({"forever": True, "wall_seconds": 9}, "9 s de treino acumulado"),
    ],
)
def test_launcher_reports_the_configured_stopping_limits(tmp_path, capsys, settings, description):
    from dataclasses import replace

    from minimetro_agent.runtime.session import launch

    launch(
        replace(config(), **settings), directory=tmp_path, open_browser=False,
        dashboard_factory=lambda *args, **kwargs: FakeDashboard(),
        trainer=lambda *args, **kwargs: tmp_path,
    )
    assert f"Treinamento até {description}." in capsys.readouterr().out


def test_resume_resolves_checkpoint_settings_before_cli_defaults(tmp_path):
    from minimetro_agent.cli import resolve_training_config
    from minimetro_agent.runtime.training import TrainConfig
    run = tmp_path / "run"
    run.mkdir()
    original = TrainConfig(seed=517, workers=3, width=32,
                           decision_ticks=90, episodes=12, validation_every=0)
    from minimetro_agent.artifacts.checkpoints import CheckpointStore
    CheckpointStore(run).commit({"schema_version": 2, "train_config": asdict(original), "completed_episodes": 6})
    resolved = resolve_training_config({}, resume=run, continuous_default=True)
    for field in ("seed", "workers", "width", "decision_ticks", "validation_every",
                  "lazy_inference"):
        assert getattr(resolved, field) == getattr(original, field)


def test_resume_requires_a_committed_checkpoint(tmp_path):
    from minimetro_agent.cli import resolve_training_config
    (tmp_path / "checkpoint.pt").touch()
    with pytest.raises(FileNotFoundError, match="commit.json"):
        resolve_training_config({}, resume=tmp_path)


def test_continuous_start_and_explicit_finite_episode_count_are_distinct():
    from minimetro_agent.cli import resolve_training_config
    continuous = resolve_training_config({}, continuous_default=True)
    finite = resolve_training_config({"episodes": 3}, continuous_default=True)
    assert continuous.forever is True
    assert finite.forever is False
    assert finite.episodes == 3


def test_hybrid_monitoring_budget_and_explicit_validation_overrides():
    from minimetro_agent.cli import resolve_training_config
    default = resolve_training_config({})
    assert default.validation_every == 128
    assert default.validation_episodes == 8
    assert default.validation_mode == "deterministic"
    explicit = resolve_training_config({"validation_every": 32,
                                        "validation_episodes": 32,
                                        "validation_mode": "both"})
    assert explicit.validation_every == 32
    assert explicit.validation_episodes == 32
    assert explicit.validation_mode == "both"


def test_dashboard_health_readiness_and_close_own_only_the_started_process(tmp_path, monkeypatch):
    from minimetro_agent.runtime import session
    processes = []

    class Process:
        def __init__(self, command, **kwargs):
            self.command, self.kwargs = command, kwargs
            self.returncode = None
            self.terminations = 0
            processes.append(self)

        def poll(self):
            return self.returncode

        def terminate(self):
            self.terminations += 1
            self.returncode = 0

        def wait(self, timeout):
            return self.returncode

    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self):
            return b"ok"

    monkeypatch.setattr(session.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(session, "free_port", lambda requested: 19847)
    monkeypatch.setattr(session.subprocess, "Popen", Process)
    monkeypatch.setattr(session.urllib.request, "urlopen", lambda *args, **kwargs: Response())
    dashboard = session.start_dashboard(tmp_path, tmp_path / "dashboard.log", startup_timeout=1)
    assert dashboard.url == "http://127.0.0.1:19847"
    assert processes[0].kwargs["start_new_session"] is True
    assert "--server.address=127.0.0.1" in processes[0].command
    assert not dashboard.log.closed
    dashboard.close()
    dashboard.close()
    assert processes[0].terminations == 1
    assert dashboard.log.closed


def test_dashboard_health_timeout_reaps_child_and_closes_log(tmp_path, monkeypatch):
    from minimetro_agent.runtime import session
    processes = []

    class Process:
        def __init__(self, *args, **kwargs):
            self.log = kwargs["stdout"]
            self.returncode = None
            self.terminations = 0
            processes.append(self)

        def poll(self):
            return self.returncode

        def terminate(self):
            self.terminations += 1
            self.returncode = 0

        def wait(self, timeout):
            return self.returncode

    monkeypatch.setattr(session.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(session, "free_port", lambda requested: 19847)
    monkeypatch.setattr(session.subprocess, "Popen", Process)
    with pytest.raises(RuntimeError, match="did not become ready"):
        session.start_dashboard(tmp_path, tmp_path / "dashboard.log", startup_timeout=0)
    assert processes[0].terminations == 1
    assert processes[0].log.closed


def test_launcher_rejects_existing_run_before_starting_any_process(tmp_path):
    from minimetro_agent.runtime.session import launch
    run = tmp_path / "run"
    run.mkdir()
    manifest = run / "manifest.json"
    original = b'{"status":"completed","run_id":"original"}'
    manifest.write_bytes(original)
    with pytest.raises(ValueError, match="already exists"):
        launch(config(), directory=run,
               dashboard_factory=lambda *args, **kwargs: pytest.fail("must not launch dashboard"),
               trainer=lambda *args, **kwargs: pytest.fail("must not overwrite run"))
    assert manifest.read_bytes() == original


def test_browser_unavailable_leaves_url_and_continues_training(tmp_path, capsys):
    from minimetro_agent.runtime.session import launch
    dashboard = FakeDashboard()
    result = launch(config(), directory=tmp_path / "run",
                    dashboard_factory=lambda *args, **kwargs: dashboard,
                    browser_opener=lambda *args: False,
                    trainer=lambda *args, **kwargs: Path(kwargs["directory"]))
    assert result == (tmp_path / "run").resolve()
    assert dashboard.url in capsys.readouterr().out
    assert dashboard.closed == 1


def test_launcher_can_resume_if_checkpoint_alias_publication_was_interrupted(tmp_path):
    from minimetro_agent.artifacts.checkpoints import CheckpointStore
    from minimetro_agent.runtime.session import launch

    CheckpointStore(tmp_path).commit({"schema_version": 2, "completed_episodes": 0})
    (tmp_path / "checkpoint.pt").unlink()
    dashboard = FakeDashboard()
    assert launch(
        config(), resume=tmp_path, open_browser=False,
        dashboard_factory=lambda *args, **kwargs: dashboard,
        trainer=lambda *args, **kwargs: kwargs["resume"],
    ) == tmp_path
    assert dashboard.closed == 1
