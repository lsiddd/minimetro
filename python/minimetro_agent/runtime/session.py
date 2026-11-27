"""Own the dashboard, browser and stop signals for one local training session."""

from __future__ import annotations

import datetime as dt
import importlib.util
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO


class StopSignals:
    """First signal finishes a batch; the second keeps the last durable save."""

    def __init__(self):
        self.event = threading.Event()
        self.previous = {}

    def request_stop(self, signum, frame):
        if self.event.is_set():
            raise KeyboardInterrupt
        self.event.set()
        print(
            "\nParada solicitada: finalizando o batch e salvando o checkpoint. "
            "Ctrl+C novamente interrompe imediatamente e conserva o último checkpoint.",
            flush=True,
        )

    def __enter__(self):
        if threading.current_thread() is threading.main_thread():
            for kind in (signal.SIGINT, signal.SIGTERM):
                self.previous[kind] = signal.signal(kind, self.request_stop)
        return self

    def __exit__(self, *args):
        for kind, handler in self.previous.items():
            signal.signal(kind, handler)


@dataclass
class DashboardProcess:
    process: subprocess.Popen
    log: TextIO
    url: str

    def close(self):
        try:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=3)
        finally:
            if self.process.poll() is None:
                self.process.kill()
                self.process.wait(timeout=3)
            self.log.close()


def free_port(first=8501):
    if not 1 <= first <= 65535:
        raise ValueError("dashboard port must be between 1 and 65535")
    for port in range(first, min(first + 100, 65536)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as candidate:
            try:
                candidate.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"no free dashboard port starting at {first}")


def start_dashboard(runs_dir, log_path, *, port=8501, startup_timeout=20):
    if importlib.util.find_spec("streamlit") is None:
        raise RuntimeError("dashboard dependencies are missing; run uv sync --extra dashboard")
    selected = free_port(port)
    url = f"http://127.0.0.1:{selected}"
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    log = path.open("a", encoding="utf-8")
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(Path(__file__).parents[1] / "dashboard.py"),
        "--server.address=127.0.0.1",
        f"--server.port={selected}",
        "--server.headless=true",
        "--browser.gatherUsageStats=false",
        "--",
        "--runs-dir",
        str(Path(runs_dir).resolve()),
    ]
    try:
        process = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
    except BaseException:
        log.close()
        raise
    dashboard = DashboardProcess(process, log, url)
    try:
        deadline = time.monotonic() + startup_timeout
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f"dashboard exited during startup; see {path}")
            try:
                with urllib.request.urlopen(f"{url}/_stcore/health", timeout=0.3) as response:
                    if response.status == 200 and response.read().strip() == b"ok":
                        return dashboard
            except (OSError, urllib.error.URLError):
                pass
            time.sleep(0.05)
        raise RuntimeError(f"dashboard did not become ready; see {path}")
    except BaseException:
        dashboard.close()
        raise


def launch(
    config,
    *,
    directory=None,
    resume=None,
    port=8501,
    open_browser=True,
    trainer=None,
    dashboard_factory=None,
    browser_opener=None,
):
    if directory is not None and resume is not None:
        raise ValueError("choose --run-dir for a new run or --resume for an existing run")
    if directory is None and resume is None:
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        directory = Path("artifacts/agents/runs") / f"{stamp}-{uuid.uuid4().hex[:8]}"
    run = Path(resume or directory).resolve()
    if resume and not (run / "commit.json").is_file():
        raise ValueError(f"no checkpoint to resume in {run}")
    if not resume and (run / "manifest.json").exists():
        raise ValueError(f"run already exists: {run}; use --resume")
    if trainer is None:
        from .training import train

        trainer = train
    dashboard_factory = dashboard_factory or start_dashboard
    browser_opener = browser_opener or webbrowser.open
    with StopSignals() as stop:
        dashboard = dashboard_factory(run.parent, run / "dashboard.log", port=port)
        try:
            dashboard.url = (
                f"{dashboard.url.rstrip('/')}/?{urllib.parse.urlencode({'run': run.name})}"
            )
            print(f"\nPainel: {dashboard.url}\nRun: {run}", flush=True)
            limits = []
            if config.training_tick_budget is not None:
                limits.append(f"{config.training_tick_budget} ticks simulados")
            elif not config.forever:
                limits.append(f"{config.episodes} episódio{'s' if config.episodes != 1 else ''}")
            if config.wall_seconds is not None:
                limits.append(f"{config.wall_seconds:g} s de treino acumulado")
            print(
                f"Treinamento até {' ou '.join(limits)}."
                if limits
                else "Treinamento contínuo até você parar.",
                flush=True,
            )
            if config.forever:
                print(
                    f"Retenção: {config.checkpoint_retention} checkpoints recentes + inicial; "
                    f"{config.episode_retention} episódios completos. Métricas preservadas.",
                    flush=True,
                )
            print(
                "Ctrl+C: concluir o batch e salvar. Ctrl+C novamente: interromper agora.\n",
                flush=True,
            )
            if open_browser:
                try:
                    opened = browser_opener(dashboard.url)
                except (OSError, webbrowser.Error):
                    opened = False
                if not opened:
                    print(
                        f"Não consegui abrir o navegador. Abra o link: {dashboard.url}", flush=True
                    )
            return trainer(config, directory=run, resume=resume, stop_event=stop.event)
        finally:
            dashboard.close()
