"""Exclusive ownership and cooperative shutdown of a training run."""

import json
import os
import signal
import threading
from contextlib import contextmanager
from pathlib import Path

from minimetro_agent.artifacts.store import utc_now


@contextmanager
def exclusive_training_directory(directory):
    """Keep one writer per run, including validation and checkpoint loading."""
    import fcntl

    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".train.lock").open("a+", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            lock.seek(0)
            owner = lock.read().strip() or "another training process"
            raise RuntimeError(f"this run already has an active trainer: {owner}") from error
        try:
            lock.seek(0)
            lock.truncate()
            lock.write(json.dumps({"pid": os.getpid(), "started_at": utc_now()}))
            lock.flush()
            yield directory
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


@contextmanager
def managed_stop_signals(stop_event, enabled):
    """A caller-provided event owns its signal policy; never replace its handlers."""
    if not enabled or threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = {kind: signal.getsignal(kind) for kind in (signal.SIGINT, signal.SIGTERM)}
    requests = 0

    def request_stop(_kind, _frame):
        nonlocal requests
        requests += 1
        if requests > 1:
            raise KeyboardInterrupt
        stop_event.set()

    for kind in previous:
        signal.signal(kind, request_stop)
    try:
        yield
    finally:
        for kind, handler in previous.items():
            signal.signal(kind, handler)
