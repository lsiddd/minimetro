"""Read-only loopback dashboard for one London training run."""

import argparse
import json
import math
import os
import re
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from stat import S_ISREG
from threading import Lock

PAGE = Path(__file__).with_suffix(".html")
CHECKPOINTS = ("initial.pt", "best.pt", "last.pt", "training.pt")
FILES = CHECKPOINTS + ("protocol.json", "live.json", "history.jsonl")
REPORT = re.compile(r"(update|dev)-([0-9]+)\.json")


def _finite(text):
    value = float(text)
    return value if math.isfinite(value) else None


def _record(raw):
    try:
        doc = json.loads(raw, parse_float=_finite, parse_constant=_finite)
    except ValueError:
        return None
    return doc if isinstance(doc, dict) else None


def _read(path):
    if path.name == "history.jsonl":
        with path.open("rb") as lines:
            rows = (_record(line) for line in lines)
            return list(deque((row for row in rows if row is not None), maxlen=1440))
    row = _record(path.read_bytes())
    if row is None:
        return None
    report = REPORT.fullmatch(path.name)
    if report:
        if report[1] == "dev":
            row = {
                k: v for k, v in row.items() if k != "episodes" and not isinstance(v, (list, dict))
            }
        else:
            row.pop("training_episodes", None)
        row["update"] = int(report[2])
    return row


def _process(live):
    if live.get("status") == "failed":
        error = str(live.get("error") or "O treino falhou.")
        return False, " ".join(error.split())[:240]
    if live.get("status") != "running":
        return False, None
    pid = live.get("pid")
    if type(pid) is not int or pid <= 0:
        return False, "PID do treino inválido."
    try:
        os.kill(pid, 0)
    except PermissionError:
        pass
    except (OSError, OverflowError):
        return False, "O processo de treino encerrou sem registrar a conclusão."
    return True, None


class Dashboard:
    def __init__(self, run):
        self.run = Path(run).resolve()
        self.cache = {}
        self.lock = Lock()

    def status(self):
        with self.lock:
            return self._snapshot()

    def _snapshot(self):
        reports: dict[str, list] = {"update": [], "dev": []}
        documents = {}
        checkpoints = {}
        current = {}
        try:
            paths = list(self.run.iterdir())
        except FileNotFoundError:
            paths = []
        for path in paths:
            name = path.name
            report = REPORT.fullmatch(name)
            if not report and name not in FILES:
                continue
            try:
                info = path.lstat()
                if not S_ISREG(info.st_mode):
                    continue
                if name in CHECKPOINTS:
                    checkpoints[name] = dict(name=name, mtime=info.st_mtime, size=info.st_size)
                    continue
                # The trainer atomically replaces files, even when two writes share a timestamp.
                stamp = (info.st_mtime_ns, info.st_size, info.st_ino)
                previous = self.cache.get(name)
                row = previous[1] if previous and previous[0] == stamp else _read(path)
            except OSError:
                continue
            if row is None:
                continue
            current[name] = (stamp, row)
            if report:
                reports[report[1]].append(row)
            else:
                documents[name] = row
        self.cache = current
        live = documents.get("live.json", {})
        running, error = _process(live)
        return dict(
            protocol=documents.get("protocol.json", {}),
            live=live,
            history=documents.get("history.jsonl", []),
            updates=sorted(reports["update"], key=lambda row: row["update"]),
            validation=sorted(reports["dev"], key=lambda row: row["update"]),
            checkpoints=[checkpoints[name] for name in CHECKPOINTS if name in checkpoints],
            now=time.time(),
            running=running,
            error=error,
        )


def create_server(run, port=8765):
    dashboard = Dashboard(run)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.headers.get("Host", "").partition(":")[0] not in ("127.0.0.1", "localhost"):
                self.send_error(403)
                return
            if self.path == "/":
                try:
                    body = PAGE.read_bytes()
                except OSError:
                    self.send_error(503)
                    return
                content = "text/html"
            elif self.path == "/api/status":
                body = json.dumps(
                    dashboard.status(), allow_nan=False, separators=(",", ":")
                ).encode()
                content = "application/json"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", content + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def log_request(self, code="-", size="-"):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.run.exists() and not args.run.is_dir():
        parser.error("expected a London run directory")
    if not 1 <= args.port <= 65535:
        parser.error("expected a port in 1..65535")
    with create_server(args.run, args.port) as server:
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
