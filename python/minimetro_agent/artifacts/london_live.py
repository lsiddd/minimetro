"""Lightweight public snapshots for an active London training run."""

import json
import os
import time
from collections import deque
from contextlib import AbstractContextManager


class LondonLive(AbstractContextManager):
    def __init__(self, directory):
        self.directory = directory
        self.history: deque[str] = deque(maxlen=1440)
        self.next_sample = self.next_write = 0.0
        self.state = dict(status="running", pid=os.getpid(), started=time.time(), cities=[])
        self.phase("initializing")

    def __exit__(self, exc_type, exc, tb):
        status = "completed"
        if exc_type is not None:
            status = "stopped" if isinstance(exc, KeyboardInterrupt) else "failed"
            self.state["error"] = str(exc)[:320]
        self.state["status"] = status
        self.publish()

    def _write(self, name, data):
        path = self.directory / name
        tmp = path.with_suffix(".tmp")
        tmp.write_text(data)
        os.replace(tmp, path)

    def publish(self):
        self.state["time"] = time.time()
        self._write("live.json", json.dumps(self.state, separators=(",", ":"), allow_nan=False))

    def phase(self, name, **fields):
        self.state.update(phase=name, **fields)
        self.publish()

    def begin(self, update, decisions, simulations, branches, crises):
        self.base = decisions, simulations
        self.batch_start = time.monotonic()
        self.next_write = self.next_sample = 0.0
        self.phase(
            "collecting",
            update=update,
            decisions=decisions,
            simulations=simulations,
            branch_decisions=branches,
            crisis_active=crises,
            batch_decisions=0,
            batch_simulations=0,
            full_fraction=None,
            simulations_per_root=None,
            cities=[],
            epoch=0,
            minibatch=0,
            batch_started=time.time(),
        )

    def validating(self, mode, games):
        self.next_write = 0.0
        self.phase(
            "validation",
            validation_mode=mode,
            validation_games=games,
            validation_completed=0,
            validation_decisions=0,
        )

    def validation_progress(self, results, counts):
        now = time.monotonic()
        if now < self.next_write and not all(results):
            return
        self.next_write = now + 2
        self.phase(
            "validation",
            validation_completed=len(results) - results.count(None),
            validation_decisions=sum(c.total() for c in counts),
        )

    def optimizing(self, epoch, step, total, loss):
        now = time.monotonic()
        if now >= self.next_write or step == total:
            self.next_write = now + 2
            self.phase(
                "learning", epoch=epoch, minibatch=step, minibatches=total, batch_loss=float(loss)
            )

    def observe(self, observations, counts, searches, bad, metrics, *, final=False):
        now = time.monotonic()
        if not final and now < self.next_write:
            return
        self.next_write = now + 2
        cities = []
        for i, o in enumerate(observations):
            stations = o["stations"]
            cities.append(
                dict(
                    slot=i + 1,
                    score=o["score"],
                    ticks=o["tick"],
                    terminal=o["terminal"],
                    decisions=counts[i].total(),
                    simulations=searches[i]["simulations"],
                    refusals=bad[i],
                    moves=metrics[i].moves,
                    move_refusals=metrics[i].refused,
                    pressure=max((s["pressure"] for s in stations), default=0),
                    waiting=sum(s.get("queue_visible_count", len(s["queue"])) for s in stations),
                    stations=[
                        {k: s[k] for k in ("id", "x", "y", "shape", "pressure")} for s in stations
                    ],
                    lines=[
                        {k: line[k] for k in ("index", "stops", "closed")}
                        for line in o["lines"]
                        if line["stops"]
                    ],
                    trains=[{k: t[k] for k in ("x", "y", "line")} for t in o["trains"]],
                    families=dict(counts[i]),
                )
            )
        steps = sum(c["decisions"] for c in cities)
        sims = sum(c["simulations"] for c in cities)
        full = sum(s.get("full_roots", 0) for s in searches)
        delivered = sum(c["score"] for c in cities)
        sample = dict(
            time=time.time(),
            update=self.state["update"],
            decisions=self.base[0] + steps,
            simulations=self.base[1] + sims,
            delivered=delivered,
            full_fraction=full / steps if sims and steps else None,
            simulations_per_root=sims / steps if sims and steps else None,
            mean=delivered / len(cities),
            best=max(c["score"] for c in cities),
            pressure=max(c["pressure"] for c in cities),
            refusals=sum(bad),
            throughput=steps / max(0.01, now - self.batch_start),
        )
        self.state.update(sample, cities=cities, batch_decisions=steps, batch_simulations=sims)
        self.publish()
        if now >= self.next_sample or final:
            self.next_sample = now + 10
            line = json.dumps(sample, separators=(",", ":")) + "\n"
            if len(self.history) == self.history.maxlen:
                for _ in range(120):
                    self.history.popleft()
                self.history.append(line)
                self._write("history.jsonl", "".join(self.history))
            else:
                self.history.append(line)
                with (self.directory / "history.jsonl").open("a") as stream:
                    stream.write(line)
