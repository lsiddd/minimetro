"""Durable public episode archive and a stratified reservoir for auxiliary RL.

Archive files are immutable; checkpointed indexes and RNG state make resumes
reproducible. Older behavior returns are never presented as current-policy PPO.
"""
from __future__ import annotations

from collections import OrderedDict, defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import random

from .contracts import Decision, public_observation


class DiverseReplay:
    def __init__(self, directory, *, capacity=128, seed=0):
        if capacity < 4:
            raise ValueError("replay capacity must be at least four episodes")
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.capacity = capacity
        self.rng = random.Random(seed)
        self.entries = []
        self.seen = 0
        self.cache = OrderedDict()

    def state_dict(self):
        return {"schema_version": 1, "capacity": self.capacity, "entries": self.entries,
                "seen": self.seen, "rng": self.rng.getstate()}

    def load_state_dict(self, state):
        if state["schema_version"] != 1 or state["capacity"] != self.capacity:
            raise ValueError("incompatible replay checkpoint")
        for entry in state["entries"]:
            if not (self.directory / entry["file"]).is_file():
                raise ValueError(f"missing replay episode: {entry['file']}")
        self.entries = list(state["entries"])
        self.seen = state["seen"]
        self.rng.setstate(state["rng"])

    def add(self, trace, metric, *, policy_version):
        if not trace:
            return
        episode = int(metric["episode"])
        rows = []
        for item in trace:
            training = item["decision"].training
            rows.append({"observation": public_observation(item["observation"]),
                         "candidate": training["catalog"][training["action_index"]],
                         "context": training.get("context", [0.0] * 32),
                         "reward": item["reward"], "executed_ticks": item.get("executed_ticks", 60),
                         "reward_segments": item.get("reward_segments"),
                         "rejected": item.get("rejected", False),
                         "behavior_log_probability": training["log_probability"],
                         "catalog_hash": item["decision"].diagnostics.get("catalog_hash"),
                         "teacher": item.get("teacher")})
        payload = {"schema_version": 1, "policy_version": policy_version, "episode": episode,
                   "terminal": metric["terminal"], "score": metric["score"], "rows": rows,
                   "final_observation": public_observation(trace[-1]["next_observation"]),
                   "provenance": metric.get("provenance")}
        encoded = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()
        # Content addressing preserves old checkpoints even if an episode ID is
        # replayed from an earlier boundary with different labels or observations.
        filename = f"episode-{episode:08d}-{hashlib.sha256(encoded).hexdigest()}.json.gz"
        target = self.directory / filename
        temporary = target.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            with gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as compressed:
                compressed.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
        # Stage is observable elapsed game time; failures and teacher states get
        # their own strata, without inventing a reward for reaching those strata.
        stage = min(4, int(metric.get("elapsed_seconds", 0) // 84))
        labels = sum(bool(row["teacher"]) for row in rows)
        bucket = f"{stage}:{int(labels > 0)}"
        self.entries = [entry for entry in self.entries if entry["episode"] != episode]
        self.entries.append({"file": filename, "episode": episode, "bucket": bucket,
                             "priority": self.rng.random(), "score": metric["score"]})
        self.seen += 1
        while len(self.entries) > self.capacity:
            groups = defaultdict(list)
            for entry in self.entries:
                groups[entry["bucket"]].append(entry)
            largest = max(groups.values(), key=len)
            # Preserve recent episodes as well as a random historical reservoir.
            recent = sorted(self.entries, key=lambda row: row["episode"])[-max(1, self.capacity // 4):]
            choices = [entry for entry in largest if entry not in recent] or largest
            self.entries.remove(min(choices, key=lambda row: row["priority"]))

    def import_run(self, source):
        """Legacy files supply adjacent observed transitions, never invented tails."""
        from .runs import read_jsonl
        from .transport_features import transition_context
        source = Path(source).resolve()
        manifest_path = source / "manifest.json"
        if not manifest_path.is_file() or not (source / "episodes").is_dir():
            raise ValueError(f"historical run has no manifest/episodes: {source}")
        manifest = json.loads(manifest_path.read_text())
        imported = 0
        for path in sorted((source / "episodes").glob("*.jsonl")):
            records = read_jsonl(path)
            if not any(row.get("type") == "result" for row in records):
                continue
            rows = [row for row in records if row.get("type") == "decision" and row.get("observation")]
            if len(rows) < 2:
                continue
            trace, context = [], [0.0] * 32
            for first, second in zip(rows, rows[1:]):
                before, after = public_observation(first["observation"]), public_observation(second["observation"])
                # The final state's payload was not recorded in legacy files.
                # Adjacent observations are sufficient for supervised transitions.
                ticks = max(0, int(after.get("tick", 0)) - int(before.get("tick", 0)))
                native_plan = first["plan"]
                behavior = first.get("behavior") or {}
                if behavior.get("catalog"):
                    candidate = behavior["catalog"][behavior["action_index"]]
                else:
                    kind = native_plan["actions"][0]["type"]
                    candidate = {"type": "plan", "actions": native_plan["actions"], "duration": 1,
                                 "family": "replace" if kind == "set_line" else kind, "grammar_version": 1}
                outcome = first.get("outcomes")
                from .planner import rejected
                trace.append({"observation": before, "next_observation": after,
                              "reward": float(after.get("score", 0)) - float(before.get("score", 0)),
                              "executed_ticks": ticks, "rejected": rejected(outcome), "teacher": None,
                              "decision": Decision(native_plan, {"catalog_hash": behavior.get("catalog_hash")},
                                  {"catalog": [candidate], "action_index": 0, "context": context,
                                   "log_probability": behavior.get("log_probability")})})
                context = transition_context(before, native_plan, after, outcome, ticks)
            final = trace[-1]["next_observation"]
            self.add(trace, {"episode": -self.seen - 1, "terminal": bool(final.get("terminal")),
                             "score": final.get("score", 0), "elapsed_seconds": final.get("elapsed_seconds", 0),
                             "provenance": {"run": str(source), "file": path.name,
                                            "trajectory_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                            "source_sha256": manifest.get("environment", {}).get("source_sha256"),
                                            "usage": "public_transition_and_representation_targets_only"}},
                     policy_version="historical")
            imported += 1
        return imported

    def _read(self, entry):
        name = entry["file"]
        if name not in self.cache:
            with gzip.open(self.directory / name, "rt", encoding="utf-8") as file:
                self.cache[name] = json.load(file)
            while len(self.cache) > 16:
                self.cache.popitem(last=False)
        self.cache.move_to_end(name)
        return self.cache[name]

    def sample(self, count):
        groups = defaultdict(list)
        for entry in self.entries:
            groups[entry["bucket"]].append(entry)
        if not groups:
            return []
        result = []
        for _ in range(count):
            entry = self.rng.choice(self.rng.choice(list(groups.values())))
            episode = self._read(entry)
            index = self.rng.randrange(len(episode["rows"]))
            result.append((episode, index))
        return result


def following_observation(episode, index):
    rows = episode["rows"]
    return rows[index + 1]["observation"] if index + 1 < len(rows) else episode["final_observation"]


def future_observation(episode, index, horizon_ticks):
    target = episode["rows"][index]["observation"].get("tick", 0) + horizon_ticks
    for row in episode["rows"][index + 1:]:
        if row["observation"].get("tick", 0) >= target:
            return row["observation"]
    return episode["final_observation"]
