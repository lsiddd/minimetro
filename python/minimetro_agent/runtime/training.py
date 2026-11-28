"""Synchronous training coordinator: collect, learn, validate, commit."""

from __future__ import annotations

import hashlib
import io
import random
import threading
import time
import uuid
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from minimetro_agent.artifacts.checkpoints import CheckpointStore, checkpoint_bytes
from minimetro_agent.artifacts.store import RunStore, atomic_json, utc_now
from minimetro_agent.engine.native import RULES_VERSION
from minimetro_agent.learning.afterstate import AfterstateLearner
from minimetro_agent.learning.cem import CemLearner
from minimetro_agent.learning.config import RunConfig
from minimetro_agent.learning.config import TrainConfig as TrainConfig
from minimetro_agent.learning.dispatch import DispatchLearner
from minimetro_agent.learning.ppo import PPOLearner
from minimetro_agent.learning.world import WorldLearner
from minimetro_agent.policy.loading import (
    build_model,
    load_policy,
    model_config,
    model_payload,
    training_model_config,
)

from .budget import collection_limits
from .collection import Collector, collection_usage, option_safe_prefixes
from .lifecycle import exclusive_training_directory, managed_stop_signals
from .validation import calibrate_value

LEDGER_FIELDS = (
    "consumed_ticks",
    "used_learning_ticks",
    "discarded_tail_ticks",
    "raw_decisions",
    "used_learning_decisions",
    "discarded_tail_decisions",
    "collection_batches",
    "skipped_learning_batches",
)


class RunController:
    """Own run state; helpers own simulation, optimization and publication."""

    def __init__(self, config, directory, *, resume, stop_event):
        self.config, self.stop_event = config, stop_event
        self.started_monotonic = time.monotonic()
        self.elapsed_before = 0.0
        self.checkpoints = CheckpointStore(directory)
        payload, record = self.checkpoints.read() if resume else (None, None)
        if payload and payload.get("rules_version") != RULES_VERSION:
            raise ValueError(f"checkpoint requires simulation rules {RULES_VERSION}")
        changes = config.resume_changes(payload["train_config"]) if payload else {}
        self.restored_record = record if not changes else None
        torch.set_num_threads(config.threads)
        random.seed(config.seed)
        torch.manual_seed(config.seed)
        self.rng = np.random.default_rng(config.seed)
        device = getattr(config, "device", "cpu")
        if device == "mps" and not torch.backends.mps.is_available():
            raise ValueError("MPS is unavailable; use --device cpu")
        if device == "mps":
            torch.mps.manual_seed(config.seed)
        self.model = build_model(training_model_config(config)).to(device)
        self.learner: PPOLearner | WorldLearner | CemLearner
        if config.algorithm == "dispatch":
            self.learner = DispatchLearner(self.model, config)
        elif config.algorithm == "afterstate":
            self.learner = AfterstateLearner(self.model, config)
        elif config.algorithm == "cem":
            self.learner = CemLearner(self.model, config)
        elif config.algorithm == "world_model":
            self.learner = WorldLearner(self.model, config)
            self.learner.stop_event = stop_event
        else:
            self.learner = PPOLearner(self.model, config)
        self.completed = 0
        self.ledger = dict.fromkeys(LEDGER_FIELDS, 0)
        self.calibration = {"validated": False, "reason": "not_evaluated"}
        self.best = None
        self.protected = []
        if payload:
            if model_config(payload["model_config"]) != self.model.config:
                raise ValueError("checkpoint model and run configuration disagree")
            self.model.load_state_dict(payload["model_state"])
            if isinstance(self.learner, CemLearner):
                self.learner.load_state_dict(payload["cem_learner"])
                if "max_ticks" in changes:
                    self.learner.discard_generation()
            else:
                self.learner.optimizer.load_state_dict(payload["optimizer_state"])
                if isinstance(self.learner, WorldLearner):
                    self.learner.load_state_dict(payload["world_learner"])
            self.rng.bit_generator.state = payload["numpy_rng"]
            random.setstate(payload["python_rng"])
            torch.set_rng_state(payload["torch_rng"])
            if device == "mps" and "mps_rng" in payload:
                torch.mps.set_rng_state(payload["mps_rng"])
            self.elapsed_before = payload.get("elapsed_training_seconds", 0.0)
            self.completed = payload["completed_episodes"]
            self.ledger = payload["learning_ledger"]
            self.calibration = payload["value_calibration"]
            self.best = payload.get("best_validation")
            self.protected = payload.get("protected_checkpoints", [])
        elif getattr(config, "initial_checkpoint", None):
            initial_bytes = checkpoint_bytes(config.initial_checkpoint)
            policy, initialization = load_policy(io.BytesIO(initial_bytes))
            if policy.model.config != self.model.config:
                raise ValueError("initial checkpoint model configuration differs")
            self.model.load_state_dict(policy.model.state_dict())
        if hasattr(config, "lazy_inference"):
            self.model.lazy_inference = config.lazy_inference
        self.model.eval()
        if getattr(config, "compile_model", False):
            self.model.compile_numerics()
        if (
            config.training_tick_budget is not None
            and config.training_tick_budget < self.ledger["consumed_ticks"]
        ):
            raise ValueError("training budget is smaller than committed consumption")
        if record:
            self.checkpoints.validate_logs(record)
        self.store = RunStore(
            directory,
            config=asdict(config),
            resume=bool(resume),
        )
        if record:
            self.checkpoints.recover_logs(record)
            # Episodes are individually streamed; uncommitted files cannot be appended on retry.
            for path in (self.store.path / "episodes").glob("*.jsonl"):
                if int(path.stem) >= self.completed:
                    destination = self.store.path / "incomplete" / f"{path.name}-{uuid.uuid4().hex}"
                    destination.parent.mkdir(exist_ok=True)
                    path.rename(destination)
        if getattr(config, "initial_checkpoint", None) and not resume:
            self.store.manifest["initialization"] = {
                "checkpoint": str(config.initial_checkpoint),
                "checkpoint_sha256": hashlib.sha256(initial_bytes).hexdigest(),
                "completed_episodes": initialization.get("completed_episodes"),
            }
        if changes:
            event = {"at": utc_now(), "completed_episodes": self.completed, "changes": changes}
            for name in ("config_changes", "execution_changes"):
                self.store.manifest.setdefault(name, []).append(event)
        if "max_ticks" in changes:
            if self.best:
                old_best = self.winner_record(record, self.best["completed_episodes"])
                self.protected.append(old_best["checkpoint"])
            self.store.manifest.setdefault("horizon_changes", []).append(
                {"at": utc_now(), "completed_episodes": self.completed, **changes["max_ticks"]}
            )
            self.calibration = {"validated": False, "reason": "evaluation_horizon_changed"}
            self.best = None
        self.store.manifest["config"] = asdict(config)
        self.collector = Collector(self.model, config, self.rng)
        self.current_episodes = []
        self.last_progress = 0.0
        if isinstance(self.learner, WorldLearner) and config.wall_seconds is not None:
            self.learner.deadline = self.started_monotonic + max(
                0, config.wall_seconds - self.elapsed_before
            )

    def elapsed_seconds(self):
        return self.elapsed_before + time.monotonic() - self.started_monotonic

    def wall_budget_exhausted(self):
        return (
            self.config.wall_seconds is not None
            and self.elapsed_seconds() >= self.config.wall_seconds
        )

    def has_work(self):
        if self.wall_budget_exhausted():
            return False
        if self.config.training_tick_budget is not None:
            return self.ledger["consumed_ticks"] < self.config.training_tick_budget
        return self.config.forever or self.completed < self.config.episodes

    def progress(self, phase, *, force=True):
        now = time.monotonic()
        if not force and now - self.last_progress < 1:
            return
        atomic_json(
            self.store.path / "progress.json",
            {
                "phase": phase,
                "completed_episodes": self.completed,
                "current_episodes": self.current_episodes,
                "updated_at": utc_now(),
                "forever": self.config.forever,
                "stop_requested": self.stop_event.is_set(),
                "learning_ledger": self.ledger,
                "training_tick_budget": self.config.training_tick_budget,
                "consumed_training_ticks": self.ledger["consumed_ticks"],
                "elapsed_training_seconds": self.elapsed_seconds(),
            },
        )
        self.last_progress = now

    def checkpoint(self):
        state = {
            "schema_version": 2,
            **model_payload(self.model),
            "train_config": asdict(self.config),
            "completed_episodes": self.completed,
            "numpy_rng": self.rng.bit_generator.state,
            "python_rng": random.getstate(),
            "torch_rng": torch.get_rng_state(),
            "value_calibration": self.calibration,
            "learning_ledger": dict(self.ledger),
            "best_validation": self.best,
            "protected_checkpoints": self.protected,
            "elapsed_training_seconds": self.elapsed_seconds(),
        }
        if isinstance(self.learner, CemLearner):
            state["cem_learner"] = self.learner.state_dict()
        else:
            state["optimizer_state"] = self.learner.optimizer.state_dict()
            if isinstance(self.learner, WorldLearner):
                state["world_learner"] = self.learner.state_dict()
                if self.config.device == "mps":
                    state["mps_rng"] = torch.mps.get_rng_state()
        self.publish(self.checkpoints.commit(state))

    def winner_record(self, current, best_episode):
        if current["completed_episodes"] == best_episode:
            return current
        winner = self.checkpoints.record(best=True)
        if winner["completed_episodes"] != best_episode:
            raise ValueError("best checkpoint disagrees with committed validation")
        if not (self.store.path / winner["checkpoint"]).is_file():
            raise ValueError("committed validation checkpoint is missing")
        return winner

    def publish(self, record):
        self.store.manifest.update(
            completed_episodes=self.completed,
            learning_ledger=dict(self.ledger),
            checkpoint=record["checkpoint"],
            checkpoint_sha256=record["sha256"],
            best_validation=self.best,
        )
        protected = list(self.protected)
        if self.best:
            best_record = self.winner_record(record, self.best["completed_episodes"])
            if best_record is record:
                atomic_json(self.store.path / "best.json", best_record)
            self.checkpoints.link("best.pt", best_record)
            protected.append(best_record["checkpoint"])
            self.store.manifest["best_checkpoint"] = "best.pt"
        else:
            (self.store.path / "best.pt").unlink(missing_ok=True)
            (self.store.path / "best.json").unlink(missing_ok=True)
            self.store.manifest.pop("best_checkpoint", None)
        atomic_json(self.store.path / "manifest.json", self.store.manifest)
        self.checkpoints.retain(
            self.config.checkpoint_retention, current=record["checkpoint"], protected=protected
        )
        paths = sorted((self.store.path / "episodes").glob("*.jsonl"), key=lambda p: int(p.stem))
        for path in paths[: -self.config.episode_retention]:
            path.unlink()

    def validate(self):
        self.progress("validating")
        self.calibration = calibrate_value(self.model, self.config, stop_event=self.stop_event)
        self.store.append("validation.jsonl", {"episode": self.completed - 1, **self.calibration})
        score = self.calibration.get("selection_score")
        if score is not None and (self.best is None or score > self.best["selection_score"]):
            self.best = {
                **self.calibration,
                "completed_episodes": self.completed,
                "validation_episodes": self.calibration.get(
                    "evaluated_episodes", self.calibration.get("completed_episodes")
                ),
            }

    def collect(self, cap):
        def on_decision(*_):
            self.progress("collecting", force=False)

        if isinstance(self.learner, CemLearner):
            policies, seeds = self.learner.propose(len(self.current_episodes))
            return self.collector.collect_policies(
                policies, seeds, self.current_episodes, cap, self.store, on_decision
            )
        return self.collector.collect(self.current_episodes, cap, self.store, on_decision)

    def learn(self, traces, metrics, cap, remaining):
        population = isinstance(self.learner, CemLearner)
        shortened = population and cap != self.config.max_ticks
        if population:
            # Admit games based on the assigned horizon. Accepting an early
            # terminal in a shortened slot would bias the population ranking.
            learning = [[] for _ in traces] if shortened else traces
            results = metrics
            usage = collection_usage(
                metrics,
                traces,
                learning,
                [0 if shortened else None] * len(traces),
                scope="population evaluations at the common episode horizon",
            )
        else:
            learning, results, usage = option_safe_prefixes(
                traces,
                metrics,
                cap=cap,
                decision_ticks=self.config.decision_ticks,
                model=self.model,
            )
        if remaining is not None and not 0 < usage["consumed_ticks"] <= remaining:
            raise RuntimeError("collection did not respect its tick allocation")
        self.progress("optimizing")
        if shortened:
            return (
                {
                    "algorithm": self.config.algorithm,
                    "optimizer_steps": 0,
                    "reason": "shortened_population_evaluation",
                },
                usage,
                True,
            )
        update = self.learner.fit(learning, results)
        return update, usage, not population and update["optimizer_steps"] == 0

    def batch(self):
        config = self.config
        started = time.perf_counter()
        remaining = (
            None
            if config.training_tick_budget is None
            else config.training_tick_budget - self.ledger["consumed_ticks"]
        )
        workers = config.workers
        if isinstance(self.learner, CemLearner):
            workers = min(workers, self.learner.remaining_candidates)
        size, cap = collection_limits(
            workers=workers,
            episode_horizon=config.max_ticks,
            remaining_ticks=remaining,
            remaining_episodes=None
            if remaining is not None or config.forever
            else config.episodes - self.completed,
        )
        start = self.completed
        self.current_episodes = list(range(start, start + size))
        self.progress("collecting")
        metrics, traces = self.collect(cap)
        collected = time.perf_counter()
        update, usage, skipped = self.learn(traces, metrics, cap, remaining)
        learned = time.perf_counter()
        for name in LEDGER_FIELDS[:6]:
            self.ledger[name] += usage[name]
        self.ledger["collection_batches"] += 1
        # Accepted CEM evaluations update the pending population even if the
        # generation does not finish in this collection batch.
        self.ledger["skipped_learning_batches"] += int(skipped)
        if (
            self.ledger["used_learning_ticks"] + self.ledger["discarded_tail_ticks"]
            != self.ledger["consumed_ticks"]
        ):
            raise RuntimeError("training tick ledger does not reconcile")
        self.completed += size
        if update["optimizer_steps"]:
            self.calibration = {"validated": False, "reason": "weights_updated_since_validation"}
        if (
            config.validation_every
            and not self.stop_event.is_set()
            and not self.wall_budget_exhausted()
        ):
            periodic = self.completed // config.validation_every > start // config.validation_every
            if periodic or not self.has_work():
                self.validate()
        for index, (metric, allocation) in enumerate(zip(metrics, usage["episodes"])):
            self.store.append(
                "learning.jsonl",
                {
                    "episode": start + index,
                    "score": metric["score"],
                    "batch_start": start,
                    "batch_size": size,
                    "learning_usage": allocation,
                    "value_calibration": self.calibration,
                    **update,
                    "optimizer_steps": update["optimizer_steps"] if index == 0 else 0,
                    "batch_optimizer_steps": update["optimizer_steps"],
                },
            )
        self.store.append(
            "performance.jsonl",
            {
                "episode": self.completed - 1,
                "batch_start": start,
                "batch_size": size,
                "collection_seconds": collected - started,
                "learner_seconds": learned - collected,
                "validation_seconds": time.perf_counter() - learned,
                "environment_ticks": usage["consumed_ticks"],
                "learning_ledger": dict(self.ledger),
                "collection_cap_ticks": cap,
                "collection_timing": metrics[0].get("collection_timing", {}),
            },
        )
        self.progress("checkpointing")
        self.checkpoint()
        self.current_episodes = []
        print(
            f"episodes={self.completed} ticks={self.ledger['consumed_ticks']} updates={update['optimizer_steps']}",
            flush=True,
        )

    def run(self):
        try:
            if self.restored_record:
                # Repair interrupted viewer publication without minting another
                # copy of the same weights, optimizer and partial generation.
                self.checkpoints.link("checkpoint.pt", self.restored_record)
                self.publish(self.restored_record)
            else:
                self.checkpoint()
            if (
                not self.completed
                and self.config.validation_every
                and not self.calibration.get("evaluation_complete")
                and not self.stop_event.is_set()
                and self.has_work()
            ):
                self.validate()
                self.checkpoint()
            while self.has_work() and not self.stop_event.is_set():
                self.batch()
            interrupted = self.stop_event.is_set() and self.has_work()
            self.progress("stopped" if interrupted else "completed")
            self.store.finish(
                "interrupted" if interrupted else "completed",
                completed_episodes=self.completed,
                graceful_stop=interrupted,
                stop_reason="requested" if interrupted else None,
            )
        except BaseException as error:
            # Publication may have completed before the exception: consult the authority.
            if (self.store.path / "commit.json").exists():
                committed, _ = self.checkpoints.read()
                self.completed = committed["completed_episodes"]
            self.store.finish(
                "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                completed_episodes=self.completed,
                error=str(error),
                graceful_stop=False,
            )
            raise
        finally:
            self.collector.close()
        return self.store.path


def train(config: RunConfig, *, directory=None, resume=None, stop_event=None):
    if resume and directory and Path(resume).resolve() != Path(directory).resolve():
        raise ValueError("run directory and resume directory differ")
    destination = Path(
        resume
        or directory
        or f"artifacts/agents/runs/{time.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}"
    )
    external_event = stop_event is not None
    stop_event = stop_event if external_event else threading.Event()
    with (
        exclusive_training_directory(destination) as destination,
        managed_stop_signals(stop_event, not external_event),
    ):
        return RunController(
            config,
            destination,
            resume=resume,
            stop_event=stop_event,
        ).run()
