"""On-policy Monte Carlo warm-up and counterfactual policy distillation."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import random
import shutil
import signal
import statistics
import threading
import time
import uuid

import numpy as np
import torch

from .actions import action_key, catalog, preview
from .episodes import play_batch, play_episode
from .model import ModelConfig, NeuralPolicy, ObjectPolicyValue, model_payload
from .planner import PlannerConfig, SampledPlanner
from .runs import RunStore, atomic_json, atomic_jsonl, read_jsonl, utc_now


@dataclass
class TrainConfig:
    episodes: int = 50
    forever: bool = False
    seed: int = 42
    decision_ticks: int = 60
    max_ticks: int = 36000
    learning_rate: float = 0.0003
    warmup_episodes: int = 10
    search: bool = True
    search_every: int = 8
    teacher_limit: int = 3
    width: int = 64
    threads: int = 1
    workers: int = 2
    validation_every: int = 10
    checkpoint_retention: int = 5
    episode_retention: int = 100

    def __post_init__(self):
        if not self.forever and self.episodes < 1:
            raise ValueError("episodes must be positive for a finite training run")
        if min(self.workers, self.threads, self.decision_ticks, self.max_ticks,
               self.checkpoint_retention, self.episode_retention) < 1:
            raise ValueError("worker, tick and retention budgets must be positive")
        if self.learning_rate <= 0 or min(self.warmup_episodes, self.validation_every) < 0:
            raise ValueError("invalid learning rate, warmup or validation interval")


@contextmanager
def _exclusive_training_directory(directory):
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
def _managed_stop_signals(stop_event, enabled):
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


def _retain_heavy_artifacts(store, config, completed):
    """Continuous runs bound large files while preserving their scientific ledger."""
    if not config.forever:
        return
    checkpoints = []
    for path in (store.path / "checkpoints").glob("episode-*.pt"):
        try:
            index = int(path.stem.removeprefix("episode-"))
        except ValueError:
            continue
        checkpoints.append((index, path))
    checkpoints.sort()
    recent = {path for _, path in checkpoints[-config.checkpoint_retention:]}
    for index, path in checkpoints:
        if index != 0 and path not in recent:
            path.unlink(missing_ok=True)
    episodes = sorted((int(path.stem), path) for path in (store.path / "episodes").glob("*.jsonl")
                      if path.stem.isdigit() and int(path.stem) < completed)
    for _, path in episodes[:-config.episode_retention]:
        path.unlink(missing_ok=True)
    # Forced stops preserve partial attempts, but repeated restarts must not
    # create a second unbounded store of large episode traces.
    partials = sorted((store.path / "episodes" / "incomplete").glob("*.jsonl"),
                      key=lambda path: path.stat().st_mtime_ns)
    for path in partials[:-config.episode_retention]:
        path.unlink(missing_ok=True)


def fit_episode(model, optimizer, trace, *, terminal):
    if not trace:
        return {"optimizer_steps": 0, "value_samples": 0, "teacher_samples": 0}
    # An interrupted/truncated episode is not a zero-return terminal target.
    # Keep its artifacts, but wait for complete trajectories before MC updates.
    if not terminal:
        return {"optimizer_steps": 0, "value_samples": 0, "teacher_samples": 0,
                "update_skipped": "episode_truncated"}
    returns, running = [], 0.0
    for item in reversed(trace):
        running += item["reward"]
        returns.append(running)
    returns.reverse()
    target_scale = max(10.0, statistics.fmean(returns))
    model.return_scale.fill_(0.9 * float(model.return_scale) + 0.1 * target_scale)
    losses, steps, teachers = [], 0, 0
    model.train()
    for offset in range(0, len(trace), 16):
        chunk = trace[offset:offset + 16]
        hidden = chunk[0]["decision"].training["hidden"].detach()
        terms = []
        for local_index, item in enumerate(chunk):
            training = item["decision"].training
            logits, value, hidden = model(item["observation"], training["catalog"], hidden)
            probabilities = torch.softmax(logits, dim=0)
            epsilon = training["exploration"]
            mixture = (1 - epsilon) * probabilities + epsilon / len(probabilities)
            log_probability = torch.log(mixture[training["action_index"]].clamp_min(1e-9))
            target = torch.tensor(returns[offset + local_index], dtype=torch.float32)
            scale = model.return_scale.detach()
            advantage = ((target - value.detach()) / scale).clamp(-10, 10)
            entropy = -(mixture * torch.log(mixture.clamp_min(1e-9))).sum()
            terms.append(-log_probability * advantage + 0.5 * ((value - target) / scale).square() - 0.01 * entropy)
            teacher = item.get("teacher")
            if teacher:
                current = item["observation"]
                teacher_hidden = training["hidden"].detach()
                for action in teacher["actions"]:
                    choices = catalog(current)
                    match = next((index for index, candidate in enumerate(choices)
                                  if action_key(candidate) == action_key(action)), None)
                    if match is None:
                        choices.append(action)
                        match = len(choices) - 1
                    if match is not None:
                        teacher_logits, _, teacher_hidden = model(current, choices, teacher_hidden)
                        terms.append(0.5 * torch.nn.functional.cross_entropy(
                            teacher_logits.unsqueeze(0), torch.tensor([match])))
                        teachers += 1
                    current = preview(current, action)
        loss = torch.stack(terms).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
        steps += 1
    model.eval()
    return {"optimizer_steps": steps, "value_samples": len(trace), "teacher_samples": teachers,
            "loss": statistics.fmean(losses)}


def calibrate_value(model, config, *, seeds=(910001, 910002, 910003, 910004), stop_event=None):
    errors, zero_errors, constant_errors, targets = [], [], [], []
    completed = 0
    for seed in seeds:
        if stop_event is not None and stop_event.is_set():
            break
        policy = NeuralPolicy(model, seed=seed)
        metrics, trace = play_episode(policy, seed=seed, decision_ticks=config.decision_ticks,
                                      max_ticks=config.max_ticks)
        if not metrics["terminal"]:
            continue
        completed += 1
        running = 0.0
        for item in reversed(trace):
            running += item["reward"]
            predicted = item["decision"].diagnostics["value"]
            errors.append((predicted - running) ** 2)
            zero_errors.append(running ** 2)
            constant_errors.append((float(model.return_scale) - running) ** 2)
            targets.append(running)
    rmse = statistics.fmean(errors) ** 0.5 if errors else None
    zero_rmse = statistics.fmean(zero_errors) ** 0.5 if zero_errors else None
    constant_rmse = statistics.fmean(constant_errors) ** 0.5 if constant_errors else None
    return {"validated": completed == len(seeds) and bool(errors) and rmse < 0.8 * min(zero_rmse, constant_rmse),
            "completed_episodes": completed, "seeds": list(seeds), "samples": len(errors),
            "rmse": rmse, "zero_predictor_rmse": zero_rmse,
            "constant_predictor_rmse": constant_rmse,
            "mean_return": statistics.fmean(targets) if targets else None,
            "purpose": "validation_only_not_final_test"}


def train(config: TrainConfig, *, directory=None, resume=None, stop_event=None):
    """Train continuously or to a finite target, committing complete batches.

    A supplied event is controlled by the caller. Otherwise the first SIGINT or
    SIGTERM requests a graceful batch boundary; a second signal forces an exit
    with the last atomic checkpoint intact.
    """
    if resume and directory and Path(resume).resolve() != Path(directory).resolve():
        raise ValueError("--run-dir and --resume refer to different runs")
    if resume or directory:
        destination = Path(resume or directory)
    else:
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        destination = Path("artifacts/agents/runs") / f"{stamp}-{uuid.uuid4().hex[:8]}"
    external_event = stop_event is not None
    stop_event = stop_event if external_event else threading.Event()
    with _exclusive_training_directory(destination) as destination:
        with _managed_stop_signals(stop_event, not external_event):
            return _train_owned(config, directory=destination, resume=resume, stop_event=stop_event)


def _train_owned(config: TrainConfig, *, directory, resume, stop_event):
    torch.set_num_threads(config.threads)
    random.seed(config.seed)
    np.random.seed(config.seed % 2**32)
    torch.manual_seed(config.seed)
    payload = None
    if resume:
        payload = torch.load(Path(resume) / "checkpoint.pt", map_location="cpu", weights_only=True)
        if payload.get("schema_version") != 1:
            raise ValueError("unsupported training checkpoint")
        old_config = payload["train_config"]
        defaults = asdict(TrainConfig())
        for key, value in asdict(config).items():
            if key not in {"episodes", "forever", "checkpoint_retention", "episode_retention"} \
                    and old_config.get(key, defaults[key]) != value:
                raise ValueError(f"resume config differs at {key}; preserve it or start a new run")
        if not config.forever and config.episodes < payload["completed_episodes"]:
            raise ValueError("--episodes cannot be less than the completed episode count")
    model = ObjectPolicyValue(ModelConfig(width=config.width))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    start = 0
    rng = np.random.default_rng(config.seed)
    calibration = {"validated": False, "reason": "no_holdout_validation_yet"}
    if resume:
        try:
            model.load_state_dict(payload["model_state"])
            optimizer.load_state_dict(payload["optimizer_state"])
        except (KeyError, ValueError, RuntimeError) as error:
            raise ValueError(f"checkpoint model or optimizer is incompatible: {error}") from error
        start = payload["completed_episodes"]
        rng.bit_generator.state = payload["numpy_rng"]
        random.setstate(payload["python_rng"])
        torch.set_rng_state(payload["torch_rng"])
        calibration = payload.get("value_calibration", calibration)
    if not config.forever and config.episodes < start:
        raise ValueError("--episodes cannot be less than the completed episode count")
    # Invalid weights/configurations must not turn a completed run into a
    # misleading 'running' entry or append a false resumed_at timestamp.
    store = RunStore(resume or directory, kind="train", config=asdict(config), resume=bool(resume))
    store.manifest["config"] = asdict(config)
    store.manifest["resume_boundary"] = "completed_collection_batch; incomplete episodes are retained and restarted"
    store.manifest["trainer_pid"] = os.getpid()
    store.manifest["retention"] = {
        "enabled": config.forever, "checkpoints": config.checkpoint_retention,
        "keep_initial_checkpoint": True, "complete_episode_traces": config.episode_retention,
        "metrics": "append_only",
    }
    atomic_json(store.path / "manifest.json", store.manifest)
    # Never append a second header to a partially recorded episode on restart.
    # MC ignores these partials; the last checkpoint's RNG recreates the batch.
    for path in (store.path / "episodes").glob("*.jsonl") if (store.path / "episodes").exists() else []:
        if int(path.stem) >= start:
            destination = path.parent / "incomplete" / f"{path.stem}-{time.time_ns()}.jsonl"
            destination.parent.mkdir(parents=True, exist_ok=True)
            path.rename(destination)
    if resume:
        for filename in ("metrics.jsonl", "learning.jsonl", "validation.jsonl"):
            path = store.path / filename
            rows = read_jsonl(path)
            kept = [row for row in rows if row.get("episode", -1) < start]
            if len(kept) != len(rows):
                archive = store.path / "episodes" / "incomplete" / f"{path.stem}-{time.time_ns()}.jsonl"
                archive.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, archive)
                atomic_jsonl(path, kept)
    model.eval()
    overall = time.perf_counter()
    engine, engine_size, completed = None, 0, start
    current_episodes = []
    last_progress = 0.0

    def progress(phase, *, force=True):
        nonlocal last_progress
        now = time.perf_counter()
        if not force and now - last_progress < 1:
            return
        atomic_json(store.path / "progress.json", {
            "phase": phase, "completed_episodes": completed,
            "current_episodes": current_episodes, "updated_at": utc_now(),
            "forever": config.forever, "stop_requested": bool(stop_event.is_set()),
        })
        last_progress = now

    def save_checkpoint(count):
        store.manifest["completed_episodes"] = count
        store.checkpoint({"schema_version": 1, **model_payload(model), "optimizer_state": optimizer.state_dict(),
                          "train_config": asdict(config), "completed_episodes": count,
                          "numpy_rng": rng.bit_generator.state, "python_rng": random.getstate(),
                          "torch_rng": torch.get_rng_state(), "value_calibration": calibration})

    if not resume:
        save_checkpoint(completed)  # Even an interrupted first batch can be restarted.
    progress("starting")

    def teacher_callback(episode):
        epsilon = max(0.05, 0.3 * 0.99**episode)
        teacher = SampledPlanner(NeuralPolicy(model, seed=episode, exploration=epsilon),
                                 config=PlannerConfig(decision_ticks=config.decision_ticks,
                                                      use_value=bool(calibration.get("validated"))),
                                 seed=episode + config.seed)
        teacher_count, decision_count = 0, 0

        def collect(observation, decision, last_plan):
            nonlocal teacher_count, decision_count
            decision_count += 1
            progress("stopping" if stop_event.is_set() else "collecting", force=False)
            if stop_event.is_set():
                return None
            if not config.search or episode < config.warmup_episodes or teacher_count >= config.teacher_limit:
                return None
            teacher.belief.update(observation, last_plan)
            if decision_count % config.search_every:
                return None
            teacher.policy.hidden = decision.training["hidden"].detach().clone()
            teacher.last_plan = last_plan
            result = teacher.act(observation)
            decision.diagnostics["counterfactual"] = result.diagnostics
            decision.diagnostics["simulated_ticks"] = result.diagnostics.get("simulated_ticks", 0)
            teacher.last_plan = decision.plan
            if result.diagnostics.get("improved_reference"):
                teacher_count += 1
                return result.plan
            return None
        return collect

    try:
        while config.forever or completed < config.episodes:
            if stop_event.is_set():
                break
            batch_start = completed
            batch_size = config.workers if config.forever else min(config.workers, config.episodes - completed)
            episode_ids = list(range(batch_start, batch_start + batch_size))
            current_episodes = episode_ids
            progress("collecting")
            seeds, policies, epsilons = [], [], []
            for episode in episode_ids:
                seeds.append(int(rng.integers(1, 2**62)))
                epsilon = max(0.05, 0.3 * 0.99**episode)
                epsilons.append(epsilon)
                policies.append(NeuralPolicy(model, seed=int(rng.integers(2**32)), exploration=epsilon))
            if engine is not None and engine_size != len(policies):
                engine.close()
                engine = None
            metrics, traces, engine = play_batch(
                policies, seeds=seeds, decision_ticks=config.decision_ticks, max_ticks=config.max_ticks,
                store=store, episodes=episode_ids, callbacks=[teacher_callback(episode) for episode in episode_ids],
                engine=engine)
            engine_size = len(policies)
            progress("stopping" if stop_event.is_set() else "optimizing")
            for episode, metric, trace, epsilon in zip(episode_ids, metrics, traces, epsilons):
                update = fit_episode(model, optimizer, trace, terminal=metric["terminal"])
                calibration = {"validated": False, "reason": "weights_updated_since_validation"}
                if not stop_event.is_set() and config.validation_every \
                        and (episode + 1) % config.validation_every == 0:
                    calibration = calibrate_value(model, config, stop_event=stop_event)
                    store.append("validation.jsonl", {"episode": episode, **calibration})
                store.append("learning.jsonl", {"episode": episode, "score": metric["score"],
                                                "exploration": epsilon, "wall_seconds": time.perf_counter() - overall,
                                                "value_calibration": calibration, **update})
                print(f"episode={episode + 1} score={metric['score']:g} terminal={metric['terminal']} "
                      f"updates={update['optimizer_steps']} teachers={update['teacher_samples']}", flush=True)
            next_completed = batch_start + len(policies)
            progress("checkpointing")
            save_checkpoint(next_completed)
            completed = next_completed
            current_episodes = []
            _retain_heavy_artifacts(store, config, completed)
            atomic_json(store.path / "batch.json", {"start_episode": batch_start,
                        "completed_episodes": completed, "size": batch_size, "updated_at": utc_now()})
        graceful = bool(stop_event.is_set()) and (config.forever or completed < config.episodes)
        progress("stopped" if graceful else "completed")
        store.finish("interrupted" if graceful else "completed", completed_episodes=completed,
                     graceful_stop=graceful, stop_reason="requested" if graceful else None)
    except KeyboardInterrupt:
        # A signal may land just after the atomic replace in checkpoint(). The
        # file, rather than an in-memory counter, is the commit authority.
        committed = torch.load(store.path / "checkpoint.pt", map_location="cpu", weights_only=True)
        completed = committed["completed_episodes"]
        progress("interrupted")
        store.finish("interrupted", completed_episodes=completed, graceful_stop=False,
                     stop_reason="forced_interrupt")
        raise
    except Exception as error:
        progress("failed")
        store.finish("failed", error=str(error), completed_episodes=completed)
        raise
    finally:
        if engine is not None:
            engine.close()
    return store.path
