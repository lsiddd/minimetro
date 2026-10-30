"""Recurrent policy/value learning and counterfactual policy distillation."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
import json
import hashlib
import io
import math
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
from .budget import collection_limits
from .episodes import option_safe_prefixes, play_batch
from .model import ModelConfig, NeuralPolicy, ObjectPolicyValue, build_model, model_payload
from .native import default_worker_count
from .planner import PlannerConfig, SampledPlanner, continuation_value_valid
from .ppo import fit_batch, teacher_sample_count
from .runs import RunStore, atomic_json, atomic_jsonl, read_jsonl, utc_now

EXECUTION_CONFIG_FIELDS = frozenset({"threads", "simulation_workers", "scenario_workers",
                                     "catalog_workers", "compile_model", "lazy_inference"})


@dataclass
class TrainConfig:
    episodes: int = 50
    forever: bool = False
    training_tick_budget: int | None = None
    seed: int = 42
    decision_ticks: int = 60
    max_ticks: int = 36000
    learning_rate: float = 0.0003
    warmup_episodes: int = 10
    search: bool = False
    search_every: int = 8
    teacher_limit: int = 3
    width: int = 64
    graph_layers: int = 2
    threads: int = 1
    compile_model: bool = False
    lazy_inference: bool = True
    catalog_workers: int = 1
    workers: int = field(default_factory=lambda: 4 * default_worker_count())
    simulation_workers: int = field(default_factory=default_worker_count)
    scenario_workers: int = field(default_factory=default_worker_count)
    validation_every: int = 32
    checkpoint_retention: int = 5
    episode_retention: int = 100
    algorithm: str = "ppo"
    architecture_version: int | None = None
    actor_distribution: str = "hierarchical"
    q_lambda: float = 0.95
    q_trace: str = "peng"
    q_epochs: int = 4
    q_epsilon_start: float = 1.0
    q_epsilon_end: float = 0.05
    q_epsilon_decay_decisions: int = 100000
    q_weight_decay: float = 0.01
    ppo_epochs: int = 4
    sequence_length: int = 32
    minibatch_size: int = 128
    burn_in: int = 8
    gamma: float = 1.0
    shaping_coefficient: float = 1.0
    gae_lambda: float = 0.97
    clip_ratio: float = 0.2
    target_kl: float = 0.02
    value_coefficient: float = 0.5
    entropy_coefficient: float = 0.005
    teacher_coefficient: float = 0.1
    initial_checkpoint: str | None = None
    replay_capacity: int = 128
    replay_sources: list[str] = field(default_factory=list)
    auxiliary_updates: int = 2
    auxiliary_batch_size: int = 16
    prediction_coefficient: float = 0.1
    teacher_budget_ticks: int = 180000
    teacher_candidates: int = 6
    teacher_particles: int = 4
    reanalysis_roots: int = 1
    validation_episodes: int = 8
    validation_mode: str = "stochastic"

    def __post_init__(self):
        if self.training_tick_budget is not None:
            if type(self.training_tick_budget) is not int or self.training_tick_budget < 1:
                raise ValueError("training_tick_budget must be a positive integer or None")
            self.forever = False
        if self.training_tick_budget is None and not self.forever and self.episodes < 1:
            raise ValueError("episodes must be positive for a finite training run")
        if min(self.workers, self.simulation_workers, self.scenario_workers,
               self.threads, self.catalog_workers, self.decision_ticks, self.max_ticks,
               self.checkpoint_retention, self.episode_retention) < 1:
            raise ValueError("worker, tick and retention budgets must be positive")
        if self.learning_rate <= 0 or min(self.warmup_episodes, self.validation_every) < 0:
            raise ValueError("invalid learning rate, warmup or validation interval")
        if self.algorithm not in {"ppo", "legacy", "hybrid", "pqn"}:
            raise ValueError("algorithm must be ppo, legacy, hybrid or pqn")
        supported = {"legacy": {2}, "ppo": {3}, "hybrid": {4, 5}, "pqn": {6}}
        if self.architecture_version is not None and (
                type(self.architecture_version) is not int or self.architecture_version not in supported[self.algorithm]):
            raise ValueError(f"architecture_version={self.architecture_version!r} is not supported by {self.algorithm}")
        if self.actor_distribution not in ("hierarchical", "joint"):
            raise ValueError("actor_distribution must be hierarchical or joint")
        if self.actor_distribution == "joint":
            if self.resolved_architecture_version not in {4, 5}:
                raise ValueError("joint actor_distribution requires architecture_version=4 or 5")
            if self.lazy_inference:
                raise ValueError("joint actor_distribution requires lazy_inference=False; score the full catalog")
        if self.resolved_architecture_version == 5 and (self.auxiliary_updates != 0 or self.search):
            raise ValueError("architecture_version=5 requires auxiliary_updates=0 and search=False")
        if self.algorithm == "pqn" and (self.gamma != 1.0 or self.shaping_coefficient != 0.0
                or self.search or self.auxiliary_updates != 0 or self.teacher_coefficient != 0.0
                or self.replay_sources):
            raise ValueError("pqn requires gamma=1, shaping_coefficient=0, search=False, "
                             "auxiliary_updates=0, teacher_coefficient=0 and empty replay_sources")
        if not all(math.isfinite(value) for value in (
                self.q_lambda, self.q_epsilon_start, self.q_epsilon_end, self.q_weight_decay)) \
                or not 0 <= self.q_lambda <= 1 or not 0 <= self.q_epsilon_end <= self.q_epsilon_start <= 1 \
                or self.q_weight_decay < 0 or self.q_trace not in {"peng", "watkins"} \
                or type(self.q_epochs) is not int or self.q_epochs < 1 \
                or type(self.q_epsilon_decay_decisions) is not int or self.q_epsilon_decay_decisions < 1:
            raise ValueError("invalid PQN lambda, trace, epochs, epsilon schedule or weight decay")
        if self.graph_layers < 0 or self.replay_capacity < 4 or self.auxiliary_updates < 0 \
                or min(self.auxiliary_batch_size, self.teacher_particles, self.validation_episodes,
                       self.teacher_candidates, self.search_every, self.teacher_limit) < 1 \
                or self.teacher_candidates < 2 or self.teacher_candidates * self.teacher_particles > 256 \
                or min(self.reanalysis_roots, self.teacher_budget_ticks, self.prediction_coefficient) < 0:
            raise ValueError("invalid representation, replay or teacher budgets")
        if self.validation_mode not in {"stochastic", "deterministic", "both"}:
            raise ValueError("invalid validation mode")
        if self.replay_sources and self.algorithm != "hybrid":
            raise ValueError("historical replay is supported by the hybrid learner only")
        if min(self.ppo_epochs, self.sequence_length, self.minibatch_size) < 1 or self.burn_in < 0:
            raise ValueError("PPO sequence and minibatch budgets must be positive; burn-in cannot be negative")
        if not 0 < self.gamma <= 1 or not 0 <= self.gae_lambda <= 1 \
                or not 0 < self.clip_ratio < 1 or self.target_kl <= 0 \
                or min(self.value_coefficient, self.entropy_coefficient, self.teacher_coefficient) < 0:
            raise ValueError("invalid PPO discount, clipping or loss coefficients")
        if not all(math.isfinite(value) for value in (self.learning_rate, self.gamma, self.gae_lambda,
                   self.clip_ratio, self.target_kl, self.value_coefficient,
                   self.entropy_coefficient, self.teacher_coefficient, self.prediction_coefficient,
                   self.shaping_coefficient)) or self.shaping_coefficient < 0:
            raise ValueError("training coefficients must be finite and shaping_coefficient must be nonnegative")

    @property
    def resolved_architecture_version(self):
        return (self.architecture_version if self.architecture_version is not None
                else {"legacy": 2, "ppo": 3, "hybrid": 4, "pqn": 6}[self.algorithm])


def _policy_for_model(model, **kwargs):
    # Keep policy dispatch beside the model implementation, including Q policies.
    from .model import policy_for_model
    return policy_for_model(model, **kwargs)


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


def fit_episode(model, optimizer, trace, *, terminal, bootstrap_value=None):
    if not trace:
        return {"optimizer_steps": 0, "value_samples": 0, "teacher_samples": 0}
    # A technical horizon is not a defeat. Its tail is estimated by the frozen
    # collector policy, before any optimizer updates in this collection batch.
    # Partial/interrupted trajectories without that estimate remain excluded
    # from policy/value targets; independent teacher labels are still usable.
    has_returns = terminal or bootstrap_value is not None
    if bootstrap_value is not None and not math.isfinite(bootstrap_value):
        raise ValueError("bootstrap_value must be finite")
    if not has_returns and not any(item.get("teacher") for item in trace):
        return {"optimizer_steps": 0, "value_samples": 0, "teacher_samples": 0,
                "update_skipped": "episode_truncated_without_bootstrap"}
    returns = []
    if has_returns:
        running = 0.0 if terminal else float(bootstrap_value)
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
        terms = []
        if has_returns:
            observations = [item["observation"] for item in chunk]
            training = [item["decision"].training for item in chunk]
            # Graphs at different times are independent. Encode the whole chunk
            # in one tensor pass, then unroll only the recurrent memory in time.
            encoded = model.encode_batch(observations)
            hidden = training[0]["hidden"].detach()
            sequence = []
            for pooled in encoded[2].split(1):
                hidden = model.memory(pooled, hidden)
                sequence.append(hidden)
            logits, values = model.score_batch(
                observations, [item["catalog"] for item in training], encoded, torch.cat(sequence))
            padded = torch.nn.utils.rnn.pad_sequence(logits, batch_first=True, padding_value=-torch.inf)
            probabilities = torch.softmax(padded, dim=1)
            lengths = values.new_tensor([len(row) for row in logits]).unsqueeze(1)
            mask = torch.arange(padded.shape[1], device=values.device).unsqueeze(0) < lengths
            epsilon = values.new_tensor([item["exploration"] for item in training]).unsqueeze(1)
            priors = torch.nn.utils.rnn.pad_sequence(
                [model.exploration_prior(item["catalog"]) for item in training], batch_first=True)
            mixture = (1 - epsilon) * probabilities + epsilon * priors
            indices = torch.tensor([item["action_index"] for item in training], device=values.device)
            log_probability = mixture[torch.arange(len(chunk), device=values.device), indices].clamp_min(1e-9).log()
            targets = values.new_tensor(returns[offset:offset + len(chunk)])
            scale = model.return_scale.detach()
            advantages = ((targets - values.detach()) / scale).clamp(-10, 10)
            entropy = -(mixture * mixture.clamp_min(1e-9).log()).sum(dim=1)
            terms.extend((-log_probability * advantages
                          + 0.5 * ((values - targets) / scale).square() - 0.01 * entropy).unbind())
        for item in chunk:
            training = item["decision"].training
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
                            teacher_logits.unsqueeze(0), torch.tensor([match], device=teacher_logits.device)))
                        teachers += 1
                    current = preview(current, action)
        if not terms:
            continue
        loss = torch.stack(terms).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
        steps += 1
    model.eval()
    return {"optimizer_steps": steps, "value_samples": len(trace) if has_returns else 0,
            "teacher_samples": teachers, "loss": statistics.fmean(losses) if losses else None,
            "return_estimator": "monte_carlo" if terminal else "bootstrapped" if has_returns else "teacher_only",
            "bootstrap_value": 0.0 if terminal else bootstrap_value,
            "return_target_mean": statistics.fmean(returns) if returns else None}


def _calibration_episodes(model, config, seeds, stop_event, deterministic):
    """Reuse native owners and batch inference across independent held-out games."""
    engine, size = None, 0
    try:
        for start in range(0, len(seeds), config.workers):
            if stop_event is not None and stop_event.is_set():
                break
            selected = seeds[start:start + config.workers]
            if engine is not None and size != len(selected):
                engine.close()
                engine = None
            metrics, traces, engine = play_batch(
                [_policy_for_model(model, seed=seed, exploration=0.0, retain_inputs=False)
                 for seed in selected], seeds=selected,
                decision_ticks=config.decision_ticks, max_ticks=config.max_ticks,
                deterministic=deterministic, engine=engine, simulation_workers=config.simulation_workers,
                retain_inputs=False, catalog_workers=config.catalog_workers)
            size = len(selected)
            yield from zip(metrics, traces)
    finally:
        if engine is not None:
            engine.close()


def _calibrate_value(model, config, *, seeds, stop_event=None, deterministic=False):
    errors, zero_errors, constant_errors, targets = [], [], [], []
    scores, decisions, refused = [], 0, 0
    completed = 0
    for metrics, trace in _calibration_episodes(model, config, seeds, stop_event, deterministic):
        scores.append(metrics["score"])
        decisions += metrics["decisions"]
        refused += metrics["rejected_decisions"]
        if not metrics["terminal"]:
            continue
        completed += 1
        running = 0.0
        from .ppo import transition_reward
        for item in reversed(trace):
            duration = item.get("executed_ticks", config.decision_ticks) / config.decision_ticks
            running = transition_reward(item, config) + config.gamma ** duration * running
            predicted = item["decision"].diagnostics["value"]
            errors.append((predicted - running) ** 2)
            zero_errors.append(running ** 2)
            constant_errors.append((float(model.return_scale) - running) ** 2)
            targets.append(running)
    rmse = statistics.fmean(errors) ** 0.5 if errors else None
    zero_rmse = statistics.fmean(zero_errors) ** 0.5 if zero_errors else None
    constant_rmse = statistics.fmean(constant_errors) ** 0.5 if constant_errors else None
    # A game that reaches the technical horizon completed its score@H
    # evaluation, but supplies no uncensored return for value calibration.
    evaluation_complete = bool(seeds) and len(scores) == len(seeds)
    all_terminal = evaluation_complete and completed == len(seeds)
    return {"validated": all_terminal and bool(errors) and rmse < 0.8 * min(zero_rmse, constant_rmse),
            "completed_episodes": completed, "seeds": list(seeds), "samples": len(errors),
            "evaluated_episodes": len(scores), "terminal_episodes": completed,
            "censored_episodes": len(scores) - completed,
            "evaluation_complete": evaluation_complete,
            "rmse": rmse, "zero_predictor_rmse": zero_rmse,
            "constant_predictor_rmse": constant_rmse,
            "mean_return": statistics.fmean(targets) if targets else None,
            "mean_score": statistics.fmean(scores) if scores else None,
            "median_score": statistics.median(scores) if scores else None,
            "score_std": statistics.pstdev(scores) if scores else None,
            "selection_score": statistics.fmean(scores) - 0.25 * statistics.pstdev(scores)
            if evaluation_complete else None,
            "selection_metric": "score_at_horizon", "score_horizon_ticks": config.max_ticks,
            "selection_statistic": "mean_minus_0.25_std",
            "scores": scores, "rejected_fraction": refused / max(1, decisions),
            "deterministic": deterministic,
            "gamma": config.gamma, "decision_ticks": config.decision_ticks,
            "exploration": 0.0,
            "purpose": "validation_only_not_final_test"}


def calibrate_value(model, config, *, seeds=None, stop_event=None):
    seeds = tuple(range(910001, 910001 + config.validation_episodes)) if seeds is None else tuple(seeds)
    deterministic = config.validation_mode in {"deterministic", "both"}
    result = _calibrate_value(model, config, seeds=seeds, stop_event=stop_event, deterministic=deterministic)
    if config.validation_mode == "both" and not (stop_event is not None and stop_event.is_set()):
        result["stochastic"] = _calibrate_value(model, config, seeds=seeds, stop_event=stop_event)
    return result


def train(config: TrainConfig, *, directory=None, resume=None, stop_event=None, allow_source_change=False):
    """Train continuously or to a finite target, committing complete batches.

    A supplied event is controlled by the caller. Otherwise the first SIGINT or
    SIGTERM requests a graceful batch boundary; a second signal forces an exit
    with the last atomic checkpoint intact.
    """
    if resume and directory and Path(resume).resolve() != Path(directory).resolve():
        raise ValueError("--run-dir and --resume refer to different runs")
    if allow_source_change and not resume:
        raise ValueError("--allow-source-change requires --resume")
    if resume or directory:
        destination = Path(resume or directory)
    else:
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        destination = Path("artifacts/agents/runs") / f"{stamp}-{uuid.uuid4().hex[:8]}"
    external_event = stop_event is not None
    stop_event = stop_event if external_event else threading.Event()
    with _exclusive_training_directory(destination) as destination:
        with _managed_stop_signals(stop_event, not external_event):
            return _train_owned(config, directory=destination, resume=resume, stop_event=stop_event,
                                allow_source_change=allow_source_change)


def _train_owned(config: TrainConfig, *, directory, resume, stop_event, allow_source_change=False):
    if not resume and (Path(directory) / "manifest.json").exists():
        raise ValueError(f"run already exists: {directory}; use --resume")
    torch.set_num_threads(config.threads)
    random.seed(config.seed)
    np.random.seed(config.seed % 2**32)
    torch.manual_seed(config.seed)
    payload = None
    initialization = None
    execution_changes = {}
    if resume:
        payload = torch.load(Path(resume) / "checkpoint.pt", map_location="cpu", weights_only=True)
        if payload.get("schema_version") != 1:
            raise ValueError("unsupported training checkpoint")
        old_config = payload["train_config"]
        defaults = {**asdict(TrainConfig()), "algorithm": "legacy", "lazy_inference": False}
        for key, value in asdict(config).items():
            previous = old_config.get(key, defaults[key])
            if key == "architecture_version":
                # An explicit declaration of the existing default is compatible
                # with old checkpoints; changing the effective version is not.
                previous = (previous if previous is not None else
                            {"legacy": 2, "ppo": 3, "hybrid": 4, "pqn": 6}[old_config.get("algorithm", "legacy")])
                value = config.resolved_architecture_version
            if key == "training_tick_budget":
                if value is not None and previous is not None and value < previous:
                    raise ValueError("training_tick_budget cannot be reduced when resuming a run")
                if previous != value:
                    execution_changes[key] = {"before": previous, "after": value}
            elif key == "max_ticks":
                if value < previous:
                    raise ValueError("max_ticks cannot be reduced when resuming a run")
                if previous != value:
                    execution_changes[key] = {"before": previous, "after": value}
            elif key in EXECUTION_CONFIG_FIELDS and previous != value:
                execution_changes[key] = {"before": previous, "after": value}
            elif key not in {"episodes", "forever", "checkpoint_retention", "episode_retention"} and previous != value:
                raise ValueError(f"resume config differs at {key}; preserve it or start a new run")
        if config.training_tick_budget is not None:
            prior_ledger = payload.get("learning_ledger")
            if not isinstance(prior_ledger, dict) or prior_ledger.get("prior_usage_unknown", True):
                raise ValueError("training_tick_budget requires a known prior consumed-tick ledger")
            consumed = prior_ledger.get("consumed_ticks")
            if type(consumed) is not int or consumed < 0:
                raise ValueError("training_tick_budget requires a valid consumed-tick ledger")
            if consumed > config.training_tick_budget:
                raise ValueError("training_tick_budget cannot be below already consumed ticks")
        if config.training_tick_budget is None and not config.forever and config.episodes < payload["completed_episodes"]:
            raise ValueError("--episodes cannot be less than the completed episode count")
    elif config.initial_checkpoint:
        source = Path(config.initial_checkpoint).resolve()
        source_bytes = source.read_bytes()
        payload = torch.load(io.BytesIO(source_bytes), map_location="cpu", weights_only=True)
        if payload.get("schema_version") != 1 or "model_state" not in payload:
            raise ValueError("unsupported initial policy checkpoint")
        initialization = {"checkpoint": str(source), "sha256": hashlib.sha256(source_bytes).hexdigest(),
                          "completed_episodes": payload.get("completed_episodes"),
                          "optimizer": "fresh", "rng": "fresh_from_training_seed"}
    architecture = config.resolved_architecture_version
    model_config = (ModelConfig.from_checkpoint(payload.get("model_config", {}))
                    if payload else ModelConfig(width=config.width, graph_layers=config.graph_layers,
                                                architecture_version=architecture,
                                                shaping_coefficient=config.shaping_coefficient,
                                                actor_distribution=config.actor_distribution))
    if model_config.architecture_version != architecture:
        raise ValueError("checkpoint model architecture_version differs from training config; "
                         "changing architecture requires a new run with matching initialization")
    if model_config.shaping_coefficient != config.shaping_coefficient:
        raise ValueError("checkpoint model shaping_coefficient differs from training config")
    if model_config.actor_distribution != config.actor_distribution:
        raise ValueError("checkpoint model actor_distribution differs from training config")
    if initialization and (model_config.width != config.width
                           or model_config.architecture_version != architecture
                           or model_config.graph_layers != config.graph_layers):
        raise ValueError("initial checkpoint must match model width and algorithm architecture")
    model = build_model(model_config)
    if model_config.architecture_version in {4, 5}:
        model.lazy_inference = config.lazy_inference
    if config.compile_model:
        if model_config.architecture_version not in {4, 5}:
            raise ValueError("compiled numerics require the hybrid transport model")
        model.compile_numerics()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                 **({"weight_decay": config.q_weight_decay} if config.algorithm == "pqn" else {}))
    start = 0
    rng = np.random.default_rng(config.seed)
    calibration = {"validated": False, "reason": "no_holdout_validation_yet"}
    best_validation = None
    replay = prediction_calibration = teacher_budget = None
    if config.algorithm == "hybrid":
        from .counterfactual import PredictionCalibration, TeacherBudget
        from .replay import DiverseReplay
        replay = DiverseReplay(Path(directory) / "replay", capacity=config.replay_capacity, seed=config.seed)
        prediction_calibration = PredictionCalibration()
        teacher_budget = TeacherBudget(0)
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
        best_validation = payload.get("best_validation")
        if replay is not None:
            replay.load_state_dict(payload["replay_state"])
            prediction_calibration.load_state_dict(payload.get("prediction_calibration", {}))
    elif initialization:
        model.load_state_dict(payload["model_state"])
    horizon_change = None
    if resume and "max_ticks" in execution_changes:
        horizon_change = {**execution_changes["max_ticks"],
                          "previous_value_calibration": calibration,
                          "previous_best_validation": best_validation}
        calibration = {"validated": False, "reason": "collection_horizon_extended",
                       "previous_horizon_ticks": horizon_change["before"],
                       "score_horizon_ticks": config.max_ticks}
        best_validation = None
    if replay is not None and not resume:
        for source in config.replay_sources:
            replay.import_run(source)
    if config.training_tick_budget is None and not config.forever and config.episodes < start:
        raise ValueError("--episodes cannot be less than the completed episode count")
    previous_ledger = payload.get("learning_ledger") if resume else None
    ledger = ({**previous_ledger} if previous_ledger is not None else {
        "schema_version": 1, "prior_completed_episodes": start, "prior_usage_unknown": bool(start),
        **dict.fromkeys(("consumed_ticks", "used_learning_ticks", "discarded_tail_ticks", "raw_decisions",
                        "used_learning_decisions", "discarded_tail_decisions", "collection_batches",
                        "skipped_learning_batches"), 0)})
    initial_ledger = dict(ledger)
    # Invalid weights/configurations must not turn a completed run into a
    # misleading 'running' entry or append a false resumed_at timestamp.
    store = RunStore(resume or directory, kind="train", config=asdict(config), resume=bool(resume),
                     allow_source_change=allow_source_change, resume_episode=start)
    store.manifest["config"] = asdict(config)
    store.manifest["resume_boundary"] = "completed_collection_batch; incomplete episodes are retained and restarted"
    store.manifest["learning_targets"] = "predictable option-safe prefixes; raw metrics retained for evaluation"
    store.manifest["trainer_pid"] = os.getpid()

    def complete_horizon_change(change):
        # The latest checkpoint is the commit authority. Only retire the old
        # literal best alias after the new-H checkpoint has been published.
        reference = change.get("previous_best_checkpoint")
        alias = store.path / "best.pt"
        if reference and alias.exists() and hashlib.sha256(alias.read_bytes()).hexdigest() == reference["sha256"]:
            alias.unlink()
        change["checkpoint_committed"] = True
        atomic_json(store.path / "manifest.json", store.manifest)

    pending_horizon = (store.manifest.get("horizon_changes") or [None])[-1]
    if resume and pending_horizon and pending_horizon.get("checkpoint_committed") is False:
        saved_horizon = payload["train_config"].get("max_ticks", defaults["max_ticks"])
        if pending_horizon["after"] == saved_horizon:
            complete_horizon_change(pending_horizon)
        elif horizon_change is None and pending_horizon["before"] == saved_horizon and best_validation is not None:
            # An interrupted metadata transition did not publish its checkpoint.
            # Resume the old checkpoint's selection evidence and preserved alias.
            store.manifest["best_validation"] = best_validation
            if (store.path / "best.pt").exists():
                store.manifest["best_checkpoint"] = "best.pt"
    if execution_changes:
        store.manifest.setdefault("execution_changes", []).append({
            "at": utc_now(), "completed_episodes": start, "changes": execution_changes})
    if horizon_change is not None:
        # Preserve old evaluation evidence and immutable checkpoint bytes before
        # changing the technical cutoff. Scores selected under different H are
        # not comparable, even though gamma/reward and lifetime objective match.
        archive = store.path / "horizon-history"
        archive.mkdir(exist_ok=True)
        suffix = f"horizon-{horizon_change['before']}-at-{start:06d}-{time.time_ns()}.pt"
        checkpoint_archive = archive / f"checkpoint-before-{suffix}"
        shutil.copyfile(store.path / "checkpoint.pt", checkpoint_archive)
        horizon_change["previous_checkpoint"] = {
            "path": str(checkpoint_archive.relative_to(store.path)),
            "sha256": hashlib.sha256(checkpoint_archive.read_bytes()).hexdigest()}
        previous_best = store.manifest.get("best_checkpoint")
        if previous_best is None and horizon_change["previous_best_validation"] is not None:
            previous_best = "best.pt"
        if previous_best is not None and (store.path / previous_best).exists():
            best_archive = archive / f"best-before-{suffix}"
            shutil.copyfile(store.path / previous_best, best_archive)
            horizon_change["previous_best_checkpoint"] = {
                "path": str(best_archive.relative_to(store.path)),
                "sha256": hashlib.sha256(best_archive.read_bytes()).hexdigest()}
        store.manifest.setdefault("horizon_changes", []).append({
            "at": utc_now(), "completed_episodes": start, "checkpoint_committed": False, **horizon_change})
        store.manifest.pop("best_checkpoint", None)
        store.manifest.pop("best_validation", None)
    if initialization:
        store.manifest["initialization"] = initialization
    store.manifest["execution"] = {
        "collection_episodes": config.workers, "simulation_workers": config.simulation_workers,
        "scenario_workers": config.scenario_workers, "torch_threads": config.threads,
        "catalog_workers": config.catalog_workers,
        "lazy_inference": bool(getattr(model, "lazy_inference", False)),
        "updates": "one learner after each frozen-policy collection batch",
        "algorithm": config.algorithm,
        "full_catalog_scoring": config.algorithm == "pqn",
        "training_tick_budget": config.training_tick_budget,
        "training_tick_budget_scope": "consumed collection ticks; excludes validation and planning",
    }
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
        for filename in ("metrics.jsonl", "learning.jsonl", "validation.jsonl", "performance.jsonl"):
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
    active_teachers = []
    scenario_pool = None
    if config.algorithm == "hybrid" and config.search:
        from .native import ScenarioPool
        scenario_pool = ScenarioPool(workers=config.scenario_workers)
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
            "training_tick_budget": config.training_tick_budget,
            "consumed_training_ticks": ledger["consumed_ticks"],
        })
        last_progress = now

    def save_checkpoint(count, *, horizon_transition=False):
        store.manifest["completed_episodes"] = count
        store.manifest["learning_ledger"] = dict(ledger)
        state = {"schema_version": 1, **model_payload(model), "optimizer_state": optimizer.state_dict(),
                          "train_config": asdict(config), "completed_episodes": count,
                          "numpy_rng": rng.bit_generator.state, "python_rng": random.getstate(),
                          "torch_rng": torch.get_rng_state(), "value_calibration": calibration,
                          "learning_ledger": dict(ledger),
                          "best_validation": best_validation,
                          **({"replay_state": replay.state_dict(),
                              "prediction_calibration": prediction_calibration.state_dict()}
                             if replay is not None else {})}
        if horizon_transition:
            # A metadata-only resume at the same episode must not overwrite the
            # old versioned checkpoint that an existing evaluation may cite.
            versioned = store.path / "checkpoints" / f"episode-{count:06d}-horizon-{config.max_ticks}.pt"
            versioned.parent.mkdir(exist_ok=True)
            temporary = versioned.with_suffix(".pt.tmp")
            torch.save(state, temporary)
            os.replace(temporary, versioned)
            temporary = store.path / "checkpoint.pt.tmp"
            shutil.copyfile(versioned, temporary)
            os.replace(temporary, store.path / "checkpoint.pt")
            store.manifest.update(checkpoint=str(versioned.relative_to(store.path)),
                                  checkpoint_sha256=hashlib.sha256(versioned.read_bytes()).hexdigest(),
                                  updated_at=utc_now())
            atomic_json(store.path / "manifest.json", store.manifest)
        else:
            store.checkpoint(state)

    def retain_best(count):
        temporary = store.path / "best.pt.tmp"
        shutil.copyfile(store.path / "checkpoint.pt", temporary)
        os.replace(temporary, store.path / "best.pt")
        store.manifest.update(best_checkpoint="best.pt", best_validation=best_validation)
        atomic_json(store.path / "manifest.json", store.manifest)

    def exploration(episode):
        if config.algorithm == "legacy":
            return max(0.05, 0.3 * 0.99**episode)
        return max(0.005, 0.05 * 0.999**episode)

    def has_training_work():
        if config.training_tick_budget is not None:
            return ledger["consumed_ticks"] < config.training_tick_budget
        return config.forever or completed < config.episodes

    if not resume:
        save_checkpoint(completed)  # Even an interrupted first batch can be restarted.
    elif horizon_change is not None:
        save_checkpoint(completed, horizon_transition=True)
        complete_horizon_change(store.manifest["horizon_changes"][-1])
    progress("starting")

    def teacher_callback(episode):
        if not config.search:
            def no_search(*_args):
                progress("stopping" if stop_event.is_set() else "collecting", force=False)
            return no_search
        epsilon = exploration(episode)
        if config.algorithm == "hybrid":
            from .counterfactual import CounterfactualTeacher
            teacher = CounterfactualTeacher(model, calibration=prediction_calibration, budget=teacher_budget,
                                            seed=episode + config.seed, workers=config.scenario_workers,
                                            candidates=config.teacher_candidates, particles=config.teacher_particles,
                                            decision_ticks=config.decision_ticks, policy_version=completed,
                                            use_value=continuation_value_valid(calibration, allow_discount=True),
                                            exploration=epsilon, gamma=config.gamma, stop_event=stop_event,
                                            pool=scenario_pool)
            active_teachers.append(teacher)
            count, decisions = 0, 0
            def compare(observation, decision, _last_plan):
                nonlocal count, decisions
                teacher.observe(observation)
                decisions += 1
                progress("stopping" if stop_event.is_set() else "collecting", force=False)
                if stop_event.is_set() or episode < config.warmup_episodes or count >= config.teacher_limit:
                    return None
                pressure = max((station.get("pressure", 0) for station in observation.get("stations", [])), default=0)
                event = bool(observation.get("upgrade_offers")) or (pressure >= .75 and decisions % 8 == 0)
                if decisions % config.search_every and not event:
                    return None
                result = teacher.compare(observation, decision)
                if result is not None:
                    count += 1
                return result
            return compare
        teacher = SampledPlanner(_policy_for_model(model, seed=episode, exploration=epsilon),
                                 config=PlannerConfig(decision_ticks=config.decision_ticks,
                                                      workers=config.scenario_workers,
                                                      use_value=continuation_value_valid(calibration)),
                                 seed=episode + config.seed)
        active_teachers.append(teacher)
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
        if not resume and config.validation_every and not stop_event.is_set():
            progress("validating")
            calibration = calibrate_value(model, config, stop_event=stop_event)
            store.append("validation.jsonl", {"episode": -1, **calibration})
            if calibration.get("selection_score") is not None:
                best_validation = {**calibration, "validation_episodes": calibration.get(
                    "evaluated_episodes", calibration.get("completed_episodes")),
                                   "completed_episodes": 0}
                save_checkpoint(0)
                retain_best(0)
        while has_training_work():
            if stop_event.is_set():
                break
            batch_start = completed
            batch_started = time.perf_counter()
            timing = {"reanalysis_seconds": 0.0, "replay_write_seconds": 0.0, "validation_seconds": 0.0}
            if config.algorithm == "hybrid":
                # Leave room for at least a short reanalysis when feasible. It
                # shares the total cap and receives unused collection credits.
                reanalysis_reserve = min(config.teacher_budget_ticks // 2,
                                         config.reanalysis_roots * config.teacher_candidates * config.teacher_particles * 720)
                teacher_budget = TeacherBudget(config.teacher_budget_ticks - reanalysis_reserve)
            remaining_ticks = (config.training_tick_budget - ledger["consumed_ticks"]
                               if config.training_tick_budget is not None else None)
            batch_size, collection_cap = collection_limits(
                workers=config.workers, episode_horizon=config.max_ticks, remaining_ticks=remaining_ticks,
                remaining_episodes=(config.episodes - completed
                                    if remaining_ticks is None and not config.forever else None))
            episode_ids = list(range(batch_start, batch_start + batch_size))
            current_episodes = episode_ids
            progress("collecting")
            seeds, policies, epsilons = [], [], []
            epsilon_clock = None
            if config.algorithm == "pqn":
                from .pqn import EpsilonClock
                epsilon_clock = EpsilonClock(config.q_epsilon_start, config.q_epsilon_end,
                                             config.q_epsilon_decay_decisions,
                                             decisions=ledger["raw_decisions"])
            for episode in episode_ids:
                seeds.append(int(rng.integers(1, 2**62)))
                epsilon = exploration(episode) if epsilon_clock is None else 0.0
                epsilons.append(epsilon)
                policies.append(_policy_for_model(model, seed=int(rng.integers(2**32)), exploration=epsilon,
                                                  exploration_clock=epsilon_clock))
            if engine is not None and engine_size != len(policies):
                engine.close()
                engine = None
            phase_started = time.perf_counter()
            metrics, traces, engine = play_batch(
                policies, seeds=seeds, decision_ticks=config.decision_ticks, max_ticks=collection_cap,
                store=store, episodes=episode_ids, callbacks=[teacher_callback(episode) for episode in episode_ids],
                engine=engine, simulation_workers=config.simulation_workers, catalog_workers=config.catalog_workers)
            timing["collection_seconds"] = time.perf_counter() - phase_started
            engine_size = len(policies)
            if remaining_ticks is not None and sum(metric["ticks"] for metric in metrics) > remaining_ticks:
                raise RuntimeError("collection exceeded the remaining training_tick_budget")
            if epsilon_clock is not None:
                raw_decisions = sum(len(trace) for trace in traces)
                if epsilon_clock.decisions - ledger["raw_decisions"] != raw_decisions:
                    raise RuntimeError("PQN exploration clock and collected decision ledger do not reconcile")
                epsilons = [statistics.fmean(item["decision"].training["exploration"] for item in trace)
                            if trace else None for trace in traces]
            for teacher, trace in zip(active_teachers, traces):
                if config.algorithm == "hybrid" and trace:
                    teacher.observe(trace[-1]["next_observation"])
            for teacher in active_teachers:
                teacher.close()
            active_teachers.clear()
            phase_started = time.perf_counter()
            learning_traces, learning_metrics, learning_usage = option_safe_prefixes(
                traces, metrics, cap=collection_cap, decision_ticks=config.decision_ticks, model=model)
            timing["prefix_filter_seconds"] = time.perf_counter() - phase_started
            eligible = [(trace, metric) for trace, metric in zip(learning_traces, learning_metrics) if trace]
            eligible_traces = [trace for trace, _ in eligible]
            eligible_metrics = [metric for _, metric in eligible]
            if config.algorithm == "hybrid":
                teacher_budget.remaining += reanalysis_reserve
            progress("stopping" if stop_event.is_set() else "optimizing")
            phase_started = time.perf_counter()
            if config.algorithm in {"ppo", "hybrid", "pqn"}:
                if not eligible:
                    # No replay-only auxiliary update at a collection boundary
                    # with no valid fresh decision. Empty GRU anchors are invalid.
                    batch_update = {"algorithm": config.algorithm, "optimizer_steps": 0,
                                    "value_samples": 0, "teacher_samples": 0, "auxiliary_steps": 0,
                                    "update_skipped": "no_complete_option_prefix"}
                    if replay is not None:
                        batch_update.update(counterfactual_ticks=teacher_budget.spent,
                                            teacher_diagnostics=teacher_budget.diagnostics(), reanalysis_roots=0,
                                            prediction_calibration=prediction_calibration.state_dict())
                elif config.algorithm == "hybrid":
                    from .hybrid import fit_hybrid, replay_memory
                    from .counterfactual import CounterfactualTeacher
                    extra_teachers = []
                    if config.search and completed >= config.warmup_episodes and not stop_event.is_set():
                        for archived, index in replay.sample(config.reanalysis_roots):
                            policy = _policy_for_model(model, seed=int(rng.integers(2**32)))
                            policy.hidden = replay_memory(model, archived, index)
                            root = archived["rows"][index]
                            policy.context = root["context"]
                            decision = policy.act(root["observation"])
                            teacher = CounterfactualTeacher(model, calibration=prediction_calibration, budget=teacher_budget,
                                                            seed=int(rng.integers(2**32)), workers=config.scenario_workers,
                                                            candidates=config.teacher_candidates, particles=config.teacher_particles,
                                                            decision_ticks=config.decision_ticks, policy_version=completed,
                                                            use_value=continuation_value_valid(calibration, allow_discount=True),
                                                            gamma=config.gamma, stop_event=stop_event, pool=scenario_pool,
                                                            source="reanalysis")
                            try:
                                label = teacher.compare(root["observation"], decision)
                                if label:
                                    extra_teachers.append({"observation": root["observation"], "decision": decision,
                                                           "teacher": label, "replay_episode": archived, "replay_index": index})
                            finally:
                                teacher.close()
                    timing["reanalysis_seconds"] = time.perf_counter() - phase_started
                    phase_started = time.perf_counter()
                    for trace, metric in zip(eligible_traces, eligible_metrics):
                        replay.add(trace, metric, policy_version=completed)
                    timing["replay_write_seconds"] = time.perf_counter() - phase_started
                    phase_started = time.perf_counter()
                    batch_update = fit_hybrid(model, optimizer, eligible_traces, eligible_metrics, config, replay,
                                             extra_teachers=extra_teachers)
                    batch_update.update(counterfactual_ticks=teacher_budget.spent,
                                        teacher_diagnostics=teacher_budget.diagnostics(),
                                        reanalysis_roots=len(extra_teachers),
                                        prediction_calibration=prediction_calibration.state_dict())
                elif config.algorithm == "pqn":
                    from .pqn import fit_q_batch
                    batch_update = fit_q_batch(model, optimizer, eligible_traces, eligible_metrics, config)
                else:
                    batch_update = fit_batch(model, optimizer, eligible_traces, eligible_metrics, config)
                updates = [{**batch_update, "update_scope": "collection_batch",
                            "batch_optimizer_steps": batch_update["optimizer_steps"],
                            "optimizer_steps": batch_update["optimizer_steps"] if index == 0 else 0,
                            "value_samples": len(trace) if metric["terminal"] or metric.get("bootstrap_value") is not None else 0,
                            "teacher_samples": sum(teacher_sample_count(item) for item in trace)}
                           for index, (trace, metric) in enumerate(zip(learning_traces, learning_metrics))]
                print(f"batch={batch_start + 1}:{batch_start + len(traces)} "
                      f"mean_score={statistics.fmean(metric['score'] for metric in metrics):.1f} "
                      f"updates={batch_update['optimizer_steps']} kl={batch_update.get('approx_kl')}", flush=True)
            else:
                updates = [fit_episode(model, optimizer, trace, terminal=metric["terminal"],
                                       bootstrap_value=metric.get("bootstrap_value"))
                           for trace, metric in zip(learning_traces, learning_metrics)]
            timing["learner_seconds"] = time.perf_counter() - phase_started
            for name in ("consumed_ticks", "used_learning_ticks", "discarded_tail_ticks", "raw_decisions",
                         "used_learning_decisions", "discarded_tail_decisions"):
                ledger[name] += learning_usage[name]
            ledger["collection_batches"] += 1
            ledger["skipped_learning_batches"] += int(not eligible)
            if config.training_tick_budget is not None and ledger["consumed_ticks"] > config.training_tick_budget:
                raise RuntimeError("collection exceeded the training_tick_budget")
            if remaining_ticks is not None and learning_usage["consumed_ticks"] <= 0:
                raise RuntimeError("collection must consume at least one real training tick")
            if ledger["used_learning_ticks"] + ledger["discarded_tail_ticks"] != ledger["consumed_ticks"]:
                raise RuntimeError("consumed and retained learning tick ledgers do not reconcile")
            if any(update.get("optimizer_steps", 0) for update in updates):
                calibration = {"validated": False, "reason": "weights_updated_since_validation"}
            next_completed = batch_start + len(policies)
            improved = False
            if not stop_event.is_set() and config.validation_every \
                    and next_completed // config.validation_every > batch_start // config.validation_every:
                progress("validating")
                phase_started = time.perf_counter()
                calibration = calibrate_value(model, config, stop_event=stop_event)
                timing["validation_seconds"] = time.perf_counter() - phase_started
                store.append("validation.jsonl", {"episode": next_completed - 1, **calibration})
                score = calibration.get("selection_score")
                if score is not None and (best_validation is None or score > best_validation["selection_score"]):
                    best_validation = {**calibration, "validation_episodes": calibration.get(
                        "evaluated_episodes", calibration.get("completed_episodes")),
                                       "completed_episodes": next_completed}
                    improved = True
                if score is not None:
                    print(f"validation episode={next_completed} mean={calibration['mean_score']:.1f} "
                          f"std={calibration['score_std']:.1f} best={best_validation['mean_score']:.1f}", flush=True)
            for episode, metric, trace, epsilon, update, usage in zip(
                    episode_ids, metrics, traces, epsilons, updates, learning_usage["episodes"]):
                store.append("learning.jsonl", {"episode": episode, "score": metric["score"],
                                                "exploration": epsilon, "wall_seconds": time.perf_counter() - overall,
                                                "batch_start": batch_start, "batch_size": batch_size,
                                                "value_calibration": calibration, "learning_usage": usage,
                                                "learning_metric_scope": "option-safe prefix; score is raw collected score",
                                                **update})
                print(f"episode={episode + 1} score={metric['score']:g} terminal={metric['terminal']} "
                      f"batch_updates={update.get('batch_optimizer_steps', update['optimizer_steps'])} "
                      f"teachers={update['teacher_samples']}", flush=True)
            progress("checkpointing")
            phase_started = time.perf_counter()
            save_checkpoint(next_completed)
            if improved:
                retain_best(next_completed)
            completed = next_completed
            current_episodes = []
            _retain_heavy_artifacts(store, config, completed)
            timing["checkpoint_seconds"] = time.perf_counter() - phase_started
            timing["batch_seconds"] = time.perf_counter() - batch_started
            ticks = sum(metric["ticks"] for metric in metrics)
            decisions = sum(len(trace) for trace in traces)
            counterfactual_ticks = (teacher_budget.spent if config.algorithm == "hybrid"
                                    else sum(metric.get("planning_ticks", 0) for metric in metrics))
            performance = {"episode": completed - 1, "batch_start": batch_start,
                           "batch_size": batch_size, "updated_at": utc_now(), **timing,
                           "collection_cap_ticks": collection_cap,
                           "nominal_episode_horizon_ticks": config.max_ticks,
                           "training_tick_budget": config.training_tick_budget,
                           "environment_ticks": ticks, "decisions": decisions,
                           **{name: learning_usage[name] for name in (
                               "consumed_ticks", "used_learning_ticks", "discarded_tail_ticks", "raw_decisions",
                               "used_learning_decisions", "discarded_tail_decisions")},
                           "learning_ledger": dict(ledger),
                           "learning_target_scope": learning_usage["scope"],
                           "counterfactual_ticks": counterfactual_ticks,
                           "training_and_counterfactual_ticks": ticks + counterfactual_ticks,
                           "simulation_ledger_scope": "collection_and_teacher_excludes_validation_games",
                           "episodes_per_minute": 60 * batch_size / max(timing["batch_seconds"], 1e-9),
                           "collection_ticks_per_second": ticks / max(timing["collection_seconds"], 1e-9),
                           "collection_timing": metrics[0].get("collection_timing", {})}
            store.append("performance.jsonl", performance)
            print(f"performance episodes/min={performance['episodes_per_minute']:.2f} "
                  f"collect={timing['collection_seconds']:.1f}s learn={timing['learner_seconds']:.1f}s "
                  f"validate={timing['validation_seconds']:.1f}s", flush=True)
            atomic_json(store.path / "batch.json", {"start_episode": batch_start,
                        "completed_episodes": completed, "size": batch_size, "updated_at": utc_now()})
        graceful = bool(stop_event.is_set()) and has_training_work()
        progress("stopped" if graceful else "completed")
        store.finish("interrupted" if graceful else "completed", completed_episodes=completed,
                     graceful_stop=graceful, stop_reason="requested" if graceful else None)
    except KeyboardInterrupt:
        # A signal may land just after the atomic replace in checkpoint(). The
        # file, rather than an in-memory counter, is the commit authority.
        committed = torch.load(store.path / "checkpoint.pt", map_location="cpu", weights_only=True)
        completed = committed["completed_episodes"]
        ledger.clear()
        ledger.update(committed.get("learning_ledger", initial_ledger))
        store.manifest["learning_ledger"] = dict(ledger)
        progress("interrupted")
        store.finish("interrupted", completed_episodes=completed, graceful_stop=False,
                     stop_reason="forced_interrupt")
        raise
    except Exception as error:
        progress("failed")
        store.finish("failed", error=str(error), completed_episodes=completed)
        raise
    finally:
        for teacher in active_teachers:
            teacher.close()
        if scenario_pool is not None:
            scenario_pool.close()
        if engine is not None:
            engine.close()
    return store.path
