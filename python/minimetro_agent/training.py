"""On-policy Monte Carlo warm-up and counterfactual policy distillation."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import random
import shutil
import statistics
import time

import numpy as np
import torch

from .actions import action_key, catalog, preview
from .episodes import play_batch, play_episode
from .model import ModelConfig, NeuralPolicy, ObjectPolicyValue, model_payload
from .planner import PlannerConfig, SampledPlanner
from .runs import RunStore, atomic_json, atomic_jsonl, read_jsonl


@dataclass
class TrainConfig:
    episodes: int = 50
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


def calibrate_value(model, config, *, seeds=(910001, 910002, 910003, 910004)):
    errors, zero_errors, constant_errors, targets = [], [], [], []
    completed = 0
    for seed in seeds:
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


def train(config: TrainConfig, *, directory=None, resume=None):
    torch.set_num_threads(config.threads)
    random.seed(config.seed)
    np.random.seed(config.seed % 2**32)
    torch.manual_seed(config.seed)
    payload = None
    if resume:
        payload = torch.load(Path(resume) / "checkpoint.pt", map_location="cpu", weights_only=True)
        old_config = payload["train_config"]
        for key, value in asdict(config).items():
            if key != "episodes" and old_config.get(key) != value:
                raise ValueError(f"resume config differs at {key}; preserve it or start a new run")
        if config.episodes < payload["completed_episodes"]:
            raise ValueError("--episodes cannot be less than the completed episode count")
    store = RunStore(resume or directory, kind="train", config=asdict(config), resume=bool(resume))
    model = ObjectPolicyValue(ModelConfig(width=config.width))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    start = 0
    rng = np.random.default_rng(config.seed)
    calibration = {"validated": False, "reason": "no_holdout_validation_yet"}
    if resume:
        model.load_state_dict(payload["model_state"])
        optimizer.load_state_dict(payload["optimizer_state"])
        start = payload["completed_episodes"]
        rng.bit_generator.state = payload["numpy_rng"]
        random.setstate(payload["python_rng"])
        torch.set_rng_state(payload["torch_rng"])
        calibration = payload.get("value_calibration", calibration)
    if config.episodes < start:
        raise ValueError("--episodes cannot be less than the completed episode count")
    store.manifest["config"] = asdict(config)
    store.manifest["resume_boundary"] = "completed_collection_batch; incomplete episodes are retained and restarted"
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

    def save_checkpoint():
        store.checkpoint({"schema_version": 1, **model_payload(model), "optimizer_state": optimizer.state_dict(),
                          "train_config": asdict(config), "completed_episodes": completed,
                          "numpy_rng": rng.bit_generator.state, "python_rng": random.getstate(),
                          "torch_rng": torch.get_rng_state(), "value_calibration": calibration})

    if not resume:
        save_checkpoint()  # Even an interrupted first batch can be restarted.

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
            if not config.search or episode < config.warmup_episodes:
                return None
            teacher.belief.update(observation, last_plan)
            if decision_count % config.search_every or teacher_count >= config.teacher_limit:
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
        for batch_start in range(start, config.episodes, config.workers):
            episode_ids = list(range(batch_start, min(config.episodes, batch_start + config.workers)))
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
            for episode, metric, trace, epsilon in zip(episode_ids, metrics, traces, epsilons):
                update = fit_episode(model, optimizer, trace, terminal=metric["terminal"])
                calibration = {"validated": False, "reason": "weights_updated_since_validation"}
                if config.validation_every and (episode + 1) % config.validation_every == 0:
                    calibration = calibrate_value(model, config)
                    store.append("validation.jsonl", {"episode": episode, **calibration})
                store.append("learning.jsonl", {"episode": episode, "score": metric["score"],
                                                "exploration": epsilon, "wall_seconds": time.perf_counter() - overall,
                                                "value_calibration": calibration, **update})
                print(f"episode={episode + 1} score={metric['score']:g} terminal={metric['terminal']} "
                      f"updates={update['optimizer_steps']} teachers={update['teacher_samples']}", flush=True)
            completed = batch_start + len(policies)
            save_checkpoint()
        store.finish(completed_episodes=completed)
    except KeyboardInterrupt:
        store.finish("interrupted", completed_episodes=completed)
        raise
    except Exception as error:
        store.finish("failed", error=str(error), completed_episodes=completed)
        raise
    finally:
        if engine is not None:
            engine.close()
    return store.path
