"""Run independent public searches with one CPU policy snapshot per collection."""

import multiprocessing as mp
import os
import sys
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, replace

import numpy as np
import torch

from minimetro_agent.policy.london_search import evaluate_search, prepare_search

from .london_mps_encoder import RolloutEncoder

FULL_PROBABILITY = 0.25


def pressure_crossing(before, after):
    previous = {s["id"]: s["pressure"] for s in before}
    return any(previous.get(s["id"], 0) < 0.6 <= s["pressure"] for s in after)


def fast_search(frame, crossing, seed, iteration, slot, step):
    if frame.offers or crossing:
        return False
    stream = np.random.default_rng([seed, 0x504352, iteration, slot, step])
    return bool(stream.random() >= FULL_PROBABILITY)


_actor = None
_snapshot = None
_generation = -1


def _initialize(snapshot, workers):
    global _snapshot
    os.environ.setdefault("RAYON_NUM_THREADS", str(workers))
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    _snapshot = snapshot


def _load_actor(generation):
    global _actor, _generation
    if _generation != generation:
        # Shared storage has different alignment on macOS, which changes BLAS
        # rounding. Use ordinary CPU weights for inference, once per collection.
        if _actor is None:
            _actor = deepcopy(_snapshot)
        else:
            _actor.load_state_dict(_snapshot.state_dict())
        _generation = generation
    return _actor


def _evaluate(root, config, generation):
    return evaluate_search(_load_actor(generation), root, config)


def _plan(actor, request, config, temperature, compact):
    root = prepare_search(actor, *request, temperature=temperature, compact=compact)
    return evaluate_search(actor, root, config)


def _plan_remote(request, config, generation, temperature, compact):
    actor = _load_actor(generation)
    if actor.training != compact:
        actor.train(compact)
    frame = request[0]
    result = _plan(actor, request, config, temperature, compact)
    return (result, frame.memory[-1].hidden, frame.legal if compact else None, frame.rail_features)


def _submit_remote(pool, request, config, temperature, compact):
    frame, history, *args = request
    # Only the preceding GRU state is needed for an incremental forward pass.
    # The owner keeps the full differentiable window for later replay.
    memory = frame.memory
    if len(memory) > 2 and memory[-2].hidden is not None:
        memory = memory[-2:]
    payload = (replace(frame, memory=memory), replace(history, memory=()), *args)
    future: Future = Future()

    def receive(done):
        if not future.set_running_or_notify_cancel():
            return
        try:
            result, hidden, legal, features = done.result()
            frame.memory[-1].hidden = hidden
            if compact:
                frame.legal = legal
                frame.rail_features = features
        except BaseException as exc:
            future.set_exception(exc)
        else:
            future.set_result(result)

    remote = pool.executor.submit(
        _plan_remote, payload, config, pool.generation, temperature, compact
    )
    remote.add_done_callback(receive)
    return future


@dataclass
class _Workers:
    executor: ProcessPoolExecutor | ThreadPoolExecutor
    processes: int
    snapshot: torch.nn.Module
    generation: int = 0


def _can_spawn():
    if mp.current_process().daemon:
        return False
    # Python reopens the entry script under spawn. Stdin has no file to reopen.
    main = sys.modules["__main__"]
    path = getattr(main, "__file__", None)
    return path is None or main.__spec__ is not None or os.path.isfile(path)


@contextmanager
def search_workers(model, config, games, *, reuse=None, streaming=False):
    processes = min(4, games, config.workers // 2) if config else 0
    if config and config.workers >= 4:
        if streaming:
            # Each free process can start another city immediately. Bound the
            # number of resident PyTorch actors independently of simulator threads.
            processes = min(6, games, config.workers)
        elif games >= 4 and games % 4 == 0:
            processes = 4
    if processes < 2 or any(m._forward_hooks or m._forward_pre_hooks for m in model.modules()):
        yield None
        return
    encoder = model.update_encoder
    if encoder is not None:
        if not isinstance(encoder, RolloutEncoder) or not model.config.get("control_version"):
            yield None
            return
        # Search threads share the single device copy owned by this rollout.
        processes = min(6, processes)
        with (
            encoder.parallel(),
            ThreadPoolExecutor(processes, thread_name_prefix="london-search") as threads,
        ):
            yield _Workers(threads, processes, model)
        return
    if not _can_spawn():
        yield None
        return
    if reuse is not None and reuse.processes <= config.workers:
        # Every search from the preceding collection has joined. Copy the new
        # weights into the same storage mapped by the workers before submitting.
        reuse.snapshot.load_state_dict(model.state_dict())
        reuse.generation += 1
        yield reuse
        return
    actor = deepcopy(model).eval().requires_grad_(False).share_memory()
    with ProcessPoolExecutor(
        processes,
        mp_context=mp.get_context("spawn"),
        initializer=_initialize,
        initargs=(actor, config.workers // processes),
    ) as executor:
        yield _Workers(executor, processes, actor)


def submit_search(model, request, config, pool, remaining, *, temperature, compact):
    if pool is None or remaining == 1:
        choice: Future = Future()
        choice.set_result(_plan(model, request, config, temperature, compact))
        return choice
    active = min(pool.processes, remaining)
    local = replace(config, workers=config.workers // active)
    if isinstance(pool.executor, ThreadPoolExecutor):
        return pool.executor.submit(_plan, model, request, local, temperature, compact)
    if (
        isinstance(pool.executor, ProcessPoolExecutor)
        and model.config.get("self_play")
        and request[0].memory
    ):
        return _submit_remote(pool, request, local, temperature, compact)
    root = prepare_search(model, *request, temperature=temperature, compact=compact)
    return pool.executor.submit(_evaluate, root, local, pool.generation)


def search_batch(model, requests, config, pool, *, temperature, compact):
    futures = (
        submit_search(
            model, request, config, pool, len(requests), temperature=temperature, compact=compact
        )
        for request in requests
    )
    for future in list(futures) if pool is not None else futures:
        yield future.result()
