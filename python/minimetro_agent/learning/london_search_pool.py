"""Run independent public searches with one CPU policy snapshot per collection."""

import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace

import torch

from minimetro_agent.policy.london_search import evaluate_search, prepare_search

_actor = None


def _initialize(actor, workers):
    global _actor
    os.environ.setdefault("RAYON_NUM_THREADS", str(workers))
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    _actor = actor


def _evaluate(root, config):
    return evaluate_search(_actor, root, config)


@contextmanager
def search_workers(model, config, games):
    processes = min(4, games, config.workers // 2) if config else 0
    # Device rollout has a live encoder installed on the caller. Its weights
    # and execution context must stay in that process.
    if processes < 2 or model.update_encoder is not None:
        yield None
        return
    local = replace(config, workers=config.workers // processes)
    actor = deepcopy(model).requires_grad_(False).share_memory()
    with ProcessPoolExecutor(
        processes,
        mp_context=mp.get_context("spawn"),
        initializer=_initialize,
        initargs=(actor, local.workers),
    ) as executor:
        yield executor, local


def search_batch(model, requests, config, pool, *, temperature, compact):
    def prepare(request):
        frame, history, rng = request
        return prepare_search(model, frame, history, rng, temperature=temperature, compact=compact)

    if pool is None or len(requests) == 1:
        for request in requests:
            yield evaluate_search(model, prepare(request), config)
        return

    executor, local = pool
    # Submit each city as soon as its replay data is ready, then collect in
    # episode order. Each request owns a fresh, per-decision random stream.
    futures = [executor.submit(_evaluate, prepare(request), local) for request in requests]
    for future in futures:
        yield future.result()
