"""Refine actual Transformer matrices using raw returns from fresh London Normal games."""

import argparse
import hashlib
import json
import multiprocessing as mp
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from minimetro_agent.engine.native import native_module
from minimetro_agent.learning.london_weight_search import (
    directions,
    install,
    sample_population,
    select_parents,
    trajectory_directions,
)
from minimetro_agent.policy.london_attention import (
    History,
    LondonAttention,
    frame,
    frozen_decisions,
    to_plan,
)

PARENT = None
MODEL = None
BASIS = None


def setup(path, trajectory_reference=None):
    global PARENT, MODEL, BASIS
    torch.set_num_threads(1)
    PARENT = torch.load(path, map_location="cpu", weights_only=True)
    if (PARENT["architecture"], PARENT["rules"]) != ("london_attention_v1", 6) or any(
        PARENT["config"].get(k) for k in ("temporal", "links")
    ):
        raise ValueError("expected a spatial London PPO attention checkpoint under rules v6")
    MODEL = LondonAttention(**PARENT["config"]).eval()
    MODEL.load_state_dict(PARENT["model"])
    BASIS = directions(MODEL)
    if trajectory_reference is not None:
        previous = torch.load(trajectory_reference, map_location="cpu", weights_only=True)
        if previous["config"] != PARENT["config"] or previous["rules"] != PARENT["rules"]:
            raise ValueError("incompatible PPO reference")
        BASIS.extend(trajectory_directions(PARENT["model"], previous["model"]))


def score(job):
    vector, seeds, temperature, interval, policy_rng = job
    install(MODEL, PARENT["model"], BASIS, vector)
    env = native_module().SimBatch(seeds, 1, "London")
    obs = env.observe_objects()
    live = list(range(len(seeds)))
    histories = [History() for _ in seeds]
    streams = [np.random.default_rng(policy_rng) for _ in seeds]
    try:
        while live:
            inputs = [frame(obs[i], histories[i]) for i in live]
            u = np.asarray([streams[i].random(6) for i in live])
            acts = frozen_decisions(MODEL, inputs, u, temperature, actions_only=True)[0].tolist()
            plans = [to_plan(obs[i], a) for i, a in zip(live, acts)]
            r = env.step_active(live, plans, [interval] * len(live))
            keep = []
            for j, i in enumerate(live):
                n = r["observations"][j]
                if r["truncated"][j] or n["tick"] >= 1_000_000:
                    raise ValueError("truncated game")
                histories[i].observe(obs[i]["tick"], plans[j], r["outcomes"][j]["accepted"])
                obs[i] = n
                if not n["terminal"]:
                    keep.append(i)
            live = keep
    finally:
        env.close()
    return [o["score"] for o in obs]


def record(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--generations", type=int, default=24)
    ap.add_argument("--population", type=int, default=10)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--dev", type=int, default=6)
    ap.add_argument("--train-cities", type=int, default=2)
    ap.add_argument("--seed", type=int, default=60237193)
    ap.add_argument("--policy-rng", type=int, default=362983)
    ap.add_argument("--interval", type=int)
    ap.add_argument("--initial-std", type=float, default=0.6)
    ap.add_argument("--trajectory-reference", type=Path)
    c = ap.parse_args()
    if not (1 <= c.dev <= 16 and c.train_cities >= 2 and c.initial_std > 0 and c.temperature >= 0):
        ap.error("invalid development size, number of training cities, spread or temperature")
    setup(c.input, c.trajectory_reference)
    interval = PARENT["interval"] if c.interval is None else c.interval
    if interval <= 0:
        ap.error("the command interval must be positive")
    out = c.output
    out.mkdir(parents=True, exist_ok=False)
    n = len(BASIS)
    mean, std = np.zeros(n), np.full(n, c.initial_std)
    rng = np.random.default_rng(c.seed)
    dev = list(range(850001, 850001 + c.dev))
    start = time.monotonic()
    record(
        out / "protocol.json",
        dict(
            parent_sha256=hashlib.sha256(c.input.read_bytes()).hexdigest(),
            parent_update=PARENT["iteration"],
            ppo_trajectory_reference_sha256=(
                hashlib.sha256(c.trajectory_reference.read_bytes()).hexdigest()
                if c.trajectory_reference
                else None
            ),
            dimension=n,
            weights_changed=[name for name, _ in BASIS],
            temperature=c.temperature,
            policy_rng=c.policy_rng,
            train_rng=c.seed,
            development=dev,
            interval=interval,
            train_cities=c.train_cities,
            population=c.population,
            rules=6,
            torch=torch.__version__,
            binding_sha256=hashlib.sha256(Path(native_module().__file__).read_bytes()).hexdigest(),
            evaluation="one complete London Normal game per city, raw deliveries, no demonstrations",
        ),
    )

    def job(x, cities):
        return x, cities, c.temperature, interval, c.policy_rng

    with mp.get_context("spawn").Pool(
        c.workers, initializer=setup, initargs=(c.input, c.trajectory_reference)
    ) as pool:
        base = pool.apply(score, (job(mean, dev),))
        best = statistics.mean(base)
        print("parent", best, base, flush=True)
        for k in range(1, c.generations + 1):
            pop = sample_population(rng, mean, std, c.population)
            cities = rng.integers(4_000_000, 2**40, size=c.train_cities).tolist()
            scores = np.array(pool.map(score, [job(x, cities) for x in [*pop, mean]]))
            ids, mean, std = select_parents(scores[:-1], pop, mean, std)
            row = dict(
                update=k,
                seeds=cities,
                scores=scores.tolist(),
                parameters=pop.tolist(),
                center=mean.tolist(),
                sigma=std.tolist(),
                elites=ids.tolist(),
            )
            if k == 1 or k % 2 == 0:
                candidates = (mean, pop[ids[0]])
                validation = pool.map(score, [job(x, dev) for x in candidates])
                j = int(np.argmax(np.mean(validation, axis=1)))
                val = statistics.mean(validation[j])
                row["development_scores"] = validation
                if val > best:
                    best = val
                    install(MODEL, PARENT["model"], BASIS, candidates[j])
                    p = out / f"best-g{k:03}.pt"
                    torch.save(
                        dict(
                            PARENT,
                            model=MODEL.state_dict(),
                            evolution_update=k,
                            evaluation_temperature=c.temperature,
                            evaluation_rng=c.policy_rng,
                            interval=interval,
                        ),
                        p,
                    )
                    record(
                        out / "selection.json",
                        dict(
                            model=p.name,
                            mean=best,
                            scores=validation[j],
                            vector=candidates[j].tolist(),
                        ),
                    )
            record(out / f"g{k:03}.json", row)
            print(
                f"g={k} training_candidate={scores[:-1].mean(1).max():.1f} center={scores[-1].mean():.1f} best_dev={best:.1f} wall={time.monotonic() - start:.0f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
