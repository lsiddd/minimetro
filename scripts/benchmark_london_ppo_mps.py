"""Compare the complete PPO update on CPU and Apple Metal using fixed, naturally collected actions."""

import argparse
import hashlib
import json
import platform
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from minimetro_agent.learning.london_mps_encoder import MpsPpoEncoder
from minimetro_agent.policy.loading import model_config
from train_london_attention import play, update


def benchmark(checkpoint, repeats):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = SimpleNamespace(
        workers=1,
        gamma=0.988,
        shaping=1.0,
        scale=5.0,
        branches=0,
        interval=saved["interval"],
        iterations=1,
        train_temperature=1.0,
        mini=128,
        epochs=4,
        lam=0.95,
        clip=0.18,
        entropy=0.012,
    )

    def model():
        actor = model_config({"architecture_version": 15, **saved["config"]}).model()
        actor.load_state_dict(saved["model"])
        return actor.train()

    actor = model()
    torch.manual_seed(3977)
    games, records = play(actor, [850199, 850198], config, True, compact=True)
    if not all(r["terminal"] for r in records) or min(map(len, games)) < 64:
        raise ValueError("expected two complete games with at least 64 decisions each")
    # Both natural endings last 64 decisions. Terminal GAE uses exactly the original suffix.
    batch = [episode[-64:] for episode in games]
    del games
    order = ("cpu", "mps")
    samples = {device: [] for device in order}
    warmup = {}
    epochs = {}
    for index in range(repeats + 1):
        for device in order if index % 2 == 0 else reversed(order):
            actor = model()
            optimizer = torch.optim.AdamW(actor.parameters(), lr=0.00035, weight_decay=1e-4)
            scope = MpsPpoEncoder(actor).updates() if device == "mps" else nullcontext()
            if device == "mps":
                torch.mps.synchronize()
            start = perf_counter()
            with scope:
                stats = update(actor, optimizer, batch, config, np.random.default_rng(23871))
            if device == "mps":
                torch.mps.synchronize()
            elapsed = perf_counter() - start
            if index == 0:
                warmup[device] = elapsed
                epochs[device] = stats["epochs"]
            else:
                samples[device].append(elapsed)
            if stats["epochs"] != epochs[device] or stats["samples"] != config.mini:
                raise ValueError("PPO output differs between repetitions")
    if epochs["cpu"] != epochs["mps"]:
        raise ValueError("devices processed different numbers of epochs")
    return {
        "pytorch": str(torch.__version__),
        "platform": platform.platform(),
        "metal_device": getattr(torch.backends.mps, "get_name", lambda: "Apple Metal")(),
        "threads": torch.get_num_threads(),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "terminal_scores": {r["seed"]: r["score"] for r in records},
        "first_use_seconds": warmup,
        "epochs": epochs,
        "wall_seconds": samples,
        "median_seconds": {k: median(v) for k, v in samples.items()},
        "ratio_of_medians": median(samples["cpu"]) / median(samples["mps"]),
        "paired_mps_wins": sum(c > g for c, g in zip(samples["cpu"], samples["mps"])),
        "terminal_decisions_per_game": 64,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(json.dumps(benchmark(args.checkpoint, args.repeats), indent=2))
