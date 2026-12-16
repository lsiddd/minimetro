"""Train an opening policy using the realized return of a learned, frozen continuation."""

import argparse
import hashlib
import os
import statistics
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from minimetro_agent.policy.london_attention import LondonAttention
from minimetro_agent.policy.london_endgame import LondonEndgameAttention
from train_london_attention import atomic_json, play, update


def digest(state):
    checksum = hashlib.sha256()
    for key, value in sorted(state.items()):
        checksum.update(key.encode() + b"\0" + value.detach().contiguous().numpy().tobytes())
    return checksum.hexdigest()


def frozen_suffix_digest(policy):
    return digest({k: v for k, v in policy.state_dict().items() if not k.startswith("opening.")})


class OpeningCollector:
    """Batch both policies on fresh cities. Each samples at its own behavior temperature."""

    def __init__(self, policy, late_temperature):
        self.policy = policy
        self.late_temperature = late_temperature

    def decide(self, frames, *, behavior_temperature):
        early, late = self.policy.phases(frames)
        parts = []
        for indices, actor, temp in (
            (early, self.policy.opening, behavior_temperature),
            (late, self.policy, self.late_temperature),
        ):
            if indices:
                selected = [frames[i] for i in indices]
                # Bypass the stage dispatcher. This stage has already been selected.
                parts.append(LondonAttention.decide(actor, selected, behavior_temperature=temp))
        order = torch.as_tensor(early + late).argsort()
        return tuple(torch.cat(column)[order] for column in zip(*parts))


def opening_returns(episodes, rows, cutoff, early_loss_cost, scale):
    """Give the final opening action its realized discounted continuation return."""
    openings = []
    for ep, row in zip(episodes, rows, strict=True):
        if not ep or not row["terminal"] or row["start_tick"] != 0 or ep[-1][-1] != 0:
            raise ValueError("expected a fresh complete game with a terminal transition")
        split = next((i for i, t in enumerate(ep) if t[0].public["score"] >= cutoff), len(ep))
        opening = ep[:split]
        if not opening:
            raise ValueError("the opening stage must start from the reset")
        continuation = 0.0
        for _, _, _, _, reward, discount in reversed(ep[split:]):
            continuation = reward + discount * continuation
        f, a, logp, v, r, d = opening[-1]
        # A terminal loss before the handoff is still on-policy training data.
        penalty = early_loss_cost / scale if row["score"] < cutoff else 0
        opening[-1] = f, a, logp, v, r + d * continuation - penalty, 0.0
        openings.append(opening)
        row.update(
            opening_decisions=len(opening),
            handoff_tick_score=(
                [ep[split][0].public["tick"], ep[split][0].public["score"]]
                if split < len(ep)
                else None
            ),
            discounted_suffix_return=continuation,
            early_loss_penalty_raw=penalty * scale,
        )
    return openings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--iterations", type=int, default=64)
    parser.add_argument("--games", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--cutoff", type=int, default=180)
    parser.add_argument("--seed", type=int, default=274011291)
    parser.add_argument("--interval", type=int, default=65)
    parser.add_argument("--early-loss-cost", type=float, default=80)
    args = parser.parse_args()
    d = args.output
    d.mkdir(parents=True, exist_ok=False)
    if min(args.iterations, args.games, args.cutoff, args.interval) < 1:
        raise ValueError("invalid opening or training budget")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    state = torch.load(args.parent, map_location="cpu", weights_only=True)
    c = SimpleNamespace(
        workers=args.workers,
        interval=args.interval,
        eval_temperature=0.3,
        policy_rng=362983,
        gamma=0.995,
        lam=0.973,
        shaping=1.0,
        scale=5.0,
        branches=0,
        endgame_score=0,
        train_temperature=0.74,
        epochs=3,
        mini=128,
        clip=0.14,
        entropy=0.009,
    )
    cfg = {**state["config"], "legality": True}
    net = LondonEndgameAttention(**cfg, endgame_score=args.cutoff)
    net.transfer_spatial_weights(state["model"])
    net.requires_grad_(False)
    net.opening.requires_grad_(True)
    opt = torch.optim.AdamW(net.opening.parameters(), lr=0.00012)
    source = frozen_suffix_digest(net)
    if source != digest(state["model"]):
        raise ValueError("frozen continuation differs from parent")
    dev = list(range(850001, 850007))
    cfg_numbers = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    atomic_json(
        d / "protocol.json",
        dict(
            requested=cfg_numbers,
            train=vars(c),
            learning_rate=0.00012,
            node_features="public only",
            parent_sha256=hashlib.sha256(args.parent.read_bytes()).hexdigest(),
            frozen_suffix_sha256=source,
            config=net.config,
            rules=6,
            train_seed_range=[4_000_000, 2**40],
            dev=dev,
            broader_dev=list(range(850001, 850017)),
            evaluation="From a reset until natural loss, independent policy RNG reset each game, raw deliveries. Screen at updates 0, 2, 6, 12 and every 12 thereafter, then the remaining ten cities for a screen above its baseline.",
            training="Fresh unique cities. The opening samples from the trainable policy. Past the public score cutoff the parent samples at 0.3. Its realized discounted return goes to the handoff action. Only opening timesteps enter PPO. Terminal losses below the cutoff incur the stated cost during training.",
        ),
    )

    def save(path, k):
        tmp = path.with_suffix(".tmp")
        torch.save(
            dict(
                model=net.state_dict(),
                config=net.config,
                architecture="london_attention_v1",
                rules=6,
                interval=c.interval,
                iteration=k,
                evaluation_temperature=0.3,
                evaluation_rng=c.policy_rng,
            ),
            tmp,
        )
        os.replace(tmp, path)

    def evaluate(k, seeds):
        _, rows = play(net, seeds, c, False)
        name = f"dev-{k:04d}{'-holdout' if seeds[0] != dev[0] else ''}.json"
        atomic_json(d / name, {"mean": statistics.mean(r["score"] for r in rows), "episodes": rows})
        print(name, [r["score"] for r in rows], flush=True)
        return rows

    save(d / "initial.pt", 0)
    base = evaluate(0, dev)
    best = statistics.mean(r["score"] for r in base)
    train_actor = OpeningCollector(net, c.eval_temperature)
    seen = set()
    for k in range(1, args.iterations + 1):
        seeds = []
        while len(seeds) < args.games:
            city = int(rng.integers(4_000_000, 2**40))
            if city not in seen:
                seeds.append(city)
                seen.add(city)
        eps, rows = play(train_actor, seeds, c, True)
        eps = opening_returns(eps, rows, args.cutoff, args.early_loss_cost, c.scale)
        metrics = update(net.opening, opt, eps, c, rng)
        assert all(x > 0 for x in metrics["policy_gradient_qkv"])
        assert frozen_suffix_digest(net) == source
        save(d / "last.pt", k)
        atomic_json(
            d / f"update-{k:04d}.json",
            dict(
                iteration=k, train=rows, ppo=metrics, unchanged_suffix=source, unique_maps=len(seen)
            ),
        )
        print(
            f"update {k} opening actions={metrics['samples']} train={statistics.mean(r['score'] for r in rows):.2f} qkv={metrics['policy_gradient_qkv']}",
            flush=True,
        )
        if k in (2, 6) or k % 12 == 0 or k == args.iterations:
            screened = evaluate(k, dev)
            score = statistics.mean(r["score"] for r in screened)
            if score > best:
                best = score
                save(d / "best.pt", k)
                held = evaluate(k, list(range(850007, 850017)))
                broad = statistics.mean(r["score"] for r in screened + held)
                print("16-map development mean", broad, flush=True)


if __name__ == "__main__":
    main()
