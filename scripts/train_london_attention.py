"""On-policy PPO for a randomly initialized attention actor in the corrected London simulator."""

import argparse
import hashlib
import json
import os
import random
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from minimetro_agent.engine.native import native_module
from minimetro_agent.learning.london_branches import branch_advantages
from minimetro_agent.policy.london_attention import (
    History,
    LondonAttention,
    frame,
    frozen_decisions,
    potential,
    to_plan,
)
from torch.nn import functional as F


def atomic_json(p, v):
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(v, indent=2) + "\n")
    os.replace(tmp, p)


def play(net, seeds, c, training, extras=None):
    batch = native_module().SimBatch([int(s) for s in seeds], c.workers, "London")
    obs = batch.observe_objects()
    active = list(range(len(obs)))
    H = [History() for _ in obs]
    seq = [[] for _ in obs]
    result = [None] * len(obs)
    counts = [Counter() for _ in obs]
    bad = [0] * len(obs)
    cached = {i: frame(o, H[i]) for i, o in enumerate(obs)}
    temp = getattr(c, "eval_temperature", 0.0) or 0.0
    streams = (
        [np.random.default_rng(getattr(c, "policy_rng", 362983)) for _ in seeds]
        if not training and temp
        else None
    )
    decision = 0
    try:
        while active:
            fs = [cached[i] for i in active]
            if training and c.branches and decision % c.branch_every == 0:
                expanded = branch_advantages(
                    net, batch, active, obs, H, fs, c, (sum(seeds) + decision * 16777619) % (2**63)
                )
                extras.extend(expanded)
            decision += 1
            with torch.no_grad():
                u = np.asarray([streams[i].random(6) for i in active]) if streams else None
                if training:
                    act, prob, val, _ = net.decide(fs)
                else:
                    act = frozen_decisions(net, fs, u, temp, actions_only=True)[0]
            acts = act.tolist()
            plans = [to_plan(obs[i], a) for i, a in zip(active, acts)]
            res = batch.step_active(active, plans, [c.interval] * len(active))
            assert res["indices"] == active
            keep = []
            for j, (i, f, a, p) in enumerate(zip(active, fs, acts, plans)):
                n = res["observations"][j]
                ok = res["outcomes"][j]["accepted"]
                elapsed = res["executed_ticks"][j]
                assert (
                    n["tick"] < 1_000_000
                    and (elapsed or n["upgrade_offers"] or n["terminal"])
                    and not res["truncated"][j]
                )
                assert n["score"] - obs[i]["score"] == res["rewards"][j]
                counts[i][a[0]] += 1
                bad[i] += int(not ok)
                H[i].observe(obs[i]["tick"], p, ok)
                nf = frame(n, H[i])
                discount = c.gamma ** (elapsed / c.interval) if not n["terminal"] else 0.0
                if training:
                    reward = (
                        res["rewards"][j] + c.shaping * (discount * potential(nf) - potential(f))
                    ) / c.scale
                    seq[i].append((f, a, prob[j].item(), val[j].item(), reward, discount))
                obs[i] = n
                cached[i] = nf
                if n["terminal"]:
                    result[i] = dict(
                        seed=int(seeds[i]),
                        score=n["score"],
                        ticks=n["tick"],
                        terminal=True,
                        decisions=sum(counts[i].values()),
                        refusals=bad[i],
                        families=dict(counts[i]),
                    )
                else:
                    keep.append(i)
            active = keep
    finally:
        batch.close()
    return seq, result


def update(net, opt, eps, c, rng, extras=()):
    flat = []
    aa = []
    targets = []
    for ep in eps:
        nxt_v = acc = 0.0
        reverse = []
        for f, a, p, v, r, disc in reversed(ep):
            acc = r + disc * nxt_v - v + disc * c.lam * acc
            nxt_v = v
            reverse.append((f, a, p, acc, acc + v))
        for f, a, p, adv, ret in reversed(reverse):
            flat.append((f, a, p))
            aa.append(adv)
            targets.append(ret)
    aa = torch.tensor(aa, dtype=torch.float)
    aa = (aa - aa.mean()) / aa.std(unbiased=False).clamp_min(0.00001)
    main_samples = len(flat)
    if extras:
        branch_aa = torch.tensor([v[3] for v in extras], dtype=torch.float)
        # Each set of leave-one-out advantages has zero mean by construction.
        aa = torch.cat((aa, branch_aa / branch_aa.std(unbiased=False).clamp_min(0.10)))
        for f, a, p, _, target in extras:
            flat.append((f, a, p))
            targets.append(target)
    targets = torch.tensor(targets, dtype=torch.float)
    order = np.arange(len(flat))
    W = net.blocks[0].attention.in_proj_weight
    previous = W.detach().clone()
    kls = []
    losses = []
    pg_att = None
    for epoch in range(c.epochs):
        rng.shuffle(order)
        e = []
        for start in range(0, len(order), c.mini):
            ix = order[start : start + c.mini]
            fs = [flat[i][0] for i in ix]
            actions = [flat[i][1] for i in ix]
            old = torch.tensor([flat[i][2] for i in ix])
            _, lp, v, ent = net.decide(fs, actions)
            ratio = (lp - old).exp()
            adv = aa[ix]
            objective = -torch.minimum(
                adv * ratio, adv * ratio.clamp(1 - c.clip, 1 + c.clip)
            ).mean()
            if pg_att is None:
                q, k, values = torch.autograd.grad(objective, W, retain_graph=True)[0].chunk(3)
                pg_att = [float(y.norm().detach()) for y in (q, k, values)]
            loss = objective + 0.45 * F.smooth_l1_loss(v, targets[ix]) - c.entropy * ent.mean()
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite PPO loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.65, error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                e.append(((ratio - 1) - (lp - old)).mean().item())
                losses.append(float(loss.detach()))
        kls.append(float(np.mean(e)))
        if kls[-1] > 0.042:
            break
    return dict(
        samples=len(flat),
        main_samples=main_samples,
        branch_samples=len(extras),
        loss=float(np.mean(losses)),
        approx_kl=kls,
        policy_gradient_qkv=pg_att,
        attention_weight_change=float((W.detach() - previous).norm()),
        epochs=len(kls),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--eval", type=str)
    ap.add_argument("--load", type=Path)
    for key, value in dict(
        seed=701339,
        width=64,
        heads=4,
        depth=2,
        iterations=220,
        games=8,
        workers=4,
        interval=100,
        epochs=4,
        mini=128,
        dev_count=6,
        dev_every=8,
    ).items():
        ap.add_argument("--" + key.replace("_", "-"), type=int, default=value)
    for key, value in dict(
        lr=0.00035, clip=0.18, entropy=0.012, gamma=0.988, lam=0.95, scale=5.0, shaping=1.0
    ).items():
        ap.add_argument("--" + key, type=float, default=value)
    ap.add_argument("--legality", action="store_true")
    ap.add_argument(
        "--ppo-mps-encoder",
        action="store_true",
        help="use Apple Metal for full spatial PPO minibatches; keep collection, Adam and evaluation on CPU",
    )
    ap.add_argument("--eval-temperature", type=float)
    ap.add_argument("--policy-rng", type=int)
    ap.add_argument("--branches", type=int, default=0)
    ap.add_argument("--branch-every", type=int, default=12)
    ap.add_argument("--branch-depth", type=int, default=4)
    c = ap.parse_args()
    d = c.output.resolve()
    d.mkdir(parents=True, exist_ok=False)
    assert (c.branches == 0 or c.branches >= 2) and c.branch_every > 0 and c.branch_depth > 0
    assert 1 <= c.dev_count <= 16 and c.games > 1 and 0 < c.gamma <= 1
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(c.seed)
    random.seed(c.seed)
    rng = np.random.default_rng(c.seed)
    net = LondonAttention(c.width, c.heads, c.depth, legality=c.legality)
    if c.load:
        state = torch.load(c.load, map_location="cpu", weights_only=True)
        assert (
            state["rules"] == 6
            and state["config"] == net.config
            and state["interval"] == c.interval
        )
        net.load_state_dict(state["model"])
        if c.eval_temperature is None:
            c.eval_temperature = state.get("evaluation_temperature", 0.0)
        if c.policy_rng is None:
            c.policy_rng = state.get("evaluation_rng", 362983)
    if c.eval_temperature is None:
        c.eval_temperature = 0.0
    if c.policy_rng is None:
        c.policy_rng = 362983
    assert np.isfinite(c.eval_temperature) and c.eval_temperature >= 0

    def save(name, k):
        p = d / name
        t = d / (name + ".tmp")
        torch.save(
            dict(
                model=net.state_dict(),
                config=net.config,
                architecture="london_attention_v1",
                rules=6,
                interval=c.interval,
                iteration=k,
                evaluation_temperature=c.eval_temperature,
                evaluation_rng=c.policy_rng,
            ),
            t,
        )
        os.replace(t, p)

    dev = list(range(850001, 850001 + c.dev_count))
    m = native_module()

    def hashfile(p):
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()

    protocol = dict(
        config={k: str(v) if isinstance(v, Path) else v for k, v in vars(c).items()},
        rules=m.RULES_VERSION,
        binding_sha256=hashfile(m.__file__),
        weights="random PyTorch initialization" if c.load is None else hashfile(c.load),
        torch=torch.__version__,
        params=sum(p.numel() for p in net.parameters()),
        development=dev,
        training_seed_interval=[4_000_000, 2**40],
        official=[890001, 890032],
        confirmation=[870001, 870032],
        evaluation=(
            "single-city evaluation with a fixed per-episode random stream"
            if c.eval_temperature
            else "single-city argmax in evaluation mode"
        )
        + ", natural overcrowding, raw passengers",
        shaping="potential difference on publicly reachable and onboard passengers, terminal potential zero",
    )
    atomic_json(d / "protocol.json", protocol)
    if c.eval:
        assert c.load
        lo, hi = map(int, c.eval.split(":"))
        rows = []
        for group in range(lo, hi, c.games):
            _, r = play(net, list(range(group, min(group + c.games, hi))), c, False)
            rows += r
        atomic_json(d / "episodes.json", rows)
        print("mean", np.mean([r["score"] for r in rows]), "n", len(rows), flush=True)
        return
    opt = torch.optim.AdamW(net.parameters(), lr=c.lr, weight_decay=1e-4)
    best = -1
    st = time.monotonic()
    save("initial.pt", 0)
    accelerator = None
    if c.ppo_mps_encoder:
        from minimetro_agent.learning.london_mps_encoder import MpsPpoEncoder

        accelerator = MpsPpoEncoder(net, batch_size=c.mini)

    def test(k):
        nonlocal best
        _, v = play(net, dev, c, False)
        avg = float(np.mean([r["score"] for r in v]))
        atomic_json(d / f"dev-{k:04}.json", dict(mean=avg, episodes=v))
        if avg > best:
            best = avg
            save("best.pt", k)
        return avg

    print("initial_development", test(0), flush=True)
    for k in range(1, c.iterations + 1):
        seeds = rng.integers(4_000_000, 2**40, size=c.games).tolist()
        extras = []
        eps, rows = play(net, seeds, c, True, extras)
        with accelerator.updates() if accelerator else nullcontext():
            metrics = update(net, opt, eps, c, rng, extras)
        score = float(np.mean([e["score"] for e in rows]))
        doc = dict(update=k, training_episodes=rows, train_mean=score, **metrics)
        if k in (1, 3) or k % c.dev_every == 0:
            doc["dev_mean"] = test(k)
        save("last.pt", k)
        atomic_json(d / f"update-{k:04}.json", doc)
        print(
            f"update={k} train={score:.1f} dev={doc.get('dev_mean')} best_dev={best:.1f} samples={metrics['samples']} dAttn={metrics['attention_weight_change']:.4f} qkv={metrics['policy_gradient_qkv']} wall={time.monotonic() - st:.0f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
