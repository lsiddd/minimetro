"""Train the London Transformer by public AlphaZero self-play."""

import argparse
import hashlib
import json
import os
import random
import time
from collections import Counter
from contextlib import closing, nullcontext
from copy import copy
from dataclasses import asdict
from itertools import count
from pathlib import Path

import numpy as np
import torch
from minimetro_agent.artifacts.london_live import LondonLive
from minimetro_agent.artifacts.london_resume import (
    check_resume_settings,
    read_training_state,
    restore_training_state,
    runtime_versions,
    training_settings,
    write_training_state,
)
from minimetro_agent.engine.native import native_module
from minimetro_agent.learning.london_average import Average, learning_rate_factor
from minimetro_agent.learning.london_branches import (
    branch_advantages,
    branch_policy_weights,
    branch_roots,
)
from minimetro_agent.learning.london_collection import london_collection, use_async_collection
from minimetro_agent.learning.london_crises import (
    CRISIS_WEEKS,
    CRITICAL_PRESSURE,
    RISING_PRESSURE,
    CrisisGroup,
    crisis_rollouts,
    crisis_seeds,
    crisis_week,
)
from minimetro_agent.learning.london_curriculum import PrefixArchive
from minimetro_agent.learning.london_distillation import train_search
from minimetro_agent.learning.london_group_returns import leave_one_out_returns, training_seeds
from minimetro_agent.learning.london_metrics import ControlMetrics, control_summary
from minimetro_agent.learning.london_pressure import forecast_loss, future_peak_pressures
from minimetro_agent.learning.london_replay import ReplayWindow
from minimetro_agent.learning.london_returns import (
    HALF_LIVES,
    ControlSample,
    active_mean,
    control_gae,
    control_replay_frame,
    discounts,
    episode_gae,
    hl_gauss_loss,
    mix_advantages,
    mix_control_advantages,
    short_weight,
    value_estimates,
)
from minimetro_agent.learning.london_search_pool import (
    FULL_PROBABILITY,
    fast_search,
    pressure_crossing,
    search_batch,
    search_workers,
    submit_search,
)
from minimetro_agent.policy.london_attention import (
    History,
    LondonAttention,
    frame,
    frozen_decisions,
    potential,
    to_plan,
)
from minimetro_agent.policy.london_control_actions import (
    ADVANCE_TICKS,
    EDIT_TICKS,
    control_ticks,
)
from minimetro_agent.policy.london_controls import VALUE_BINS, LondonControlAttention
from minimetro_agent.policy.london_editor import LondonEditorAttention
from minimetro_agent.policy.london_endgame import LondonEndgameAttention
from minimetro_agent.policy.london_halving import advantage_std
from minimetro_agent.policy.london_links import LondonLinkAttention
from minimetro_agent.policy.london_mixed_controls import LondonMixedControlAttention
from minimetro_agent.policy.london_pressure import LondonPressureAttention
from minimetro_agent.policy.london_relations import LondonRelationAttention
from minimetro_agent.policy.london_search import (
    CANDIDATES,
    FAST_CANDIDATES,
    FAST_SIMULATIONS,
    SearchConfig,
    Transition,
    public_search_rng,
)
from minimetro_agent.policy.london_temporal import LondonTemporalAttention
from minimetro_agent.policy.london_waypoint import LondonWaypointAttention
from torch.nn import functional as F


def search_settings(c, model=None):
    return SearchConfig(
        simulations=c.search_simulations,
        q_std=advantage_std(getattr(model, "q_moments", (0.0, 1.0))),
        seconds=c.search_seconds,
        workers=c.workers,
        scale=c.scale,
        shaping=c.shaping,
    )


DEVELOPMENT_UPDATES = (0, 1, 3, 5, 10, 15)


def development_due(k, every, paired):
    if paired and k <= DEVELOPMENT_UPDATES[-1]:
        return k in DEVELOPMENT_UPDATES
    return k in (0, 1, 3) or k % every == 0


def development(net, seeds, settings, pool, paired, live=None):
    search = net.evaluation_search
    config = copy(settings)
    reports = {}
    modes = [("deployment", search, settings.eval_temperature)]
    if paired:
        modes = [
            ("greedy", None, 0.0),
            ("sampled", None, 0.25),
            ("search", search, settings.eval_temperature or 1.0),
        ]
    try:
        for name, planner, temperature in modes:
            if live:
                live.validating(name, len(seeds))
            net.evaluation_search = planner
            config.eval_temperature = temperature
            _, rows = play(net, seeds, config, False, search_pool=pool, live=live)
            if [r["seed"] for r in rows] != list(seeds):
                raise RuntimeError("development returned a different city order")
            reports[name] = dict(
                mean=float(np.mean([r["score"] for r in rows])),
                episodes=rows,
                **control_summary(rows),
            )
    finally:
        net.evaluation_search = search
    if not paired:
        return reports["deployment"]
    return dict(
        **reports["search"],
        paired=reports,
        greedy_mean=reports["greedy"]["mean"],
        sampled_mean=reports["sampled"]["mean"],
        search_mean=reports["search"]["mean"],
    )


def atomic_json(p, v):
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(v, indent=2) + "\n")
    os.replace(tmp, p)


@torch.inference_mode()
def play(
    net,
    seeds,
    c,
    training,
    extras=None,
    starts=None,
    forecast_targets=None,
    *,
    compact=False,
    crisis_iteration=None,
    search_iteration=0,
    search_pool=None,
    live=None,
):
    controls = isinstance(net, LondonControlAttention)
    graph = controls and net.config.get("control_version") == 2
    if training:
        search = search_settings(c, net) if getattr(c, "search", False) else None
    else:
        search = getattr(net, "evaluation_search", None)
    if starts and not training:
        raise ValueError("frozen evaluation must start from fresh cities")
    H = [getattr(net, "new_history", History)() for _ in seeds]
    with (
        london_collection(
            seeds,
            c.workers,
            asynchronous=use_async_collection(len(seeds), c.workers),
            controls=controls,
            training=training,
            graph=graph,
            search=search is not None,
        ) as pool,
        search_workers(net, search, len(seeds), reuse=search_pool, streaming=True) as planners,
    ):
        obs = pool.observe(H, starts, c.interval, net.remember_prefix if controls else None)
        first = [(o["tick"], o["score"]) for o in obs]
        random_caps = training and search is not None and net.config.get("self_play", False)
        crossing = [pressure_crossing([], o["stations"]) for o in obs] if random_caps else []
        seq = [[] for _ in obs]
        result = [None] * len(obs)
        counts = [Counter() for _ in obs]
        waypoints = [Counter() for _ in obs]
        metrics = [ControlMetrics() for _ in obs] if controls else []
        bad = [0] * len(obs)
        cached = {i: frame(o, H[i]) for i, o in enumerate(obs)}
        temp = getattr(c, "eval_temperature", 0.0) or 0.0
        late_from = getattr(c, "endgame_score", 0)
        switches = [None for _ in obs]
        streams = (
            [np.random.default_rng(getattr(c, "policy_rng", 362983)) for _ in seeds]
            if (not training or late_from) and temp
            else None
        )
        decision = 0
        crisis_weeks = [None] * len(obs)
        crises = {}
        search_stats = [Counter() for _ in obs]
        report_at = time.monotonic() + 60

        def check_crisis(i, group):
            if not (training and graph and c.branches and crisis_iteration is not None):
                return
            f = cached[i]
            week = crisis_week(f, crisis_weeks[i], c.branch_min_score)
            if week is None:
                return
            branch_seeds = crisis_seeds(seeds[i], crisis_iteration, i, f.public["tick"], c.branches)
            crises[counts[i].total(), i] = crisis_rollouts(
                net,
                group.batch,
                i - group.offset,
                f,
                H[i],
                c,
                week,
                branch_seeds,
                compact=compact,
            )
            crisis_weeks[i] = week

        def request(i, group):
            step = counts[i].total()
            stream = (
                np.random.default_rng([c.policy_rng, 0x53454C46, search_iteration, i, step])
                if training
                else public_search_rng(c.policy_rng, step)
            )
            fast = random_caps and fast_search(
                cached[i], crossing[i], c.policy_rng, search_iteration, i, step
            )
            return cached[i], H[i], stream, fast

        def submit(i, group, remaining):
            return submit_search(
                net,
                request(i, group),
                search,
                planners,
                remaining,
                temperature=c.train_temperature if training else temp or 1.0,
                compact=training and compact,
            )

        def decide(active, physics, group, choices=None):
            nonlocal decision, report_at
            batch = group.batch
            prob = val = active_heads = None
            fs = [cached[i] for i in active]
            if training and graph and not search and crisis_iteration is not None:
                for i in active:
                    check_crisis(i, group)
            elif training and not graph and c.branches and decision % c.branch_every == 0:
                roots = branch_roots(active, fs, getattr(c, "branch_min_score", 0))
                if roots:
                    ids, states = zip(*roots)
                    expanded = branch_advantages(
                        net,
                        batch,
                        list(ids),
                        obs,
                        H,
                        list(states),
                        c,
                        (sum(seeds) + decision * 16777619) % (2**63),
                    )
                    extras.extend(expanded)
            decision += 1
            u = np.asarray([streams[i].random(6) for i in active]) if streams else None
            if search:
                if choices is None:
                    choices = search_batch(
                        net,
                        [request(i, group) for i in active],
                        search,
                        planners,
                        temperature=c.train_temperature if training else temp or 1.0,
                        compact=training and compact,
                    )
                prob = []
                for i, choice in zip(active, choices, strict=True):
                    prob.append(choice)
                    search_stats[i].update(
                        simulations=int(choice.tree.visits.sum()),
                        full_roots=int(choice.full),
                        fast_roots=int(not choice.full),
                        simulated_ticks=choice.simulated_ticks,
                        decisions=choice.decisions,
                    )
                    now = time.monotonic()
                    if now >= report_at:
                        simulations = sum(row["simulations"] for row in search_stats)
                        print(
                            f"search={'train' if training else 'eval'} "
                            f"completed_games={len(obs) - result.count(None)}/{len(obs)} "
                            f"main_decisions={sum(row.total() for row in counts)} "
                            f"simulations={simulations}",
                            flush=True,
                        )
                        report_at = now + 60
                act = np.stack([r.action for r in prob])
            elif training and late_from:
                act, prob, val = net.training_decisions(fs, u, temp, c.train_temperature)
            elif training and graph:
                act, prob, val, _, active_heads = net.decide(
                    fs,
                    behavior_temperature=c.train_temperature,
                    critic_state=physics,
                    return_tokens=True,
                    compact=compact,
                )
            elif training:
                act, prob, val, _ = net.decide(fs, behavior_temperature=c.train_temperature)
            else:
                act = frozen_decisions(net, fs, u, temp, actions_only=True)[0]
            if training and controls and not search:
                val = value_estimates(val)
            acts = act.tolist()
            plans = [to_plan(obs[i], a) for i, a in zip(active, acts)]
            ticks = [control_ticks(a) for a in acts] if controls else [c.interval] * len(active)
            return plans, ticks, (fs, acts, plans, ticks, prob, val, physics, active_heads)

        restore_training = not training and net.training
        if restore_training:
            net.eval()
        try:
            steps = pool.search_steps(submit, decide) if planners else pool.steps(decide)
            for active, payload, res, phi, next_phi in steps:
                fs, acts, plans, ticks, prob, val, physics, active_heads = payload
                for j, (i, f, a, p) in enumerate(zip(active, fs, acts, plans)):
                    n = res["observations"][j]
                    ok = res["outcomes"][j]["accepted"]
                    elapsed = res["executed_ticks"][j]
                    assert (
                        n["tick"] < 1_000_000
                        and (elapsed or ticks[j] == 0 or n["upgrade_offers"] or n["terminal"])
                        and not res["truncated"][j]
                    )
                    assert n["score"] - obs[i]["score"] == res["rewards"][j]
                    counts[i][a[0]] += 1
                    bad[i] += int(not ok)
                    if controls:
                        metrics[i].record(obs[i], p, ok, n)
                    if len(a) == 7 and a[0] in (1, 2) and a[2] != a[3] and f.ns >= 3:
                        waypoints[i]["available"] += 1
                        if a[6]:
                            waypoints[i]["proposed"] += 1
                            waypoints[i]["accepted"] += int(ok)
                    H[i].observe(obs[i]["tick"], p, ok)
                    nf = frame(n, H[i])
                    if late_from and switches[i] is None and f.public["score"] >= late_from:
                        switches[i] = [f.public["tick"], f.public["score"]]
                    if training and search:
                        snapshot = (
                            control_replay_frame(f, a, candidates=prob[j].actions) if compact else f
                        )
                        prob[j].transition = Transition(
                            res["rewards"][j], elapsed, phi[i], next_phi[i], n["terminal"], ok
                        )
                        seq[i].append((snapshot, a, prob[j]))
                    elif training and (not late_from or f.public["score"] >= late_from):
                        discount = (
                            discounts(elapsed, n["terminal"])
                            if controls
                            else (c.gamma ** (elapsed / c.interval) if not n["terminal"] else 0.0)
                        )
                        before, after = (
                            (phi[i], next_phi[i])
                            if phi is not None and next_phi is not None
                            else (potential(f), potential(nf))
                        )
                        reward = (
                            res["rewards"][j] + c.shaping * (discount * after - before)
                        ) / c.scale
                        value = val[j].numpy() if controls else val[j].item()
                        sample = (
                            ControlSample(
                                prob[j].numpy().copy(), physics[j], active_heads[j].numpy().copy()
                            )
                            if physics is not None
                            else prob[j].item()
                        )
                        snapshot = control_replay_frame(f, a) if compact and graph else f
                        step = (snapshot, a, sample, value, reward, discount)
                        seq[i].append((*step, elapsed) if controls else step)
                    if random_caps:
                        crossing[i] = pressure_crossing(obs[i]["stations"], n["stations"])
                    obs[i] = n
                    cached[i] = nf
                    if n["terminal"]:
                        if training and search and net.config.get("self_play"):
                            peaks = future_peak_pressures(
                                [z[0] for z in seq[i]], nf, horizon=30 * 60, lead=1
                            )
                            for obs_frame, _, root in seq[i]:
                                root.pressure_target = peaks[id(obs_frame)]
                        if training and forecast_targets is not None:
                            forecast_targets.update(
                                future_peak_pressures([z[0] for z in seq[i]], nf)
                            )
                        result[i] = dict(
                            seed=int(seeds[i]),
                            start_tick=first[i][0],
                            start_score=first[i][1],
                            continuation_deliveries=n["score"] - first[i][1],
                            score=n["score"],
                            ticks=n["tick"],
                            terminal=True,
                            decisions=sum(counts[i].values()),
                            refusals=bad[i],
                            families=dict(counts[i]),
                            **({"search": dict(search_stats[i])} if search else {}),
                            **({"controls": metrics[i].report()} if controls else {}),
                            **(
                                {
                                    "independent_orders": sum(
                                        n for t, n in counts[i].items() if t >= 13
                                    )
                                }
                                if getattr(c, "mixed_controls", False)
                                else {}
                            ),
                            **(
                                {
                                    "endgame_entry_tick_score": switches[i],
                                    "endgame_gradient_steps": len(seq[i]),
                                }
                                if late_from
                                else {}
                            ),
                            **({"optional_station": dict(waypoints[i])} if waypoints[i] else {}),
                        )
                if live and training:
                    live.observe(obs, counts, search_stats, bad, metrics, final=all(result))
                elif live:
                    live.validation_progress(result, counts)
        finally:
            if restore_training:
                net.train()
        if crises:
            # Keep the PPO sample order independent of search completion times.
            extras.extend(crises[key] for key in sorted(crises))
    return seq, result


def update(
    net,
    opt,
    eps,
    c,
    rng,
    extras=(),
    forecast_targets=None,
    grouped_advantages=None,
    iteration=1,
    previous_decisions=0,
    replay=None,
    average=None,
    live=None,
):
    if getattr(c, "search", False):
        if extras or grouped_advantages is not None:
            raise ValueError("AlphaZero requires complete self-play episodes without PPO branches")
        return train_search(net, opt, eps, c, rng, iteration, live, replay, average)
    flat = []
    aa = []
    targets = []
    controls = isinstance(net, LondonControlAttention)
    graph = controls and net.config.get("control_version") == 2
    gae = control_gae if graph else episode_gae
    for ep in eps:
        for f, a, p, adv, ret in gae(ep, c.lam):
            flat.append((f, a, p))
            aa.append(adv)
            targets.append(ret)
    alpha = None
    if controls:
        if getattr(c, "decisions", None):
            alpha = short_weight(previous_decisions + 1, c.decisions + 1)
        else:
            alpha = short_weight(iteration, c.iterations)
    if graph:
        active_heads = torch.from_numpy(np.stack([item[2].active for item in flat]))
        aa = mix_control_advantages(aa, active_heads, alpha)
    else:
        aa = mix_advantages(aa, alpha)
    main_ppo = len(flat)
    main_samples = main_ppo
    group_report = {}
    if grouped_advantages is not None:
        centered = grouped_advantages / max(25.0, grouped_advantages.std())
        per_action = torch.from_numpy(
            np.repeat(centered.clip(-3, 3), [len(ep) for ep in eps])
        ).float()
        if graph:
            per_action = per_action[:, None] * active_heads
        aa = (1 - c.terminal_weight) * aa + c.terminal_weight * per_action
        group_report = {
            "raw_group_advantages": grouped_advantages.tolist(),
            "terminal_mixing_weight": c.terminal_weight,
        }
    if graph and extras:
        comparisons = []
        for group in extras:
            if not isinstance(group, CrisisGroup):
                raise ValueError("expected a crisis group with conditional control values")
            adv, ret = group.targets()
            flat.extend(group.roots)
            comparisons.extend(adv)
            targets.extend(ret)
        enabled = torch.from_numpy(np.stack([p.active for _, _, p in flat[main_ppo:]]))
        aa = torch.cat((aa, mix_control_advantages(comparisons, enabled, alpha)))
        active_heads = torch.cat((active_heads, enabled))
        group_report.update(
            branch_root_minimum_score=min(g.score for g in extras),
            crisis_roots=len(extras),
            crisis_weeks=dict(Counter(g.week for g in extras)),
            branch_decisions=sum(g.decisions for g in extras),
            branch_return_std=np.mean([g.returns.std(0) for g in extras], axis=0).tolist(),
        )
    elif extras:
        branch_aa = torch.tensor([v[3] for v in extras], dtype=torch.float)
        # Each set of leave-one-out advantages has zero mean by construction.
        aa = torch.cat((aa, branch_aa / branch_aa.std(unbiased=False).clamp_min(0.10)))
        for f, a, p, _, target in extras:
            flat.append((f, a, p))
            targets.append(target)
        group_report["branch_root_minimum_score"] = min(t[0].public["score"] for t in extras)
    branch_count = len(flat) - main_ppo
    targets = torch.as_tensor(np.asarray(targets), dtype=torch.float)
    pg_weights = branch_policy_weights(
        main_samples, branch_count, getattr(c, "branch_policy_share", 0.0)
    )
    order = np.arange(len(flat))
    W = net.blocks[0].attention.in_proj_weight
    previous_weights = W.detach().clone()
    kls = []
    losses = []
    forecast_losses = []
    forecast_probe = {}
    pg_att = None
    waypoint_grad = None
    memory_grad = None
    adapter = next(
        (name for name in ("order", "edge", "relation") if hasattr(net, name + "_gate")), None
    )
    probes = [W]
    if adapter:
        probes.extend(
            (getattr(net, adapter + "_gate"), getattr(net, adapter + "_attention").in_proj_weight)
        )
    clip_groups = [list(net.parameters())]
    if graph:
        critic = list(net.critic.parameters()) + list(net.value.parameters())
        ids = {id(p) for p in critic}
        clip_groups = [[p for p in net.parameters() if id(p) not in ids], critic]
    for epoch in range(c.epochs):
        rng.shuffle(order)
        e = []
        for start in range(0, len(order), c.mini):
            ix = order[start : start + c.mini]
            fs = [flat[i][0] for i in ix]
            actions = [flat[i][1] for i in ix]
            samples = [flat[i][2] for i in ix]
            old = (
                torch.from_numpy(np.stack([s.logp for s in samples]))
                if graph
                else torch.tensor(samples)
            )
            extra = (
                {"critic_state": [s.physics for s in samples], "return_tokens": True}
                if graph
                else {}
            )
            prediction = net.decide(
                fs,
                actions,
                behavior_temperature=c.train_temperature,
                return_forecast=forecast_targets is not None,
                **extra,
            )
            _, lp, v, ent = prediction[:4]
            ratio = (lp - old).exp()
            adv = aa[ix]
            clipped = torch.minimum(adv * ratio, adv * ratio.clamp(1 - c.clip, 1 + c.clip))
            if graph:
                enabled = active_heads[ix]
                if not torch.equal(prediction[4], enabled):
                    raise RuntimeError("PPO replay changed the control masks")
                if pg_weights is not None:
                    clipped = clipped * pg_weights[ix, None]
                objective = -active_mean(clipped, enabled)
                ent = active_mean(ent, enabled)
            else:
                objective = (
                    -(clipped * pg_weights[ix]).mean()
                    if pg_weights is not None
                    else -clipped.mean()
                )
            if graph:
                value_mask = enabled.clone()
                value_mask[:, 0] = True
                value_loss = hl_gauss_loss(v[value_mask], targets[ix][value_mask])
            else:
                value_loss = (
                    hl_gauss_loss(v, targets[ix]) if controls else F.smooth_l1_loss(v, targets[ix])
                )
            if pg_att is None:
                policy_grads = torch.autograd.grad(objective, probes, retain_graph=True)
            if hasattr(net, "waypoint_keys") and waypoint_grad is None:
                grads = torch.autograd.grad(
                    objective,
                    (
                        net.waypoint_query[0].weight,
                        net.waypoint_keys.weight,
                        net.waypoint_continue.weight,
                    ),
                    retain_graph=True,
                    allow_unused=True,
                )
                if all(x is not None for x in grads):
                    waypoint_grad = [float(x.norm()) for x in grads]
            loss = objective + 0.45 * value_loss - c.entropy * ent.mean()
            if forecast_targets is not None:
                aux = forecast_loss(prediction[4], fs, forecast_targets)
                loss = loss + c.forecast_weight * aux
                forecast_losses.append(float(aux.detach()))
                if not forecast_probe:
                    preds = np.concatenate(
                        [
                            prediction[4][i, : f.ns].detach().sigmoid().numpy()
                            for i, f in enumerate(fs)
                        ]
                    )
                    target = np.concatenate([forecast_targets[id(f)] for f in fs])
                    current_pressure = np.concatenate([f.x[1 : 1 + f.ns, 27] for f in fs])
                    forecast_probe = {
                        "forecast_mae": float(np.abs(preds - target).mean()),
                        "current_pressure_mae": float(np.abs(current_pressure - target).mean()),
                        "target_above_half_fraction": float(np.mean(target >= 0.5)),
                    }
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite PPO loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if pg_att is None:
                attention, *other = policy_grads
                pg_att = [float(y.norm()) for y in attention.chunk(3)]
                if adapter:
                    gate, projections = other
                    memory_grad = {
                        "gate": float(gate.norm()),
                        "qkv": [float(m.norm()) for m in projections.chunk(3)],
                    }
            for params in clip_groups:
                torch.nn.utils.clip_grad_norm_(params, 0.65, error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                if len(ix):
                    divergence = (ratio - 1) - (lp - old)
                    e.append(
                        (active_mean(divergence, enabled) if graph else divergence.mean()).item()
                    )
                losses.append(float(loss.detach()))
                if live:
                    live.optimizing(
                        epoch + 1,
                        start // c.mini + 1,
                        (len(order) + c.mini - 1) // c.mini,
                        losses[-1],
                    )
        if e:
            kls.append(float(np.mean(e)))
            if kls[-1] > 0.042:
                break
    return dict(
        samples=len(order),
        **group_report,
        **({"short_advantage_weight": alpha} if controls else {}),
        **(
            {
                "active_controls_by_head": dict(
                    zip(
                        ("family", "source", "destination", "line", "vehicle", "auxiliary"),
                        active_heads.sum(0).tolist(),
                        strict=True,
                    )
                )
            }
            if graph and len(flat)
            else {}
        ),
        main_samples=main_samples,
        branch_samples=branch_count,
        **(
            {
                "branch_pg_share": getattr(c, "branch_policy_share", 0.0)
                or branch_count / len(order),
            }
            if extras
            else {}
        ),
        loss=float(np.mean(losses)),
        approx_kl=kls,
        policy_gradient_qkv=pg_att,
        **({"waypoint_policy_gradient": waypoint_grad} if waypoint_grad is not None else {}),
        attention_weight_change=float((W.detach() - previous_weights).norm()),
        epochs=epoch + 1,
        **(
            {
                "pressure_forecast_loss": float(np.mean(forecast_losses)),
                "forecast_probe": forecast_probe,
            }
            if forecast_losses
            else {}
        ),
        **(
            {
                "adapter_policy_gradient": memory_grad,
                "adapter_gate_norm": float(getattr(net, adapter + "_gate").detach().norm()),
            }
            if memory_grad is not None
            else {}
        ),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--eval", type=str)
    ap.add_argument(
        "--live", action="store_true", help="publish London dashboard observations during training"
    )
    ap.add_argument("--load", type=Path)
    ap.add_argument(
        "--save-training-state",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="save AdamW, random streams and weights in training.pt (default without a prefix archive)",
    )
    ap.add_argument(
        "--resume",
        type=Path,
        metavar="TRAINING_PT",
        help="continue in a new directory with the saved settings and a total training target",
    )
    limit = ap.add_mutually_exclusive_group()
    limit.add_argument("--iterations", type=int, help="total training updates (default 220)")
    limit.add_argument(
        "--decisions",
        type=int,
        help="finish the first complete batch reaching this many main decisions, excluding crisis futures",
    )
    for key, value in dict(
        seed=701339,
        width=None,
        heads=4,
        depth=None,
        games=8,
        workers=None,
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
        help="alias for --encoder-device mps",
    )
    ap.add_argument(
        "--encoder-device",
        choices=("cpu", "mps", "cuda"),
        help="run the encoder on this device in full minibatches (default cpu)",
    )
    ap.add_argument(
        "--rollout-encoder",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="also use the selected encoder during batched training collection",
    )
    ap.add_argument(
        "--encoder-bf16",
        action="store_true",
        help="autocast the Transformer blocks to bfloat16",
    )
    ap.add_argument(
        "--compile-encoder",
        action="store_true",
        help="apply torch.compile with dynamic shapes to the encoder",
    )
    extra = ap.add_mutually_exclusive_group()
    extra.add_argument("--temporal", action="store_true")
    extra.add_argument("--links", action="store_true")
    extra.add_argument("--edits", action="store_true")
    extra.add_argument("--controls", action="store_true", help=argparse.SUPPRESS)
    extra.add_argument("--mixed-controls", action="store_true")
    extra.add_argument("--forecast", action="store_true")
    extra.add_argument("--relations", action="store_true")
    extra.add_argument("--waypoint", action="store_true")
    extra.add_argument("--train-drop", action="store_true")
    extra.add_argument("--endgame-score", type=int, default=0)
    ap.add_argument("--forecast-weight", type=float, default=0.45)
    ap.add_argument("--adapter-warmup", type=int, default=0)
    ap.add_argument("--adapter-lr", type=float)
    ap.add_argument("--eval-temperature", type=float)
    ap.add_argument("--train-temperature", type=float, default=1.0)
    ap.add_argument("--prefix-fraction", type=float, default=0.0)
    ap.add_argument("--group-size", type=int, default=1)
    ap.add_argument(
        "--endgame-reuses",
        type=int,
        default=0,
        help="train several on-policy completions from each exact frozen opening",
    )
    ap.add_argument("--terminal-weight", type=float, default=0.0)
    ap.add_argument("--policy-rng", type=int)
    ap.add_argument(
        "--search",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="play and distill public Gumbel search on every control decision",
    )
    ap.add_argument(
        "--eval-search",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="use public planning for development and saved inference (defaults to --search)",
    )
    ap.add_argument("--search-simulations", type=int, default=32, help="16..32 futures per control")
    ap.add_argument(
        "--search-seconds", type=int, default=5, help="1..40 seconds maximum per future"
    )
    ap.add_argument(
        "--branches", type=int, help="independent futures per crisis (default 8, 0 disables)"
    )
    ap.add_argument(
        "--branch-start",
        type=float,
        default=0.5,
        help="fraction of training before crisis sampling",
    )
    ap.add_argument("--branch-every", type=int, default=12, help="fixed-interval actors only")
    ap.add_argument(
        "--branch-depth",
        type=int,
        help="decisions per future before critic bootstrap (default 48 for controls)",
    )
    ap.add_argument("--branch-min-score", type=int, default=0)
    ap.add_argument("--branch-policy-share", type=float, default=0.0)
    c = ap.parse_args()
    resume = resume_digest = None
    if c.resume:
        if c.eval or c.load:
            ap.error("--resume cannot be combined with --eval or --load")
        resume, resume_digest = read_training_state(c.resume)
        if training_settings(c).keys() != resume["settings"].keys():
            ap.error("stored training options differ from those supported by this trainer")
        ap.set_defaults(**resume["settings"])
        c = ap.parse_args()
    default_controls = (
        not resume
        and not c.eval
        and not any(
            (
                c.temporal,
                c.links,
                c.edits,
                c.mixed_controls,
                c.forecast,
                c.relations,
                c.waypoint,
                c.train_drop,
                c.endgame_score,
            )
        )
    )
    state = torch.load(c.load, map_location="cpu", weights_only=True) if c.load else None
    if state:
        # A frozen evaluation must recover its original architecture and clock.
        keys = ("heads", "legality")
        if c.eval or state["config"].get("control_version") or not (c.controls or default_controls):
            keys += ("width", "depth")
        if c.eval:
            keys += (
                "controls",
                "links",
                "edits",
                "mixed_controls",
                "temporal",
                "relations",
                "waypoint",
                "train_drop",
                "endgame_score",
                "forecast",
            )
        if c.eval and state.get("evaluation_search") is not None:
            saved_search = SearchConfig(**state["evaluation_search"])
            ap.set_defaults(
                search=True,
                search_simulations=saved_search.simulations,
                search_seconds=saved_search.seconds,
                workers=saved_search.workers,
                scale=saved_search.scale,
                shaping=saved_search.shaping,
            )
        ap.set_defaults(
            interval=state["interval"],
            **{k: state["config"][k] for k in keys if k in state["config"]},
        )
        c = ap.parse_args()
    if default_controls:
        c.controls = True
    if c.live and (not c.controls or c.eval):
        ap.error("--live requires London control training")
    if c.search is None:
        c.search = (
            c.controls and not c.eval and (not c.load or state["config"].get("self_play", False))
        )
    if not c.eval and state and state["config"].get("self_play") and not c.search:
        ap.error("self-play weights require --search for training")
    if c.search and not c.eval:
        if c.branches or c.branch_policy_share or c.prefix_fraction or c.group_size != 1:
            ap.error("AlphaZero requires fresh complete episodes without PPO or prefixes")
        c.branches = 0
    if c.workers is None:
        c.workers = 6 if c.search else 4
    if c.eval_search is None:
        c.eval_search = c.search
    if c.search or c.eval_search:
        if not c.controls or (c.eval and state and state["config"].get("control_version") != 2):
            ap.error("public search requires London graph controls")
        if c.search and c.terminal_weight:
            ap.error("terminal advantage mixing requires main decisions sampled by PPO")
        try:
            search_settings(c)
        except ValueError as exc:
            ap.error(str(exc))
    if c.ppo_mps_encoder and c.encoder_device not in (None, "mps"):
        ap.error("--ppo-mps-encoder conflicts with --encoder-device")
    c.encoder_device = c.encoder_device or ("mps" if c.ppo_mps_encoder else "cpu")
    if c.rollout_encoder is None:
        c.rollout_encoder = bool(c.search and c.encoder_device != "cpu")
    if c.decisions is not None:
        if c.iterations is not None or c.decisions < 1 or not c.controls or c.eval:
            ap.error("--decisions requires a positive control training target without --iterations")
    elif c.iterations is None:
        c.iterations = 220
    elif c.iterations < 1:
        ap.error("--iterations must be positive")
    if not 1 <= c.workers <= 256 or min(c.mini, c.epochs, c.dev_every) < 1:
        ap.error(
            "expected 1..256 workers and positive minibatch size, epochs and development interval"
        )
    if c.width is None:
        c.width = 96 if c.search else 192 if c.controls else 64
    if c.depth is None:
        c.depth = 3 if c.search else 4 if c.controls else 2
    if c.branches is None:
        c.branches = 8 if c.controls and not c.eval else 0
    if c.branch_depth is None:
        c.branch_depth = 48 if c.controls else 4
    if not (c.branches == 0 or 2 <= c.branches <= 256) or c.branch_depth < 1:
        ap.error("expected 0 or 2..256 branches and a positive depth")
    if not 0 <= c.branch_start < 1:
        ap.error("--branch-start must be in [0, 1)")
    if c.controls:
        if not resume and not (state and state["config"].get("controls")):
            c.legality = True
            c.interval = min(ADVANCE_TICKS)
    if c.save_training_state is None:
        c.save_training_state = not (c.eval or c.prefix_fraction)
    c.links = c.links or c.edits or c.controls
    if resume:
        check_resume_settings(c, resume)
    if c.save_training_state and (c.eval or c.prefix_fraction):
        ap.error("training-state recovery supports training without a prefix archive")
    if not (c.group_size >= 1 and c.games % c.group_size == 0 and 0 <= c.terminal_weight <= 1):
        raise ValueError("invalid complete-trajectory group settings")
    if c.group_size > 1 and (c.prefix_fraction or (c.branches and not c.controls)):
        raise ValueError("complete-trajectory groups require fresh games")
    if c.terminal_weight and c.group_size < 2:
        raise ValueError("a terminal baseline needs a second independent trajectory on each city")
    if c.endgame_reuses and not (
        c.endgame_score
        and not c.eval
        and 2 <= c.group_size <= c.endgame_reuses <= 4
        and c.endgame_reuses % c.group_size == 0
    ):
        raise ValueError(
            "opening reuse requires an endgame training run and complete groups of two to four"
        )
    d = c.output.resolve()
    assert (
        0 <= c.prefix_fraction <= 0.5
        and np.isfinite(c.train_temperature)
        and c.train_temperature > 0
    )
    assert (
        c.branch_min_score >= 0
        and 0 <= c.branch_policy_share < 1
        and (c.branches or not (c.branch_min_score or c.branch_policy_share))
    )
    assert c.branch_every > 0
    assert 1 <= c.dev_count <= 16 and c.games > 1 and 0 < c.gamma <= 1
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(c.seed)
    random.seed(c.seed)
    rng = np.random.default_rng(c.seed)
    network = (
        LondonLinkAttention
        if c.links
        else LondonTemporalAttention
        if c.temporal
        else LondonAttention
    )
    if c.edits:
        network = LondonEditorAttention
    if c.mixed_controls:
        network = LondonMixedControlAttention
    if c.forecast:
        network = LondonPressureAttention
    if c.relations:
        network = LondonRelationAttention
    if c.train_drop:
        from minimetro_agent.policy.london_train_drop import LondonTrainDropAttention

        network = LondonTrainDropAttention
    if c.waypoint:
        network = LondonWaypointAttention
    if c.endgame_score:
        if c.endgame_score < 0 or not (c.load or resume) or c.branches or c.prefix_fraction:
            raise ValueError("late-game training requires a learned opening from a fresh city")
        net = LondonEndgameAttention(c.width, c.heads, c.depth, c.legality, c.endgame_score)
    elif c.controls:
        version = state["config"].get("control_version", 1) if c.eval and state else 2
        source = resume["policy"] if resume else state
        net = LondonControlAttention(
            c.width,
            c.heads,
            c.depth,
            c.legality,
            control_version=version,
            self_play=source["config"].get("self_play", False) if source else c.search,
        )
    else:
        net = network(c.width, c.heads, c.depth, legality=c.legality)
    if resume:
        if resume["policy"]["config"] != net.config:
            ap.error(
                "resume requires the same architecture. Use --load with a policy checkpoint to migrate weights."
            )
        net.load_state_dict(resume["policy"]["model"])
    elif c.load:
        assert state["rules"] == 6 and (c.controls or state["interval"] == c.interval)
        if c.endgame_score and not state["config"].get("endgame_score"):
            assert state["config"] == {k: v for k, v in net.config.items() if k != "endgame_score"}
            net.transfer_spatial_weights(state["model"])
        elif c.train_drop and not state["config"].get("train_drop"):
            assert state["config"] == {k: v for k, v in net.config.items() if k != "train_drop"}
            net.transfer_parent(state["model"])
        elif c.waypoint and not state["config"].get("waypoint"):
            assert state["config"] == {k: v for k, v in net.config.items() if k != "waypoint"}
            net.transfer_spatial_weights(state["model"])
        elif c.relations and not state["config"].get("relations"):
            assert state["config"] == {k: v for k, v in net.config.items() if k != "relations"}
            net.transfer_spatial_weights(state["model"])
        elif c.forecast and not state["config"].get("forecast"):
            assert state["config"] == {k: v for k, v in net.config.items() if k != "forecast"}
            net.transfer_spatial_weights(state["model"])
        elif c.mixed_controls and not state["config"].get("mixed_controls"):
            assert state["config"] == {k: v for k, v in net.config.items() if k != "mixed_controls"}
            net.transfer_parent(state["model"])
        elif (
            c.controls
            and net.config.get("control_version")
            and not state["config"].get("control_version")
        ):
            src = {
                k: v
                for k, v in state["config"].items()
                if k not in ("links", "edits", "legality", "controls", "width", "depth")
            }
            assert src == {
                k: v
                for k, v in net.config.items()
                if k not in ("controls", "links", "legality", "control_version", "width", "depth")
            }
            net.transfer_parent(state["model"])
        elif c.edits and not state["config"].get("edits"):
            assert state["config"] == {
                k: v
                for k, v in net.config.items()
                if k != "edits" and (k != "links" or state["config"].get("links"))
            }
            net.transfer_parent(state["model"])
        elif (c.temporal or c.links) and not (
            state["config"].get("temporal") or state["config"].get("links")
        ):
            assert state["config"] == {
                k: v for k, v in net.config.items() if k not in ("temporal", "links")
            }
            net.transfer_spatial_weights(state["model"])
        else:
            assert state["config"] == net.config
            net.load_state_dict(state["model"])
        if c.eval_temperature is None:
            c.eval_temperature = state.get("evaluation_temperature", 0.0)
        if c.policy_rng is None:
            c.policy_rng = state.get("evaluation_rng", 362983)
    net.q_moments = (resume["policy"] if resume else state or {}).get("q_moments", (0.0, 1.0))
    del state
    if c.forecast and (c.branches or c.forecast_weight <= 0):
        raise ValueError(
            "forecast training requires full trajectories and a positive forecast loss"
        )
    if c.eval_temperature is None:
        c.eval_temperature = 0.0
    if c.policy_rng is None:
        c.policy_rng = 362983
    assert np.isfinite(c.eval_temperature) and c.eval_temperature >= 0

    net.evaluation_search = search_settings(c, net) if c.eval_search else None

    average = (
        Average(net, resume["average"] if resume else None) if c.search and not c.eval else None
    )

    def collection_weights():
        return average.apply(net) if average is not None else nullcontext()

    def policy_checkpoint(k, *, frozen=False):
        return dict(
            model={**net.state_dict(), **average.weights}
            if frozen and average is not None
            else net.state_dict(),
            q_moments=net.q_moments,
            config=net.config,
            architecture="london_attention_v1",
            rules=6,
            interval=c.interval,
            iteration=k,
            evaluation_temperature=c.eval_temperature,
            evaluation_rng=c.policy_rng,
            **({"evaluation_search": asdict(net.evaluation_search)} if c.eval_search else {}),
        )

    def save(name, k):
        p = d / name
        t = d / (name + ".tmp")
        torch.save(policy_checkpoint(k, frozen=True), t)
        os.replace(t, p)

    paired = bool(c.search and c.eval_search and not c.eval and net.config.get("self_play"))
    dev = list(range(850001, 850001 + c.dev_count))
    m = native_module()

    def hashfile(p):
        with Path(p).open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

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
    if c.eval_search:
        protocol["evaluation"] = "public Gumbel search, fixed per-decision stream, raw passengers"
    if paired:
        protocol["paired_evaluation"] = dict(
            updates=DEVELOPMENT_UPDATES,
            temperatures=[0.0, 0.25],
            search_temperature=c.eval_temperature or 1.0,
            best_by="search_mean",
            weights="ema",
        )
    if c.controls:
        if c.search or c.eval_search:
            protocol["search"] = dict(
                **asdict(search_settings(c)),
                candidates=CANDIDATES,
                followup_controls=search_settings(c).depth - 1,
                random_caps=dict(
                    full_probability=FULL_PROBABILITY,
                    fast_candidates=FAST_CANDIDATES,
                    fast_simulations=FAST_SIMULATIONS,
                    fast_depth=2,
                )
                if c.search and not c.eval and net.config.get("self_play")
                else None,
                self_play=c.search and not c.eval,
                inference=c.eval_search,
                bootstrap="public two-horizon critic",
            )
        protocol.update(
            clock=dict(
                edit_ticks=EDIT_TICKS, advance_ticks=ADVANCE_TICKS, interrupt_on_events=True
            ),
            critic=dict(
                loss="HL-Gauss",
                symlog_bins=VALUE_BINS,
                half_lives_seconds=HALF_LIVES,
                short_advantage_weight=[0.7, 0.15],
            ),
            shaping="discounted change in onboard, staffed transfer and pressure potential, zero at terminal",
        )
        if not c.eval:
            protocol["async_collection"] = use_async_collection(c.games, c.workers)
            if c.branches:
                protocol["crises"] = dict(
                    weeks=CRISIS_WEEKS,
                    critical_pressure=CRITICAL_PRESSURE,
                    rising_pressure=RISING_PRESSURE,
                    max_roots_per_city_week=1,
                    future_seeds="independent",
                    baseline="leave-one-out with conditional critic",
                )
    runtime = runtime_versions(protocol)
    if resume:
        if resume["runtime"] != runtime:
            raise ValueError(
                "resume runtime differs in the simulator rules, native binding, PyTorch or NumPy"
            )
        protocol["weights"] = resume_digest
        protocol["resumed_at_update"] = resume["policy"]["iteration"]
    accelerator = None
    if not c.eval and (
        c.encoder_device != "cpu" or c.encoder_bf16 or c.compile_encoder or c.rollout_encoder
    ):
        from minimetro_agent.learning.london_mps_encoder import PpoEncoder

        try:
            accelerator = PpoEncoder(
                net,
                device=c.encoder_device,
                batch_size=c.mini,
                bf16=c.encoder_bf16,
                compile=c.compile_encoder,
            )
        except ValueError as exc:
            ap.error(str(exc))
    d.mkdir(parents=True, exist_ok=False)
    atomic_json(d / "protocol.json", protocol)
    if c.eval:
        assert c.load
        lo, hi = map(int, c.eval.split(":"))
        rows = []
        for group in range(lo, hi, c.games):
            _, r = play(net, list(range(group, min(group + c.games, hi))), c, False)
            rows += r
        atomic_json(d / "episodes.json", rows)
        if c.controls:
            atomic_json(d / "controls.json", control_summary(rows))
        print("mean", np.mean([r["score"] for r in rows]), "n", len(rows), flush=True)
        return
    if (
        c.adapter_warmup < 0
        or (c.adapter_warmup or c.adapter_lr)
        and not (
            c.links or c.temporal or c.forecast or c.relations or c.waypoint or c.mixed_controls
        )
    ):
        raise ValueError(
            "adapter settings require a model with an additional trainable head or attention block"
        )
    if c.links or c.temporal or c.forecast or c.relations or c.waypoint or c.mixed_controls:
        prefix = (
            "edge_"
            if c.links
            else "order_"
            if c.temporal
            else "pressure_"
            if c.forecast
            else "relation_"
        )
        if c.waypoint:
            prefix = "waypoint_"
        adaptation = (prefix, "family.", "kinds.") if c.edits else (prefix,)
        if c.mixed_controls:
            adaptation = ("controls.", "control_gate.")
        if c.controls:
            adaptation = (
                prefix,
                "family.",
                "kinds.",
                "carriage_",
                "advance_head.",
                "stock_query.",
                "value.",
                "critic.",
                "memory.",
                "input.encoders.",
            )
        base = [p for n, p in net.named_parameters() if not n.startswith(adaptation)]
        module = [p for n, p in net.named_parameters() if n.startswith(adaptation)]
        groups = [dict(params=base, lr=c.lr), dict(params=module, lr=c.adapter_lr or c.lr)]
    else:
        groups = net.parameters()
    opt = torch.optim.AdamW(groups, lr=c.lr, weight_decay=1e-4)
    best = resume["best_mean"] if resume else -1
    start = resume["policy"]["iteration"] if resume else 0
    main_decisions = resume["main_decisions"] if resume else 0
    branch_decisions = resume["branch_decisions"] if resume else 0
    search_totals = Counter(resume.get("search_totals", {}) if resume else {})
    st = time.monotonic()
    save("initial.pt", start)
    archive = PrefixArchive(d / "natural-prefixes") if c.prefix_fraction else None

    def test(k, search_pool, live):
        nonlocal best
        with collection_weights():
            report = development(net, dev, c, search_pool, paired, live)
        avg = report["mean"]
        atomic_json(d / f"dev-{k:04}.json", report)
        if avg > best:
            best = avg
            save("best.pt", k)
        return avg

    replay = ReplayWindow(resume["replay"] if resume else ()) if c.search else None
    root_cursor = resume["root_cursor"] if resume else None
    resumed = bool(resume)
    if resume:
        restore_training_state(d, resume, opt, rng)
        del resume
        print("resumed_update", start, "best_development", best, flush=True)

    def save_training(k):
        write_training_state(
            d,
            c,
            policy_checkpoint(k),
            opt,
            rng,
            best,
            root_cursor,
            runtime,
            main_decisions=main_decisions,
            branch_decisions=branch_decisions,
            search_totals=search_totals,
            replay=replay.state_dict() if replay is not None else None,
            average=average.state_dict() if average is not None else None,
        )

    root_context = nullcontext()
    if c.endgame_reuses:
        from minimetro_agent.learning.london_endgame_roots import grouped_root_batches

        root_context = closing(grouped_root_batches(net, c, rng, resume=root_cursor))
    parallel_search = search_settings(c) if c.search and not c.rollout_encoder else None
    with (
        root_context as root_batches,
        LondonLive(d) if c.live else nullcontext() as live,
        search_workers(net, parallel_search, c.games, streaming=True) as search_pool,
    ):
        if not resumed:
            if live:
                live.phase("validation", update=0, decisions=0, simulations=0)
            print("initial_development", test(0, search_pool, live), flush=True)
        if c.save_training_state:
            save_training(start)
        for k in count(start + 1):
            completed, target = (
                (main_decisions, c.decisions) if c.decisions else (k - 1, c.iterations)
            )
            if completed >= target:
                break
            update_start = time.perf_counter()
            extras = []
            crisis_active = bool(c.controls and c.branches and completed / target >= c.branch_start)
            if live:
                live.begin(
                    k, main_decisions, search_totals["simulations"], branch_decisions, crisis_active
                )
            ft = {} if c.forecast else None
            root_metrics = {}
            if root_batches is not None:
                eps, rows, root_metrics = next(root_batches)
            else:
                seeds = training_seeds(rng, c.games, c.group_size)
                starts = []
                if archive:
                    chosen = archive.sample(int(c.games * c.prefix_fraction), rng)
                    starts = chosen + [None] * (c.games - len(chosen))
                    seeds = [r.seed for r in chosen] + seeds[len(chosen) :]
                with (
                    collection_weights(),
                    accelerator.rollout() if c.rollout_encoder else nullcontext(),
                ):
                    service = net.update_encoder if c.rollout_encoder else None
                    eps, rows = play(
                        net,
                        seeds,
                        c,
                        True,
                        extras,
                        starts=starts,
                        forecast_targets=ft,
                        compact=archive is None,
                        crisis_iteration=k if crisis_active else None,
                        search_iteration=k,
                        search_pool=search_pool,
                        live=live,
                    )
                if service is not None:
                    root_metrics["rollout_encoder"] = service.stats
                if archive:
                    for i, seed in enumerate(seeds):
                        if starts[i] is None:
                            archive.add(seed, eps[i])
            collected = time.perf_counter()
            if c.search:
                factor = learning_rate_factor(
                    k, completed, target, decisions=c.decisions is not None
                )
                for group in opt.param_groups:
                    group["lr"] = group.setdefault("base_lr", group["lr"]) * factor
            elif c.adapter_warmup:
                opt.param_groups[0]["lr"] = 0.0 if k <= c.adapter_warmup else c.lr
            grouped = leave_one_out_returns(rows, c.group_size) if c.group_size > 1 else None
            if c.endgame_score and not any(eps):
                metrics = dict(
                    samples=0,
                    attention_weight_change=0.0,
                    policy_gradient_qkv=[],
                    no_reached_late_game=True,
                )
            else:
                if live:
                    live.phase("learning")
                with accelerator.updates() if accelerator else nullcontext():
                    metrics = update(
                        net,
                        opt,
                        eps,
                        c,
                        rng,
                        extras,
                        forecast_targets=ft,
                        grouped_advantages=grouped,
                        iteration=k,
                        previous_decisions=main_decisions,
                        replay=replay,
                        average=average,
                        live=live,
                    )
            optimized = time.perf_counter()
            if c.eval_search:
                net.evaluation_search = search_settings(c, net)
            if c.controls:
                metrics["crisis_active"] = crisis_active
                metrics.setdefault("crisis_roots", 0)
                metrics.setdefault("branch_decisions", 0)
            main_decisions += sum(row["decisions"] for row in rows)
            branch_decisions += metrics.get("branch_decisions", 0)
            if c.search:
                for row in rows:
                    search_totals.update(row["search"])
                metrics["search_totals"] = dict(search_totals)
                metrics.update(learning_rate=opt.param_groups[0]["lr"], ema_steps=average.steps)
            del eps, extras, ft
            score = float(np.mean([e["score"] for e in rows if e["start_tick"] == 0]))
            doc = dict(
                update=k,
                main_decisions_total=main_decisions,
                branch_decisions_total=branch_decisions,
                collection_seconds=collected - update_start,
                optimization_seconds=optimized - collected,
                decisions_per_second=sum(r["decisions"] for r in rows)
                / max(1e-6, collected - update_start),
                training_episodes=rows,
                train_mean=score,
                **metrics,
                **root_metrics,
                **control_summary(rows),
            )
            validation_start = time.perf_counter()
            if development_due(k, c.dev_every, paired):
                doc["dev_mean"] = test(k, search_pool, live)
            doc["validation_seconds"] = time.perf_counter() - validation_start
            if live:
                live.phase("saving")
            save("last.pt", k)
            if c.save_training_state:
                completed = root_metrics.get("completions_per_city_so_far", 0)
                root_cursor = None
                if completed < c.endgame_reuses:
                    root_cursor = dict(
                        seeds=[row["seed"] for row in rows[:: c.group_size]],
                        completed=completed,
                    )
                save_training(k)
            doc["update_seconds"] = time.perf_counter() - update_start
            atomic_json(d / f"update-{k:04}.json", doc)
            print(
                f"update={k} main_decisions={main_decisions} branch_decisions={branch_decisions} "
                f"search_simulations={search_totals['simulations']} "
                f"train={score:.1f} dev={doc.get('dev_mean')} best_dev={best:.1f} samples={metrics['samples']} dAttn={metrics['attention_weight_change']:.4f} qkv={metrics['policy_gradient_qkv']} wall={time.monotonic() - st:.0f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
