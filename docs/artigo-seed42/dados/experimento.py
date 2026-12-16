"""Executar do repositório: .venv/bin/python artifacts/experiments/seed42-trocas/experimento.py 4 42 livre"""
import argparse
import collections
import gzip
import hashlib
import json
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CHECKPOINT = ROOT / "artifacts/agents/frontier/rules-v4/runs/endpoint-frozen-v3-on-v4.pt"
SHA = "473533c0a6746adc44430787f83f00c308f7425e26b453768a324cf26b28b2e6"
WAIT = {"actions": [{"type": "wait"}]}

def disjoint(obs, plan):
    """A plan is filtered if a colour with an existing route is redrawn without a common station."""
    stops = {line["index"]: set(line["stops"]) for line in obs["lines"]}
    for action in plan["actions"]:
        if action["type"] == "set_line":
            k = action["line"]
            new = set(action["stops"])
            if new:
                if stops.get(k) and stops[k].isdisjoint(new):
                    return True
                stops[k] = new
    return False

def source(version):
    return ROOT/f"artifacts/agents/frontier/rules-v{version}/runs/endpoint-seed42/episodes/000000.jsonl"

def decisions(path):
    with path.open() as f:
        for line in f:
            v = json.loads(line)
            if v["type"] == "decision":
                yield v

def dump(f, value):
    f.write(json.dumps(value,sort_keys=True,separators=(",",":"))+"\n")

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("version",type=int,choices=[4,5])
    ap.add_argument("seed",type=int)
    ap.add_argument("intervention",choices=["livre","todas","1","10","100","controle1","controle10","controle100"])
    ap.add_argument("--host",type=Path,default=HERE/"simulador-v5-macos-arm64")
    args=ap.parse_args()
    version,seed,intervention=args.version,args.seed,args.intervention
    prefix=HERE/f"v{version}-seed{seed}-{intervention}"
    raw=prefix.with_suffix(".events.tmp")
    import torch
    from minimetro_agent.engine.native import native_module
    assert digest(CHECKPOINT)==SHA
    model=torch.load(CHECKPOINT,map_location="cpu",weights_only=True)
    assert model["train_config"]["decision_ticks"]==20 and model["model_config"]=={"architecture_version":14,"occupied_tunnels":True}
    assert model["training_rules_version"]==3 and model["model_state"]["weights"].numel()==76
    mod=native_module()
    assert mod.RULES_VERSION==4
    agent=mod.DispatchSession(model["model_state"]["weights"].tolist(),20,occupied_tunnels=True)
    original=iter(decisions(source(version))) if seed==42 and intervention=="livre" else None
    seen=0
    target=None
    if intervention not in ("livre","todas"):
        assert seed==42
        rank=int(intervention.removeprefix("controle"))
        accepted=[d for d in decisions(source(version)) if d["outcomes"]["accepted"]]
        selected=[d for d in accepted if disjoint(d["observation"],d["plan"])][rank-1]
        target=selected["tick"]
        if intervention.startswith("controle"):
            types=lambda row: [a["type"] for a in row["plan"]["actions"]]
            # Nearest accepted redraw with at least one common stop, same command types;
            # exclude initial line construction; prefer earlier on ties.
            def shares_old(row):
                old={l["index"]:set(l["stops"]) for l in row["observation"]["lines"]}
                changes=[a for a in row["plan"]["actions"] if a["type"]=="set_line"]
                return changes and all(old[a["line"]] & set(a["stops"]) and old[a["line"]]!=set(a["stops"]) for a in changes)
            pool=[d for d in accepted if types(d)==types(selected) and shares_old(d)]
            target=min(pool,key=lambda d:(abs(d["tick"]-target),d["tick"]))["tick"]
    if version==4:
        sim=mod.SimBatch([seed],1,"London")
        obs=sim.observe_objects()[0]
        def step(p):
            s=sim.step_active([0],[p],[20])
            return s["observations"][0],s["outcomes"][0]
    else:
        stats=prefix.with_suffix(".host.json").open("w")
        host=subprocess.Popen([str(args.host),str(seed),str(raw)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=stats,text=True)
        obs,initial=json.loads(host.stdout.readline())
        assert initial is None
        def step(p):
            dump(host.stdin,p)
            host.stdin.flush()
            return json.loads(host.stdout.readline())
    assert obs["rules_version"]==version and obs["tick"]==0
    counts=collections.Counter()
    first_veto=None
    with gzip.open(str(prefix)+".decisoes.jsonl.gz","wt") as trace:
        while not obs["terminal"]:
            tick=obs["tick"]
            proposal=agent.choose(obs)
            redraw=disjoint(obs,proposal)
            gate=(redraw and intervention=="todas") or tick==target
            actual=WAIT if gate else proposal
            following,outcome=step(actual)
            agent.feedback(tick,proposal,False if gate else outcome["accepted"])
            counts["decisions"]+=1
            counts["proposed_disjoint"]+=int(redraw)
            counts["accepted_disjoint"]+=int(redraw and not gate and outcome["accepted"])
            counts["vetoed"]+=int(gate)
            counts["native_rejections"]+=int(not outcome["accepted"])
            if gate:
                assert outcome["accepted"]
                if first_veto is None:
                    first_veto=tick
            if original is not None:
                d=next(original)
                assert (d["tick"],d["plan"],d["observation"],d["outcomes"])==(tick,proposal,obs,outcome),(version,seed,tick)
                seen+=1
            dump(trace,[tick,obs["score"],redraw,gate,outcome["accepted"]])
            obs=following
        dump(trace,[obs["tick"],obs["score"],None,None,None])
    if original is not None:
        assert next(original,None) is None
        assert (obs["tick"],obs["score"])=={4:(75900,2465),5:(47128,908)}[version]
    if target is not None:
        assert counts["vetoed"]==1 and first_veto==target
    if version==4:
        sim.close()
    else:
        host.stdin.close()
        assert host.wait()==0
        stats.close()
        h=json.loads(prefix.with_suffix(".host.json").read_text())
        assert (h["score"],h["tick"],h["boarded_on_inactive_edge"])==(obs["score"],obs["tick"],0)
        with raw.open("rb") as fi,gzip.open(str(prefix)+".events.jsonl.gz","wb") as fo:
            fo.write(fi.read())
        raw.unlink()
    result={"version":version,"seed":seed,"gate":intervention,"first_veto_tick":first_veto,"score":obs["score"],"tick":obs["tick"],"archived_decisions_matched":seen,**counts}
    prefix.with_suffix(".json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    print(json.dumps(result,sort_keys=True),flush=True)

if __name__=="__main__":
    main()
