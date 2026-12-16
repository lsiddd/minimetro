"""Conferir todas as partidas; calcular resultados do mesmo horizonte a partir de eventos individuais."""
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import gzip
import json
from statistics import median

from experimento import CHECKPOINT, HERE, ROOT, digest, source, disjoint

def read_gz(p):
    with gzip.open(p,"rt") as f:
        return [json.loads(l) for l in f]

def write_json(p,obj):
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n")

def compare_and_check():
    archive=ROOT/"artifacts/videos/seed42-audit"
    v4events=archive/"eventos.jsonl.gz"
    v5events=archive/"regras-v5/seed42.events.jsonl.gz"
    all4,all5=read_gz(v4events),read_gz(v5events)
    assert all5==read_gz(HERE/"v5-seed42-livre.events.jsonl.gz")
    normalized={4:[(r["tick"],r["kind"]) for r in all4],5:[(r[0],{"boarded":"board","transferred":"transfer","delivered":"delivered"}[r[2]]) for r in all5]}
    scoreticks={v:[t for t,k in events if k=="delivered"] for v,events in normalized.items()}
    A,B=([json.loads(l) for l in source(v).open()] for v in (4,5))
    decisions={4:A[1:-1],5:B[1:-1]}
    final={4:A[-1],5:B[-1]}
    for v in (4,5):
        assert final[v]["terminal"] and final[v]["score"]==len(scoreticks[v])
        assert scoreticks[v]==sorted(scoreticks[v])
        assert all(bisect_right(scoreticks[v],d["tick"])==d["observation"]["score"] for d in decisions[v])
        assert all(not l["closed"] for d in decisions[v] for l in d["observation"]["lines"])
    dt=min(x["tick"] for x in final.values())
    counts={v:dict(Counter(k for t,k in events if t<=dt)) for v,events in normalized.items()}
    def adjacent(r):
        a,b=r["leg_after_tick"]
        return (a,b) in zip(r["active_stops"],r["active_stops"][1:]) or (b,a) in zip(r["active_stops"],r["active_stops"][1:])
    inactive4=[r for r in all4 if r["kind"]=="board" and not adjacent(r)]
    inactive5=[r for r in all5 if r[2]=="boarded" and not r[9]]
    policy_change=None
    physical_first=None
    for a,b in zip(decisions[4],decisions[5]):
        if a["tick"]!=b["tick"]:
            break
        if physical_first is None:
            diffs=[k for k in a["observation"] if k not in ("rules_version","revision") and a["observation"][k]!=b["observation"][k]]
            if diffs: physical_first={"tick":a["tick"],"changed":diffs}
        if policy_change is None and a["plan"]!=b["plan"]:
            policy_change=a["tick"]
    assert physical_first and policy_change
    events=sorted(set(scoreticks[4]+scoreticks[5]))
    first_score=next(t for t in events if bisect_right(scoreticks[4],t)!=bisect_right(scoreticks[5],t))
    results={}
    for s in range(42,48):
        for v in [4,5]:
            interventions=["livre","todas"]+(["1","10","100","controle1","controle10","controle100"] if s==42 else [])
            for m in interventions:
                p=HERE/f"v{v}-seed{s}-{m}.json"
                r=json.loads(p.read_text())
                assert (r["version"],r["seed"],r["gate"])==(v,s,m)
                tr=read_gz(p.with_suffix(".decisoes.jsonl.gz"))
                assert r["decisions"]==len(tr)-1 and tr[-1]==[r["tick"],r["score"],None,None,None]
                assert sum(1 for t,sc,redraw,veto,ok in tr if veto)==r["vetoed"]
                if m=='todas': assert r["accepted_disjoint"]==0 and r["vetoed"]==r["proposed_disjoint"]
                if m not in ('livre','todas'):
                    orig=read_gz(HERE/f"v{v}-seed{s}-livre.decisoes.jsonl.gz")
                    baseline={x[0]:x for x in orig}
                    before=[x for x in tr if x[0]<r["first_veto_tick"]]
                    assert before==orig[:len(before)]
                    x=baseline[r["first_veto_tick"]]
                    assert x[4] and bool(x[2])==(not m.startswith("controle")) and r["vetoed"]==1
                if v==5:
                    host=json.loads(p.with_suffix(".host.json").read_text())
                    assert host["boarded_on_inactive_edge"]==0 and host["boarded_on_unserved_physical_link"]==0 and host["boarded_withdrawing"]==0
                results[(s,v,m)]=r
    assert len(results)==36
    for v in [4,5]:
        n=results[(42,v,"livre")]["archived_decisions_matched"]
        assert n==len(decisions[v])
    local=[]
    for v in (4,5):
        for rank in ("1","10","100"):
            for m in (rank,"controle"+rank):
                r=results[(42,v,m)]
                t=r["first_veto_tick"]
                d=next(d for d in decisions[v] if d["tick"]==t)
                local.append({"versao":v,"intervencao":m,"tick":t,"score_final":r["score"],"plano_retido":d["plan"],"linhas_antes":d["observation"]["lines"]})
    mat={s:{v:{m:results[(s,v,m)]["score"] for m in ("livre","todas")} for v in (4,5)} for s in range(42,48)}
    inc=counts[4]["delivered"]-counts[5]["delivered"]
    after=len(scoreticks[4])-counts[4]["delivered"]
    full=len(scoreticks[4])-len(scoreticks[5])
    assert inc+after==full
    for v in (4,5):
        assert all(mat[s][v]["livre"]>mat[s][v]["todas"] for s in range(42,48))
    picks=sorted(set(range(0,max(x["tick"] for x in final.values())+1,900))|{x["tick"] for x in final.values()})
    points=[[t/3600,*(bisect_right(scoreticks[v],t) if t<=final[v]["tick"] else None for v in (4,5))] for t in picks]
    dr={v:dict(Counter(k for t,k in events)) for v,events in normalized.items()}
    summary={
        "partidas":len(results),"seed_principal":42,"ticks_por_segundo":60,
        "mapa":"London","modo":"Normal","treino_nas_partidas":False,
        "versoes":{"4":"a87b924","5":"56f5fa0"},
        "sha256":{"checkpoint":digest(CHECKPOINT),"python_v4":digest(next((ROOT/"python/minimetro_agent").glob("minimetro_native.*.so"))),"simulador_v5":digest(HERE/"simulador-v5-macos-arm64"),"replay_v4":digest(source(4)),"replay_v5":digest(source(5)),"eventos_v4":digest(v4events),"eventos_v5":digest(v5events)},
        "primeira_observacao_fisica_diferente":physical_first,"primeira_proposta_diferente_tick":policy_change,"primeiro_placar_diferente_tick":first_score,
        "fim":{v:{"tick":final[v]["tick"],"score":len(scoreticks[v])} for v in (4,5)},
        "eventos_ate_o_fim_comum":{"tick":dt,**counts},"eventos_em_cada_partida":dr,
        "embarques_em_trecho_inativo":{"v4":len(inactive4),"v4_primeiro":inactive4[0],"v4_ate_fim_comum":sum(r["tick"]<=dt for r in inactive4),"v5":len(inactive5)},
        "decomposicao_do_placar":{"vantagem_no_fim_comum":inc,"entregas_depois_do_fim_comum":after,"diferenca_final":full,"fracao_posterior":after/full},
        "bloquear_todas_as_propostas_com_troca_total":mat,
        "medianas_nas_cinco_seeds_vizinhas":{v:{m:median(mat[s][v][m] for s in range(43,48)) for m in ("livre","todas")} for v in (4,5)},
        "bifurcacoes_na_seed42":local,
        "ultimo_quadro_antes_da_derrota":{v:{"tick":decisions[v][-1]["tick"],"estacoes_com_pressao_maxima":[{k:s[k] for k in ("id","shape","pressure","queue_visible_count")} for s in decisions[v][-1]["observation"]["stations"] if s["pressure"]==1]} for v in (4,5)}
    }
    return summary,points

if __name__=="__main__":
    s,p=compare_and_check()
    write_json(HERE/"resultados.json",s)
    (HERE/"curvas.json").write_text(json.dumps(p,separators=(",",":"))+"\n")
    print(s["decomposicao_do_placar"],s["ultimo_quadro_antes_da_derrota"],len(p),s["medianas_nas_cinco_seeds_vizinhas"])
