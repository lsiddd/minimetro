"""Análise estritamente offline do material suplementar. Python 3.10+, biblioteca padrão."""
import bisect, collections, gzip, hashlib, json, math, statistics
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
D=ROOT/"dados"

def read(name):
    return json.loads((D/name).read_text())

def rows(name):
    p=D/name
    with (gzip.open(p,"rt") if name.endswith(".gz") else p.open()) as f:
        return list(map(json.loads,f))

def replay(v):
    path=f"replay-v{v}.jsonl.gz"
    r=rows(path)
    assert r[0]["seed"]==42 and r[0]["rules_version"]==v and r[-1]["terminal"]
    return r[1:-1], r[-1]

def eventlog(v):
    if v==4:
        for e in rows("eventos-v4.jsonl.gz"):
            leg=tuple(e["leg_after_tick"] or []);st=e["active_stops"]
            if e["kind"]=="board":
                assert len(leg)==2
            on=any(z==leg or z==leg[::-1] for z in zip(st,st[1:]))
            yield (e["tick"],e["kind"],e["line"],on,e["both_ends_off_route_after_tick"],e["station"])
    else:
        for e in rows("eventos-v5.jsonl.gz"):
            yield (e[0],{"boarded":"board","transferred":"transfer","delivered":"delivered"}[e[2]],e[3],e[9],bool(e[6]) and not set(e[6])&set(e[7]),e[5])

def describe(version, decisions, end, es):
    by=collections.defaultdict(list)
    for e in es:by[e[1]].append(e[0])
    assert all(sorted(t)==t for t in by.values())
    assert all(d["observation"]["score"]==bisect.bisect_right(by["delivered"],d["tick"]) for d in decisions)
    assert end["score"]==len(by["delivered"])
    c=collections.Counter();edits=collections.defaultdict(list);pairs=set();raw=[];station_ids=set()
    for d in decisions:
        o=d["observation"];t=d["tick"];ac=d["plan"]["actions"];st={s["id"]:s for s in o["stations"]};ls={l["index"]:set(l["stops"]) for l in o["lines"]}
        assert all(not l["closed"] for l in o["lines"])
        if not d["outcomes"]["accepted"]: c["refused"]+=1;continue
        if ac==[{"type":"wait"}]:c["wait"]+=1
        for a in ac:
            if a["type"] in ("deploy_train_at","move_train_to"):
                assert a["fraction"]==1
                c[a["type"]]+=1
            if a["type"]!="set_line":continue
            i=a["line"];q=set(a["stops"]);assert len(q)==2 and q!=ls[i]
            c["edits"]+=1;c["disjoint"]+=bool(ls[i] and not(q&ls[i])); pairs.add(tuple(sorted(q)));station_ids|=q
            if edits[i]:raw.append(t-edits[i][-1])
            edits[i].append(t)
            move=next(b for b in ac if b["type"] in ("deploy_train_at","move_train_to"))
            target=st[move["to"]];other=st[move["from"]];c["matches"]+=other["shape"] in target["queue"]
            c["max_queue"]+=len(target["queue"])==max(len(s["queue"]) for s in st.values())
    c.update({"unique_pairs":len(pairs),"unique_stations_reached_by_edits":len(station_ids),"duration_count":len(raw),
              "median_route_ticks":statistics.median(raw),"scores":len(by["delivered"]),"decisions":len(decisions)})
    return dict(c),raw

def worked(decisions):
    w=read("pesos.json")["weights"];last_train={};last_pick={};last_line={};att=None;last_target=None;failed=False
    dot=lambda a,b:sum(x*y for x,y in zip(a,b))
    for d in decisions:
        t=d["tick"];o=d["observation"];s=o["stations"];tr=o["trains"];first=second=0.;critical=None
        for k in s:
            p=k["pressure"]
            if p>first:second,first,critical=first,p,k["id"]
            elif p>second:second=p
        age=t-att if att is not None else 2**64-1
        f=[1,first,first**2,second,(first-second)*(critical!=last_target),sum(k["pressure"]>.55 for k in s)/3,max(len(k["queue"]) for k in s)/8,len(tr)/7,failed,o["stock"]["locomotives"]>0]
        clock=dot(w[48:58],f);gate=age/60-1+clock
        if t==19100:break
        if age>=180 or gate>=0 or o["upgrade_offers"]:
            att=t;failed=not d["outcomes"]["accepted"]
        if d["outcomes"]["accepted"]:
            for a in d["plan"]["actions"]:
                ty=a["type"]
                if ty in ("deploy_train_at","move_train_to"):last_pick[a["to"]]=t;last_target=a["to"]
                if ty in ("deploy_train_at","move_train_to","set_line"):last_line[a["line"]]=t
                if ty=="move_train_to":last_train[a["train"]]=t
    assert t==19100
    st={v["id"]:v for v in s};ln={l["index"]:l["stops"] for l in o["lines"]};fleet={l:[v for v in tr if v["line"]==l] for l in ln}
    dist=lambda a,b:math.hypot(a["x"]-b["x"],a["y"]-b["y"]); travel=lambda a,b:dist(st[a],st[b])/65+3
    lost={};nearest=collections.defaultdict(lambda:1000);svc=collections.Counter();covers=collections.Counter();donor={}
    for l,stops in ln.items():
        group=fleet[l];shapes={st[i]["shape"] for i in stops}
        rate=len(group)*24/max(3,sum(travel(i,j) for i,j in zip(stops,stops[1:]))) if group and len(stops)>=2 else 0
        lost[l]=sum((sum(x in shapes for x in st[i]["queue"])/4+.2)*rate/(1+rate) for i in stops) if rate else 0
        donor[l]=sum(st[i]["pressure"]**2 for i in stops)/len(group) if rate else 0
        if rate:
            for i in stops:
                covers[i]+=1;nearest[i]=min(nearest[i],*(dist(st[i],ta) for ta in group))
                for shape in shapes:svc[i,shape]+=rate
    route,move=d["plan"]["actions"];l=route["line"];i=move["to"];j=move["from"];A=st[i];B=st[j];q=len(A["queue"]);b=A["queue"].count(B["shape"]);p=A["pressure"];u=b/(1+svc[i,B["shape"]]);rt=travel(i,j);r=1/(1+(t-last_pick[i])/80) if i in last_pick else 0
    urg=1/(1.05-p)-1/1.05;exc=max(0,q-(18 if A["interchange"] else 6))
    f=[1,b/4,q/6,p,p*b/5,u/4,u*p/4,rt/20,b/(1+rt/10)/4,B["queue"].count(A["shape"])/4,1,lost[l],len(ln[l])/5,not covers[i],nearest[i]/(nearest[i]+160),not ln[l],q/(18 if A["interchange"] else 6),(A["shape"]=="Circle")*b/5,t-last_line[l]<600,min(b,6)/6]
    cf=[urg*min(b,6)/6,urg*(min(b,6)>=max(1,exc)),r,r*urg,sum(sum(map(len,v["passengers"])) for v in fleet[l])/12,min(b,exc)/6]
    common=dot(w[:20],f)+dot(w[33:39],cf);scores={}
    for v in tr:
        k=v["line"];n=sum(map(len,v["passengers"]));recent=v["id"] in last_train and t-last_train[v["id"]]<600
        vf=[0,n/6,k==l,k==l and dist(v,A)<100,recent,lost[k]/max(1,len(fleet[k])) if k!=l else 0,min(b,6*(1+v["carriages"]))/6]
        adj=dot(w[20:27],vf)+dot(w[45:48],[donor[k]*(k!=l),n/6,urg*(n==0)])
        scores[v["id"]]={"line":k,"onboard":n,"distance":dist(v,A),"vehicle":adj,"score":common+adj}
    assert scores[130]["score"]==scores[131]["score"] and round(common,2)==4.71 and move["train"]==130
    return {"tick":t,"age":age,"gate":gate,"action":d["plan"],"route_score":common,"fleet":scores,"route_terms":[x*y for x,y in zip(w[:20],f)]}

def main():
    legacy=read("intervencoes.json");catalog=rows("36-partidas.jsonl")
    assert len({(r["version"],r["seed"],r["gate"]) for r in catalog})==len(catalog)==36
    both={};time={};all_raw={};all_events={};ds={}
    for v in (4,5):
        dec,fin=replay(v);ds[v]=dec;ev=list(eventlog(v));all_events[v]=ev
        both[v],all_raw[v]=describe(v,dec,fin,ev)
        expected=legacy["sha256"][f"replay_v{v}"]
        assert hashlib.sha256(gzip.decompress((D/f"replay-v{v}.jsonl.gz").read_bytes())).hexdigest()==expected
        accepted=sum(d["outcomes"]["accepted"] for d in dec)
        assert accepted+both[v]["refused"]==len(dec)
        assert next(r for r in catalog if (r["version"],r["seed"],r["gate"])==(v,42,"livre"))["archived_decisions_matched"]==len(dec)
        for k,ref in legacy["eventos_ate_o_fim_comum"][str(v)].items():
            assert sum(t<=47128 and kind==k for t,kind,*z in ev)==ref
        assert sum(k=="board" and not on for t,k,l,on,b,s in ev)=={4:304,5:0}[v]
    assert (both[4]["disjoint"],both[4]["unique_pairs"],both[4]["median_route_ticks"],both[4]["matches"],both[4]["max_queue"])==(940,164,140,1072,437)
    assert (both[5]["disjoint"],both[5]["unique_pairs"],both[5]["median_route_ticks"])==(565,64,120)
    assert (len(all_raw[4]),len(all_raw[5]))==(1120,686)
    hold={}
    for name in ["cert","confirm"]:
        panel=rows("painel-"+name+".jsonl");hold[name]={"n":len(panel),"mean":statistics.mean(r["score"] for r in panel),"seeds":[r["seed"] for r in panel]}
    assert not set(hold["cert"]["seeds"])&set(hold["confirm"]["seeds"])
    out={"versoes":both,"decisao":worked(ds[4]),"paineis":hold,"sem_arestas_ativas_v4_por_cor":dict(collections.Counter(l for t,k,l,on,b,s in all_events[4] if k=="board" and not on))}
    return out,all_raw,all_events
if __name__=="__main__":
    summary, _, _ = main()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
