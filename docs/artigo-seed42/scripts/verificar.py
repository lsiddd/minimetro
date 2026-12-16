"""Check the 36 archived interventions, native v5 service, milestones, checkpoint and images."""
from pathlib import Path
import collections,gzip,json,runpy,hashlib,struct,math
from analise import ROOT,D,main,rows,read,replay,eventlog

def same_summary(actual, expected):
    """Counters and labels must be exact. Allow rounding variation in float sums."""
    assert type(actual) is type(expected), (actual, expected)
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for k in expected:
            same_summary(actual[k], expected[k])
    elif isinstance(expected, list):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            same_summary(a, b)
    elif isinstance(expected, float):
        assert math.isclose(actual, expected, abs_tol=1e-12, rel_tol=1e-12), (actual, expected)
    else:
        assert actual == expected, (actual, expected)

def check():
    summary, _, _ = main()
    same_summary(json.loads(json.dumps(summary)), read('analise-do-artigo.json'))
    prev=runpy.run_path(str(D/'verificar-v5-original.py'))
    # The supplied evidence uses two different original file-naming conventions.
    def stream(seed,kind):
        if seed==42:path=D/('replay-v5.jsonl.gz' if kind=='episode' else 'eventos-v5.jsonl.gz')
        else:path=D/f'seed{seed}.{kind}.jsonl.gz'
        with gzip.open(path,'rt') as f:yield from map(json.loads,f)
    verify=prev['verify'];verify.__globals__['records']=stream
    for seed,score,n in [(42,908,1985),(43,752,1751)]:
        z=verify(seed);assert z['valid_boardings']==n and z['score']==score
    R=rows('36-partidas.jsonl');counts=collections.Counter()
    by={(r['version'],r['seed'],r['gate']):r for r in R};assert len(by)==36
    decr={v:replay(v)[0] for v in [4,5]}
    # Opening, atomic redraw orders and the final half-minute as recorded.
    v4 = {d['tick']: d for d in decr[4]}
    assert all(not s['queue'] for s in v4[0]['observation']['stations'])
    opening = v4[0]['plan']['actions']
    assert v4[0]['outcomes']['accepted'] and opening[0]['stops']==[2,3] and opening[1]['to']==2
    redraws = [d for d in decr[4] if d['outcomes']['accepted']
               and any(a['type']=='set_line' for a in d['plan']['actions'])]
    assert len(redraws)==1123 and all(any(a['type'] in {'deploy_train_at','move_train_to'}
                                          for a in d['plan']['actions']) for d in redraws)
    order = v4[74120]
    assert order['outcomes']['accepted']
    assert order['plan']['actions'][0]['stops']==[27,35] and order['plan']['actions'][1]['to']==27
    for t,score,n,pressure in [(74100,2351,11,29/64),(74220,2360,7,29/64),
                              (75600,2452,11,62/64),(75880,2462,11,1)]:
        ob=v4[t]['observation']
        st=next(x for x in ob['stations'] if x['id']==27)
        assert (ob['score'],len(st['queue']),st['pressure'],st['shape'])==(score,n,pressure,'Circle')
    def disjoint(d):
        ls={r['index']:set(r['stops']) for r in d['observation']['lines']}
        return any(ls[a['line']] and a['stops'] and ls[a['line']].isdisjoint(a['stops']) for a in d['plan']['actions'] if a['type']=='set_line')
    def retained(d):
        ls={r['index']:set(r['stops']) for r in d['observation']['lines']}
        changes=[a for a in d['plan']['actions'] if a['type']=='set_line']
        return changes and all(ls[a['line']] & set(a['stops']) and ls[a['line']]!=set(a['stops']) for a in changes)
    for (v,s,m),r in by.items():
        head=f'partidas/v{v}-seed{s}-{m}';assert r==read(head+'.json')
        tr=rows(head+'.decisoes.jsonl.gz');assert tr[-1]==[r['tick'],r['score'],None,None,None]
        assert len(tr)==1+r['decisions'] and sum(bool(x[3]) for x in tr)==r['vetoed']
        assert sum(bool(x[2]) and not x[3] and x[4] for x in tr)==r['accepted_disjoint']
        if m=='todas':assert r['vetoed']==r['proposed_disjoint'] and r['accepted_disjoint']==0
        if s==42 and m=='livre':
            raw=decr[v]
            original=[[d['tick'],d['observation']['score'],bool(disjoint(d)),False,d['outcomes']['accepted']] for d in raw]
            assert tr[:-1]==original
        if m not in ('todas','livre'):
            assert s==42
            rank=int(m.removeprefix('controle'))
            rr=[d for d in decr[v] if d['outcomes']['accepted']]
            orig=[d for d in rr if disjoint(d)][rank-1]
            if m.startswith('controle'):
                types=lambda d:[a['type'] for a in d['plan']['actions']]
                poss=[d for d in rr if types(d)==types(orig) and retained(d)]
                chosen=min(poss,key=lambda d:(abs(d['tick']-orig['tick']),d['tick']))
            else:chosen=orig
            t=chosen['tick'];assert t==r['first_veto_tick'] and r['vetoed']==1
            before=[z for z in tr if z[0]<t];ref=rows(f'partidas/v{v}-seed42-livre.decisoes.jsonl.gz')
            assert before==ref[:len(before)] and tr[len(before)][3:]==[True,True]
        if v==5:
            h=read(head+'.host.json')
            for k in ['boarded_on_unserved_physical_link','boarded_while_withdrawing','boarded_at_wrong_origin','boarded_on_inactive_edge']:
                assert h.get(k, h.get('boarded_withdrawing') if k=='boarded_while_withdrawing' else None)==0
            events=rows(head+'.events.jsonl.gz');b=[e for e in events if e[2]=='boarded']
            assert all(e[9] and e[10] and not e[11] and e[14] for e in b)
            assert len(b)==h['boarded'] and h['delivered']==r['score'] and h['tick']==r['tick']
        counts[v]+=1
    assert counts=={4:18,5:18}
    old=read('auditoria-da-correcao.json');pause=read('stats-control.json')
    assert old['completed']['both_ends_removed_disallow_new_boardings']==pause and (pause['score'],pause['tick'])==(1383,57171)
    q=read('pesos.json');w=q['weights'];assert len(w)==76 and q['training_rules_version']==3 and all(abs(i-.03)<1e-12 for i in w[-2:])
    wm=read('manifesto-v5.json')['checkpoint'];assert hashlib.sha256(struct.pack('<76d',*w)).hexdigest()==wm['weights_sha256_float64_le']
    idx=[d for d in read('capturas.json')];assert len(idx)==32 and len({r['sha256'] for r in idx})==30
    for r in idx:assert hashlib.sha256((ROOT/'capturas'/r['arquivo']).read_bytes()).hexdigest()==r['sha256']
    ev=list(eventlog(4));b=[t for t,k,*_ in ev if k=='delivered'];assert [b[i-1] for i in (100,500,1000,1500,2000,2465)]==[12784,32022,47130,58751,68226,75897]
    raw={v:[d for d in decr[v]] for v in (4,5)}; bad=next((a,b) for a,b in zip(raw[4],raw[5]) if {k:j for k,j in a['observation'].items() if k not in ('revision','rules_version')}!={k:j for k,j in b['observation'].items() if k not in ('revision','rules_version')})
    assert bad[0]['tick']==bad[1]['tick']==300 and next(a['tick'] for a,b in zip(raw[4],raw[5]) if a['plan']!=b['plan'])==360
    table=read('intervencoes.json')['bloquear_todas_as_propostas_com_troca_total']
    for s in range(42,48):
        for v in (4,5):
            for m in ('todas','livre'):assert table[str(s)][str(v)][m]==by[v,s,m]['score']
    print('Verificados 36/36 casos, 18/18 rastros de serviço v5, reconstrução independente nas seeds 42 e 43, 76 pesos e 32/32 capturas.')
if __name__=='__main__':check()
