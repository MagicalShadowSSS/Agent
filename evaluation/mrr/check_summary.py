from pathlib import Path
import json,csv,math
out=Path(__file__).resolve().parent
read=lambda name:json.loads((out/name).read_bytes())
dslist=['FBDB15K','FBYG15K','fr_en','ja_en','zh_en']
scores={d:read(d+'.json') for d in dslist}
top=read('top10.json')
detail=[]
for d,a in scores.items():
    print(d,a['differences'],a['max_score_delta'])
    gold=json.loads((Path("output/qwen_clip_h10_agent_1000_each_20261215/agent_source/labels")/(d+".json")).read_bytes())
    checked=set()
    for line in (Path("output/candidate_encoder_swap_probe_20261215/qwen_clip_all/rankings/all")/(d+".jsonl")).open():
        rec=json.loads(line)
        src=rec["source"].strip("<>")
        if src not in gold: continue
        old=[uri.strip("<>") for uri in rec["rank"]]
        rank=a["ranks"][src]
        if gold[src] in old:
            assert rank==old.index(gold[src])+1
        else:
            assert rank>20
        checked.add(src)
    assert len(checked)==len(gold)==1000
for row in top:
    ds,case=row['case'].split('/')
    base=scores[ds]['ranks'][row['source']]
    r=row['ranks']
    assert r['retrieval']==(base if base<=10 else None)
    assert all((v is None)==(base>10) for v in r.values())
    detail.append(dict(case=row['case'],**{k:v if v is not None else base for k,v in r.items()}))
arms=list(top[0]['ranks'])
def metrics(ranks):
    n=len(ranks)
    return [n,sum(x==1 for x in ranks),sum(x<=10 for x in ranks),math.fsum(1/x for x in ranks)/n,math.fsum(1/x for x in ranks if x<=10)/n]
res=[]
for ds in dslist+['pooled']:
    s=[r for r in detail if ds=='pooled' or r['case'].split('/')[0]==ds]
    for arm in arms:
        m=metrics([a[arm] for a in s])
        res.append(['validation',ds,arm]+m)
        if arm in ('full','initial','retrieval','obs_only','vote_only'):
            print(ds,arm,*m)
    base=[x for k,a in scores.items() if ds=='pooled' or k==ds for x in a['ranks'].values()]
    res.append(['all_sources',ds,'retrieval']+metrics(base))
assert res[-1][3:6]==[5000,4570,4851]
assert res[-2][3:6]==[1496,1437,1454]
with (out/'validation_ranks.csv').open('x',newline='') as f:
    w=csv.DictWriter(f,fieldnames=['case']+arms);w.writeheader();w.writerows(detail)
with (out/'mrr.csv').open('x',newline='') as f:
    w=csv.writer(f);w.writerow(['cohort','dataset','method','n','hits1_count','hits10_count','MRR','MRR@10']);w.writerows(res)
