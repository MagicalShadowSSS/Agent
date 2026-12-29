from common import *
import csv
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import torch
sys.path.insert(0,str(fit/'source'))
import run,data_run7 as d
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for name,h in rd(fit/'protocol.json')['code'].items():assert sha(fit/'source'/name)==h
w=rd(fit/'selection.json')['winner']
a=SimpleNamespace(**rd(fit/w['trial']/'config.json'))
for key in ['root','replay','checkpoint','split_manifest']:setattr(a,key,Path(getattr(a,key)))
assert sha(a.checkpoint)==w['sha256']
val=rd(fit/w['trial']/'validation.json')
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
net=run.restore(a).eval()
ts,sets,source=d.manifest(a)
labels={ds:rd(src/'labels'/(ds+'.json')) for ds in sets}
states=rd(prev/'states.json')
archive={row['case']:row for row in csv.DictReader((ranks/'validation_ranks.csv').open())}
def load(s):
    case=s['case'];t=tasks[case]
    assert t['key'] in sets[t['dataset']]['validation']
    status,(x,m)=d.load_case(t,a,src,labels,Counter())
    assert status=='ready' and m['questions']==[b['id'] for b in s['branches']]
    inp=rd(src/'inputs'/rel(case).with_suffix('.json'))
    uris=[c['uri'] for c in inp['candidates']]
    gold=labels[t['dataset']][inp['source']]
    return x,m,uris,inp['source'],gold
with ThreadPoolExecutor(16) as ex:
    data=list(ex.map(load,states))
raw,meta,uris,sources,golds=zip(*data)
b={k:torch.tensor([v[k] for v in raw]) for k in raw[0]}
assert run.evaluate(net,(b,list(meta)))==(val['metrics'],val['rows'])
with torch.no_grad():
    inputs={k:v for k,v in b.items() if k!='gold'}
    x,z=net.initial(inputs)
    v,di,r=net.update(z,b['c0'],b['vote'],b['obs'],b['measure'],b['measured'])
    scores=z[:,None,:]+(v+di+r)
    assert torch.isfinite(scores).all()
    first=z.argsort(dim=-1,descending=True,stable=True).tolist()
    final=scores.argsort(dim=-1,descending=True,stable=True).tolist()
rows=[]
for i,s in enumerate(states):
    case=s['case'];ref=archive[case]; y=int(b['gold'][i])
    def rank(order):return order.index(y)+1 if y>=0 else int(ref['retrieval'])
    assert rank(first[i])==int(ref['initial']) and first[i][0]==s['initial']
    assert (y<0 and rank(first[i])>10) or uris[i][y]==golds[i]
    qs=pool(s)
    row=dict(case=case,dataset=case.split('/')[0],entity_id=sources[i],gold_entity=golds[i],initial_rank=rank(first[i]),initial_pred=uris[i][first[i][0]],initial_order=[uris[i][j] for j in first[i]],candidates=uris[i],question_pool_id=digest([case,qs]),pool=qs,chosen=qs[s['chosen']]['question_id'] if qs else '',outcomes={})
    for j,q in enumerate(qs):
        assert final[i][j][0]==s['branches'][j]['pred']
        row['outcomes'][q['question_id']]=[rank(final[i][j]),uris[i][final[i][j][0]]]
    assert row['outcomes'].get(row['chosen'],[row['initial_rank']])[0]==int(ref['full'])
    rows.append(row)
assert len(set((r['dataset'],r['entity_id']) for r in rows))==1496
write(here/'dynamic.json',rows)
write(work/'features.json',{s['case']:dict(preview=raw[i]['preview'],retrieval=raw[i]['retrieval'],c0=raw[i]['c0']) for i,s in enumerate(states)})
print('verified',len(rows),w['sha256'])
