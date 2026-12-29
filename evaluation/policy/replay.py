"""Run from SGMEA. Use the archived run7 code, frozen checkpoint, and exact effective validation set."""
from pathlib import Path
from types import SimpleNamespace
import hashlib,sys,json,torch
out=Path(__file__).resolve().parent
q=out.parents[1]/'output'/'MMEA_V38_run7_fit_20261224_2251'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
protocol=read(q/'protocol.json')
for name,h in protocol['code'].items():
    assert sha(q/'source'/name)==h
sys.path.insert(0,str(q/'source'))
import run, data_run7 as d
w=read(q/'selection.json')['winner']
a=SimpleNamespace(**read(q/w['trial']/'config.json'))
for k in ['root','replay','checkpoint','split_manifest']:
    setattr(a,k,Path(getattr(a,k)))
assert sha(a.checkpoint)==w['sha256'] and a.smoke==0
val=read(q/w['trial']/'validation.json')
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
model=run.restore(a).eval()
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
tasks,sets,src=d.manifest(a)
labels={ds:read(src/'labels'/(ds+'.json')) for ds in sets}
def load(t):
    status,item=d.load_case(t,a,src,labels,Counter())
    if status=='failed':
        assert d.key(t) in val['failed']
        return None
    assert status=='ready'
    dec=read(a.root/'runs'/t['cohort']/t['key']/'decision.json')
    return (*item,[{k:b[k] for k in ('modality','question','query')} for b in dec['branch_receipts']])
with ThreadPoolExecutor(16) as pool:
    items=list(filter(None,pool.map(load,[t for t in tasks if t['key'] in sets[t['dataset']]['validation']])))
raw,meta,queries=zip(*items)
b={k:torch.tensor([v[k] for v in raw]) for k in raw[0]}
assert run.evaluate(model,(b,list(meta)))==(val['metrics'],val['rows'])
print('Rows and metrics identical',len(meta),w['sha256'])
with torch.no_grad():
    inputs={k:x for k,x in b.items() if k!='gold'}
    x,z=model.initial(inputs)
    idx,ask,values=model.select(x,z,b['question'],b['pool'])
    assert torch.equal(ask,b['pool'].any(1))
    v,di,r=model.update(z,b['c0'],b['vote'],b['obs'],b['measure'],b['measured'])
    scores=z[:,None,:]+(v+di+r)
    pred=scores.argmax(-1)
    final=model.predict(inputs)[0]['full']
    assert torch.equal(pred[ask,idx[ask]],final[ask])
    assert torch.equal(final[~ask],z.argmax(-1)[~ask])
    rows=[]
    for i,m in enumerate(meta):
        row=dict(case=m['case'],gold=int(b['gold'][i]),initial=int(z[i].argmax()),full=int(final[i]),chosen=int(idx[i]) if ask[i] else None,branches=[])
        for j,qid in enumerate(m['questions']):
            assert b['pool'][i,j]
            row['branches'].append(dict(id=qid,**queries[i][j],value=float(values[i,j]),pred=int(pred[i,j]),vote=m['votes'][j]))
        rows.append(row)
with (out/'states.json').open('x') as f:json.dump(rows,f,ensure_ascii=False,indent=1)
