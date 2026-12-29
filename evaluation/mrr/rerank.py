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
data,report=d.load(a,['validation'])
assert not report['pending'] and report['failed']==val['failed']
b,meta=data['validation']
assert run.evaluate(model,data['validation'])==(val['metrics'],val['rows'])
print('All validation rows and saved metrics match.',flush=True)
tasks={d.key(t):t for t in read(a.root/'tasks.json')}
src=Path(read(a.root/'protocol.json')['source'])
with torch.no_grad():
    inputs={k:x for k,x in b.items() if k!='gold'}
    x,z=model.initial(inputs)
    idx,ask,_=model.select(x,z,inputs['question'],inputs['pool'])
    i=ask.nonzero(as_tuple=True)[0]
    picked=[inputs[k][i,idx[i]][:,None] for k in ('vote','obs','measure','measured')]
    u=z[i]
    v,direct,r=model.update(u,inputs['c0'][i],*picked)
    _,_,r0=model.update(u,inputs['c0'][i],*picked,with_vote=False)
    scores={'retrieval':inputs['retrieval'],'initial':z}
    for name,delta in dict(vote_only=v,obs_only=direct+r0,direct_only=direct,learned_only=r0,full=v+direct+r).items():
        scores[name]=z.clone()
        scores[name][i]=u+delta[:,0]
    assert all(torch.isfinite(t).all() for t in scores.values())
    orders={k:torch.argsort(t,dim=1,descending=True,stable=True).tolist() for k,t in scores.items()}
rows=[]
for i,row in enumerate(val['rows']):
    t=tasks[row['case']]
    inp=read(src/'inputs'/t['cohort']/(t['key']+'.json'))
    assert orders['retrieval'][i]==list(range(10))
    y=int(b['gold'][i])
    ranks={}
    for k,order in orders.items():
        assert d.H[order[i][0]]==row['predictions'][k]
        ranks[k]=order[i].index(y)+1 if y>=0 else None
    rows.append(dict(case=row['case'],source=inp['source'],ranks=ranks))
assert len(rows)==1496
with (out/'top10.json').open('x') as f:json.dump(rows,f)
print('Top10 verified',len(rows),flush=True)
