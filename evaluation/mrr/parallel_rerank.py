from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
t=Path(__file__).with_name('rerank.py').read_text()
exec(t.split("data,report=d.load")[0])
tasks,sets,src=d.manifest(a)
labels={ds:read(src/'labels'/(ds+'.json')) for ds in sets}
def load(t):
    status,item=d.load_case(t,a,src,labels,Counter())
    if status=='failed':
        assert d.key(t) in val['failed']
        return None
    assert status=='ready'
    inp=read(src/'inputs'/t['cohort']/(t['key']+'.json'))
    return item[0],item[1],inp['source']
items=[]
with ThreadPoolExecutor(16) as pool:
    for i,item in enumerate(pool.map(load,[t for t in tasks if t['key'] in sets[t['dataset']]['validation']])):
        if item:items.append(item)
        if (i+1)%250==0:print('loaded',i+1,flush=True)
raw,meta,uris=zip(*items)
b={k:torch.tensor([v[k] for v in raw]) for k in raw[0]}
data={'validation':(b,list(meta))}
code=t[t.index('assert run.evaluate'):].replace("    inp=read(src/'inputs'/t['cohort']/(t['key']+'.json'))","    inp={'source':uris[i]}")
exec(code)
