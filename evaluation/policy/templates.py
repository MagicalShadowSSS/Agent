from common import *
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from types import SimpleNamespace
from collections import Counter
for name in ['unified_agent_dependencies_py39','review_validation_dependencies_py39']:sys.path.insert(0,str(base/name))
sys.path[:0]=[str(snapshot),str(fit/'source')]
from unified_agent.modality_agents_fixed import Evidence
from partition_model_adapter import generated_source_query_available
from sequential_contracts import QUERY_KINDS
import torch,run,data_run7 as d
@lru_cache(None)
def images(cohort):return rd(src/'image_indices'/(cohort+'.json'))
def inputs(case):
    relpath=rel(case)
    inp=rd(src/'inputs'/relpath.with_suffix('.json'))
    ev=Evidence(inp,images(tasks[case]['cohort']))
    if tasks[case]['dataset'].startswith('FB'):ev.names['SRC']=[]
    contexts={}
    for i in range(3):
        path=root/'runs'/relpath/'calls'/f'{i:02d}_sequential_predictor.user.json'
        if not path.exists():break
        doc=rd(path)
        if doc.get('PREDICTOR_PHASE')!='question_generation':break
        contexts[doc['MODALITY']]=doc
    return inp,ev,contexts
def make(case):
    _,ev,contexts=inputs(case)
    qs=[]
    for m in d.MODES:
        available=('SRC' in ev.images and any(h in ev.images for h in H)) if m=='visual' else (bool(ev.indices['SRC',m].rows) and any(ev.indices[h,m].rows for h in H))
        if not available:continue
        assert m in contexts,(case,m,list(contexts))
        for hint in contexts[m].get('VISIBLE_SOURCE_QUERY_HINTS', [{}]):
            p=hint.get('predicate','').strip()
            if not p and m!='visual':continue
            query=dict(kind=QUERY_KINDS[m],focus=p if m!='visual' else 'SRC.image.preview')
            if m!='visual':query['candidate_focus']=p
            if m=='attribute':text=f"Does each candidate have the same value for '{p}' as SRC?"
            if m=='relation':
                direction={'in':'incoming','out':'outgoing'}.get(hint.get('direction'),'any')
                neighbor=hint.get('source_neighbor','any')
                query.update(direction=direction,neighbor=neighbor)
                text=f"Does each candidate have a relation equivalent to the SRC relation '{p}' (direction: {direction}, neighbor: {neighbor})?"
            if m=='visual':text='Does the image of each candidate depict the same subject as the SRC image?'
            q=dict(question_id=m+'.r1.1',modality=m,question=text,query=query,generated=True,observability='')
            if generated_source_query_available(ev,q):
                qs.append(q)
                break
    return qs
def restore():
    w=rd(fit/'selection.json')['winner']
    a=SimpleNamespace(**rd(fit/w['trial']/'config.json'))
    for key in ['root','replay','checkpoint','split_manifest']:setattr(a,key,Path(getattr(a,key)))
    assert hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()==w['sha256']
    return run.restore(a).eval()
if __name__=='__main__':
    features=rd(work/'features.json')
    states=list(features)
    for cohort in set(tasks[s]['cohort'] for s in states):images(cohort)
    with ThreadPoolExecutor(12) as ex: pools=list(ex.map(make,states))
    net=restore()
    b={k:torch.tensor([f[k] for f in features.values()]) for k in ['preview','retrieval','c0']}
    vec=torch.tensor([[d.question_features(q['question'],q['query'],q['modality']) for q in qs]+[[0.]*(d.WIDTH+3)]*(3-len(qs)) for qs in pools])
    mask=torch.tensor([[j<len(qs) for j in range(3)] for qs in pools])
    with torch.no_grad():
        x,z=net.initial(b)
        idx,ask,values=net.select(x,z,vec,mask)
    results={}
    for i,(case,qs) in enumerate(zip(states,pools)):
        results[case]=dict(pool=qs,question_pool_id=digest([case,qs]),values=values[i,:len(qs)].tolist(),chosen=int(idx[i]) if ask[i] else None)
    write(here/'fixed_plan.json',results)
    print('pool size',Counter(map(len,pools)),'selected',Counter(r['pool'][r['chosen']]['modality'] if r['chosen']!=None else None for r in results.values()))
