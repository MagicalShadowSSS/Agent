from common import *
import csv,random,math
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from statistics import mean
from zipfile import ZipFile,ZIP_DEFLATED
D,R,L,F,Q='Direct Ranking','Random Selection','LLM Selection','Fixed Questions + Value Selection','QGEA'
seeds=range(42,52)
def table(path,rows):
    with path.open('x',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def metrics(ds,policy,seed,rows):
    n=len(rows)
    pre=sum(r['initial_rank']==1 for r in rows)
    post=sum(r['final_rank']==1 for r in rows)
    good=sum(r['initial_rank']>1==r['final_rank'] for r in rows)
    bad=sum(r['initial_rank']==1<r['final_rank'] for r in rows)
    assert post-pre==good-bad
    first=mean(1/r['initial_rank'] for r in rows)
    last=mean(1/r['final_rank'] for r in rows)
    return dict(dataset=ds,policy=policy,seed=seed,n=n,initial_hits1=pre/n,hits1=post/n,initial_mrr=first,mrr=last,gain_hits1=(post-pre)/n,gain_mrr=last-first,corrections=good,regressions=bad,net_gain=good-bad,correction_rate=good/(n-pre),regression_rate=bad/pre,query_coverage=mean(r['query_executed'] for r in rows),mean_queries=mean(r['num_queries'] for r in rows))
def report(dest,required=False):
    data=rd(here/'dynamic.json')
    plan=rd(here/'fixed_plan.json')
    assert list(plan)==[r['case'] for r in data] and len(data)==1496
    def get(case):
        def one(name):
            f=work/name/case/'result.json'
            return rd(f) if f.exists() else None
        return one('llm'),one('fixed')
    with ThreadPoolExecutor(12) as ex: results=list(ex.map(get,plan))
    counts=[sum(x[i] is not None for x in results) for i in (0,1)]
    print('LLM and fixed',counts,flush=True)
    if required:assert counts==[1496,1496]
    rows=[];branches=[];pools=[];progress=[]
    datasets=['zh_en','ja_en','fr_en','FBDB15K','FBYG15K']
    for s,(ll,fx) in zip(data,results):
        case=s['case']; f=plan[case]
        def add(policy,selector,source,qs,pid,selected,rr,pred,seed='',called=''):
            assert (rr==1)==(pred==s['gold_entity'])
            assert (not selected and (rr,pred)==(s['initial_rank'],s['initial_pred'])) or selected in [q['question_id'] for q in qs]
            assert pred in s['candidates'] and (rr==s['initial_rank'] if s['initial_rank']>10 else 1<=rr<=10)
            rows.append(dict(dataset=s['dataset'],entity_id=s['entity_id'],policy=policy,seed=seed,gold_entity=s['gold_entity'],initial_rank=s['initial_rank'],final_rank=rr,initial_pred=s['initial_pred'],final_pred=pred,num_queries=int(bool(selected)),query_executed=int(bool(selected)),question_pool_id=pid,selector=selector,question_source=source,selected_question_id=selected,pool_size=len(qs),case=case,split='validation',initial_order_id=digest(s['initial_order']),llm_selector_called=called))
        for name,obj in [('dynamic',s),('fixed',f)]:
            assert obj['question_pool_id']==digest([case,obj['pool']])
            pools.append(dict(case=case,question_pool_id=obj['question_pool_id'],question_source=name,questions=obj['pool']))
        init=(s['initial_rank'],s['initial_pred'])
        add(D,'none','none',[],'','',*init)
        ids=list(s['outcomes'])
        assert ids==[q['question_id'] for q in s['pool']]
        def dyn(policy,selector,selected,seed='',called=''):
            add(policy,selector,'dynamic',s['pool'],s['question_pool_id'],selected,*s['outcomes'].get(selected,init),seed,called)
        dyn(Q,'EVSI',s['chosen'])
        for seed in seeds:
            selected=random.Random(digest([seed,case])).choice(ids) if ids else ''
            dyn(R,'uniform',selected,seed)
        for qid in ids or ['']:
            rr,pred=s['outcomes'].get(qid,init)
            branches.append(dict(case=case,dataset=s['dataset'],entity_id=s['entity_id'],question_pool_id=s['question_pool_id'],question_id=qid,initial_rank=init[0],final_rank=rr,final_pred=pred,weight=1/max(1,len(ids))))
        if ll:
            assert ll['case']==case and ll['question_pool_id']==s['question_pool_id'] and bool(ll['selected'])==bool(ids)
            dyn(L,'Qwen3-VL-8B-Instruct',ll['selected'] or '',called=int(ll['called']))
        if fx:
            assert fx['case']==case and fx['question_pool_id']==f['question_pool_id']
            selected=fx['selected'] or ''
            assert selected==(f['pool'][f['chosen']]['question_id'] if f['chosen'] is not None else '')
            rr,pred=init
            if selected:
                order=fx['final_order']
                assert sorted(order)==sorted(s['candidates'])
                rr=order.index(s['gold_entity'])+1 if s['gold_entity'] in order else init[0]
                pred=order[0]
            add(F,'EVSI','fixed',f['pool'],f['question_pool_id'],selected,rr,pred)
        progress.append(dict(case=case,llm_done=int(bool(ll)),fixed_done=int(bool(fx)),fixed_selected=f['pool'][f['chosen']]['question_id'] if f['chosen']!=None else '',fixed_pool_id=f['question_pool_id'],dynamic_pool_id=s['question_pool_id']))
    groups=defaultdict(list)
    for row in rows: groups[row['policy'],row['seed']].append(row)
    assert len(set((r['case'],r['policy'],r['seed']) for r in rows))==len(rows)
    active=[k for k,g in groups.items() if len(g)==1496]
    complete={k[0] for k in active}
    if required:assert len(rows)==1496*(len(seeds)+4)
    dest.mkdir(parents=True,exist_ok=False)
    table(dest/'entity_policy.csv',[r for r in rows if r['policy'] in complete])
    if len(complete)<5:
        partial=[r for r in rows if r['policy'] not in complete]
        if partial:table(dest/'in_progress.csv',partial)
    table(dest/'coverage.csv',progress)
    table(dest/'uniform_branches.csv',branches)
    write(dest/'question_pools.json',pools)
    byseed=[];summary=[];exact=[]
    for ds in datasets+['Overall']:
        for k in active:
            sub=[r for r in groups[k] if ds=='Overall' or r['dataset']==ds]
            a=metrics(ds,*k,sub)
            byseed.append(a)
            if k[0]!=R: summary.append(a)
        randoms=[a for a in byseed if a['dataset']==ds and a['policy']==R]
        assert len(randoms)==len(seeds)
        summary.append({k:(ds if k=='dataset' else R if k=='policy' else 'mean_42_to_51' if k=='seed' else mean(r[k] for r in randoms)) for k in randoms[0]})
        sub=[r for r in branches if ds=='Overall' or r['dataset']==ds]
        n=len(set(r['case'] for r in sub))
        assert math.isclose(sum(r['weight'] for r in sub),n)
        corr=math.fsum(r['weight'] for r in sub if r['initial_rank']>1==r['final_rank'])
        reg=math.fsum(r['weight'] for r in sub if r['initial_rank']==1<r['final_rank'])
        exact.append(dict(dataset=ds,n=n,hits1=math.fsum(r['weight'] for r in sub if r['final_rank']==1)/n,mrr=math.fsum(r['weight']/r['final_rank'] for r in sub)/n,corrections=corr,regressions=reg))
    assert exact[-1]['corrections']==5.5 and exact[-1]['regressions']==8.5
    table(dest/'metrics.csv',summary)
    table(dest/'metrics_by_seed.csv',byseed)
    table(dest/'uniform_expectation.csv',exact)
    for a in summary:
        if a['dataset']=='Overall':print(a['policy'],a['hits1'],a['mrr'],a['corrections'],a['regressions'])
    if (here/'plots.py').exists():
        from plots import plots
        plots(summary,dest,complete)
    with ZipFile(dest.with_suffix('.zip'),'x',ZIP_DEFLATED) as z:
        for path in list(dest.iterdir())+list(here.glob('*.py'))+list(here.glob('*.md'))+[here/'fixed_plan.json',here/'dynamic.json']:
            z.write(path,path.name)
if __name__=='__main__':report(here/sys.argv[1],'--require-all' in sys.argv)
