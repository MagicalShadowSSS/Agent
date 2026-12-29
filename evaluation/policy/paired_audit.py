"""Recheck the two comparisons and report common-support subsets, without conditioning on outcomes."""
from common import *
from export import D,R,L,F,Q,metrics,table,seeds
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict,Counter
from statistics import mean
from zipfile import ZipFile,ZIP_DEFLATED
import random, csv, math, shutil

def readcsv(path):
    with path.open(encoding='utf-8-sig') as fp:return list(csv.DictReader(fp))
def check_flags(b):
    out=b['reader_output']
    return (int(bool(out.get('valid'))),int(bool(out.get('source_available'))),int(bool(b.get('prediction'))))
def read_receipts(s):
    case=s['case']
    bs=rd(root/'runs'/rel(case)/'decision.json')['branch_receipts']
    assert [(b['question_id'],b['question'],b['query'],b['modality']) for b in bs]==[(b['question_id'],b['question'],b['query'],b['modality']) for b in s['pool']]
    return {b['question_id']:check_flags(b) for b in bs}
def check_fx(case,plan):
    folder=work/'fixed'/case
    fx=rd(folder/'result.json')
    assert fx['case']==case and fx['question_pool_id']==plan['question_pool_id']==digest([case,plan['pool']])
    q=plan['pool'][plan['chosen']]
    b=rd(folder/'branch.json')
    assert all(b[k]==q[k] for k in ('question_id','modality','question','query')) and fx['selected']==q['question_id']
    assert check_flags(b)==(fx['reader_valid'],fx['source_available'],fx['has_forecast'])
    p=sorted(folder.glob('calls*/*_planner_choice.user.json'))[-1]
    doc=rd(p)
    ev,im=preview(case)
    assert doc['ENTITY_EVIDENCE']==ev and rd(p.with_name(p.name.replace('user','meta')))['images']==im
    assert [r['question_id'] for r in doc['RECEIPTS']]==[fx['selected']]
    assert rd(folder/'choice.json')['uri']==dyn[case]['candidates'][fx['vote']]
    return check_flags(b)
def audit(srcdir,tag,full):
    global dyn
    dyn={s['case']:s for s in rd(here/'dynamic.json')}
    fixed=rd(here/'fixed_plan.json')
    rows=readcsv(srcdir/'entity_policy.csv')
    assert len(dyn)==1496 and len(rows)==1496*(13+int(full))
    flags={}
    with ThreadPoolExecutor(10) as ex:
        dynflags=dict(zip(dyn,ex.map(read_receipts,dyn.values())))
        if full:flags=dict(zip(dyn,ex.map(check_fx,dyn,fixed.values())))
    seen=set()
    groups=defaultdict(list)
    counts=Counter()
    for row in rows:
        case=row['case']
        policy=row['policy']
        seed=row['seed']
        key=case,policy,seed
        assert key not in seen
        seen.add(key)
        s=dyn[case]
        f=fixed[case]
        for k in ['initial_rank','final_rank','num_queries','query_executed','pool_size']:row[k]=int(row[k])
        assert all(row[k]==s[k] for k in ['initial_rank','initial_pred','entity_id','gold_entity','dataset'])
        assert row['initial_order_id']==digest(s['initial_order'])
        assert row['split']=='validation'
        assert (row['final_rank']==1)==(row['gold_entity']==row['final_pred'])
        qid=row['selected_question_id']
        assert row['num_queries']==row['query_executed']==int(bool(qid))
        if policy==D:
            assert not qid and not row['question_pool_id'] and row['question_source']=='none'
            assert row['final_rank']==row['initial_rank'] and row['final_pred']==row['initial_pred']
        elif policy==F:
            assert row['question_pool_id']==f['question_pool_id'] and row['question_source']=='fixed' and row['selector']=='EVSI'
            assert qid==f['pool'][f['chosen']]['question_id']
        else:
            assert row['question_pool_id']==s['question_pool_id']==digest([case,s['pool']]) and row['question_source']=='dynamic'
            ids=list(s['outcomes'])
            assert bool(qid)==bool(ids)
            if policy==R:
                assert int(seed) in seeds
                assert qid==(random.Random(digest([int(seed),case])).choice(ids) if ids else '')
            elif policy==Q:assert row['selector']=='EVSI' and qid==s['chosen']
            else:assert policy==L and int(row['llm_selector_called'])==int(len(ids)>1)
            assert [row['final_rank'],row['final_pred']]==s['outcomes'].get(qid,[row['initial_rank'],row['initial_pred']])
        dm=sorted(q['modality'] for q in s['pool'])
        fm=sorted(q['modality'] for q in f['pool'])
        assert len(dm)==len(set(dm)) and len(fm)==len(set(fm))
        available=bool(s['chosen'] and f['chosen'] is not None)
        matched=bool(available and dm==fm)
        status=flags[case] if policy==F else dynflags[case][qid] if qid else ('','','')
        row.update(dynamic_multi=int(len(dm)>1),both_query=int(available),matched_modalities=int(matched),dynamic_modalities='|'.join(dm),fixed_modalities='|'.join(fm),reader_valid=status[0],source_available=status[1],has_forecast=status[2])
        row.update(corrected=int(row['initial_rank']>1==row['final_rank']),regressed=int(row['initial_rank']==1<row['final_rank']),change_hits1=int(row['final_rank']==1)-int(row['initial_rank']==1),change_rr=1/row['final_rank']-1/row['initial_rank'])
        for sub,ok in [('all',True),('551_multi',len(dm)>1 and policy in (R,L,Q)),('552_both',full and available and policy in (D,F,Q)),('552_matched',full and matched and policy in (D,F,Q))]:
            if ok:
                for ds in [row['dataset'],'Overall']:groups[sub,ds,policy,seed].append(row)
        if policy==Q:counts.update({'all':1,'multi':int(len(dm)>1),'both':int(available),'matched':int(matched)})
    assert counts==dict(all=1496,multi=1388,both=1488,matched=1337)
    print('Verified',len(seen),'rows',counts,flush=True)
    byseed=[]; summary=[];rand=defaultdict(list)
    for (sub,ds,policy,seed),items in groups.items():
        outcome=dict(subset=sub,**metrics(ds,policy,seed,items))
        byseed.append(outcome)
        if policy!=R:summary.append(outcome)
        else:rand[sub,ds].append(outcome)
    for (sub,ds),a in rand.items():
        assert len(a)==10
        summary.append({k:(sub if k=='subset' else ds if k=='dataset' else R if k=='policy' else 'mean_42_to_51' if k=='seed' else mean(x[k] for x in a)) for k in a[0]})
    order=['zh_en','ja_en','fr_en','FBDB15K','FBYG15K','Overall']
    summary.sort(key=lambda a: (['all','551_multi','552_both','552_matched'].index(a['subset']),order.index(a['dataset']),[D,F,R,L,Q].index(a['policy'])))
    orig=readcsv(srcdir/'metrics.csv')
    for a in summary:
        if a['subset']=='all':
            match,=[b for b in orig if b['dataset']==a['dataset'] and b['policy']==a['policy']]
            assert all(math.isclose(a[k],float(match[k]),abs_tol=1e-12) for k in match if k not in ('seed','dataset','policy'))
        if a['dataset']=='Overall':print(a['subset'],a['policy'],a['n'],a['hits1'],a['mrr'],a['corrections'],a['regressions'])
    dest=here/tag
    dest.mkdir()
    table(dest/'entity_policy.csv',rows)
    table(dest/'metrics.csv',summary)
    table(dest/'metrics_by_seed.csv',byseed)
    for name in ['question_pools.json','uniform_expectation.csv','uniform_branches.csv','551_selection.pdf','551_selection.png','552_evidence.pdf','552_evidence.png']:
        p=srcdir/name
        if p.exists():shutil.copyfile(p,dest/name)
    with ZipFile(dest.with_suffix('.zip'),'x',ZIP_DEFLATED) as z:
        for p in list(dest.iterdir())+list(here.glob('*.py'))+list(here.glob('*.md'))+[here/'dynamic.json',here/'fixed_plan.json']:
            z.write(p,p.name)
    assert ZipFile(dest.with_suffix('.zip')).testzip() is None
    print('Verified local archive',dest.with_suffix('.zip'),time.ctime())
if __name__=='__main__':audit(here/sys.argv[1],sys.argv[2],'--full' in sys.argv)
