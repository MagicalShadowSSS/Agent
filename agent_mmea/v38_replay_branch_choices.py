#!/usr/bin/env python3
"""Replay frozen Choice independently for run7's initial and Reader branches."""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time, traceback
from pathlib import Path

def read(p): return json.loads(Path(p).read_text())
def dump(p, x):
    p=Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    q=p.with_name(p.name+f'.{os.getpid()}.tmp')
    q.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n'); q.replace(p)
def key(task): return task['cohort']+'/'+task['key']
def digest(s): return hashlib.sha256(s.encode('utf-8')).hexdigest()[:20]

def worker(args):
    run=args.run.resolve(); out=args.out.resolve(); wid=args.worker_id
    dep=run.parent
    for n in ('unified_agent_dependencies_py39','review_validation_dependencies_py39'):
        sys.path.insert(0,str(dep/n))
    snapshot = run / ('resume_code' if (run / 'resume_code').is_dir() else 'code_snapshot')
    sys.path.insert(0,str(snapshot))
    import jsonschema, torch
    from run_partition_model_pilot import load_model
    from sequential_policy import observation_context
    from sequential_contracts import observations_to_categories
    from evsi import update_beliefs
    from unified_agent.modality_agents_states import RoleClient
    cfg=read(run/'protocol.json')
    model=load_model({'model':cfg['model'],'gpus_per_worker':1})
    model.shared_image_max_pixels=cfg.get('shared_image_max_pixels')
    model.long_context_cache=cfg.get('long_context_cache','default')
    model.cache_offload_threshold=cfg.get('cache_offload_threshold',16384)
    tasks=read(run/'tasks.json')
    prompts={p.name.split('.system.txt')[0]:p.read_text() for p in (run/'prompts').glob('*.system.txt')}
    done=0
    worker_tasks=tasks[wid::args.workers]
    if args.limit is not None: worker_tasks=worker_tasks[:args.limit]
    for task in worker_tasks:
        case=key(task); source=run/'runs'/case/'decision.json'
        if not source.exists(): continue
        d=read(source); caseout=out/'runs'/case
        initial_path=caseout/'initial.json'
        # Locate the original terminal Choice call to reuse its exact frozen preview and image scope.
        roles=[x.get('role') for x in d.get('policy_calls',[])]
        choice_idx=next((i for i in range(len(roles)-1,-1,-1) if roles[i]=='planner_choice'),None)
        if choice_idx is None:
            dump(caseout/'error.json',{'error':'no planner_choice call in source decision'}); continue
        call_dir=run/'runs'/case/'calls'
        old=read(call_dir/f'{choice_idx:02d}_planner_choice.user.json')
        meta=read(call_dir/f'{choice_idx:02d}_planner_choice.meta.json')
        evidence=old['ENTITY_EVIDENCE']; images=meta.get('images',[])
        inp=read(Path(cfg['source'])/'inputs'/(case+'.json'))
        uris=[x['uri'] for x in inp['candidates']]
        schema={'type':'object','properties':{'uri':{'type':'string','enum':uris}},'required':['uri'],'additionalProperties':False}
        client=RoleClient(model,prompts,caseout/'calls',jsonschema.validate)
        def do(payload,path,label):
            if path.exists(): return read(path)
            value=client('planner_choice',payload,images,schema)
            row={'task':task,'uri':value['uri'],'choice':chr(ord('A')+uris.index(value['uri'])),
                 'role':label,'labels_in_inference':False,'source_decision':str(source)}
            dump(path,row); return row
        blank={'ENTITY_EVIDENCE':evidence,'RECEIPTS':[],
               'CANDIDATE_BELIEFS':{h:0.1 for h in 'ABCDEFGHIJ'}}
        do(blank,initial_path,'initial_preview_choice')
        for branch in d.get('branch_receipts') or []:
            if branch.get('status')=='failed' or not isinstance(branch.get('reader_output'),dict): continue
            bid=str(branch.get('question_id') or digest(json.dumps(branch,sort_keys=True,ensure_ascii=False)))
            bp=caseout/'branches'/(digest(bid)+'.json')
            if bp.exists(): continue
            output=branch.get('reader_output') or {}; beliefs={h:0.1 for h in 'ABCDEFGHIJ'}
            pred=branch.get('prediction')
            if pred and output.get('valid') and output.get('source_available'):
                try:
                    beliefs=update_beliefs(pred,beliefs,tuple('ABCDEFGHIJ'),observations_to_categories(output),
                        observed_labels=[h for h in 'ABCDEFGHIJ' if h not in output.get('invalid_handles',[])])['beliefs']
                except Exception:
                    beliefs={h:0.1 for h in 'ABCDEFGHIJ'}
            receipt={k:branch.get(k) for k in ('question_id','modality','question','query','target_ref','reader_output')}
            if 'cited_records' in branch: receipt['cited_records']=branch['cited_records']
            if cfg.get('matched_initial_information',False): receipt['reader_output']=observation_context(output)
            do({'ENTITY_EVIDENCE':evidence,'RECEIPTS':[receipt],'CANDIDATE_BELIEFS':beliefs},bp,'independent_branch_choice')
        done+=1
        if done%10==0: print(json.dumps({'worker':wid,'cases':done,'last':case,'time':time.time()}),flush=True)
    dump(out/'workers'/f'{wid}.json',{'worker':wid,'time':time.time(),'cases':done})

def main():
    p=argparse.ArgumentParser(); p.add_argument('--run',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=4); p.add_argument('--worker-id',type=int,required=True)
    p.add_argument('--limit',type=int); worker(p.parse_args())
if __name__=='__main__': main()
