import os
"""Paired modality agents: independent decision, bounded evidence, and joint routing."""
import argparse
import ctypes
from copy import deepcopy
import gc
import hashlib
import importlib.util
import json
import re
from collections import Counter
from collections import Counter
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

PROJECT=Path(os.environ.get('SGMEA_PROJECT_ROOT', str(Path(__file__).resolve().parents[1])))
BASE=Path(os.environ.get('SGMEA_BASE_ROOT', str(PROJECT/'runs')))
POOL=BASE
ROOT=Path(os.environ.get('SGMEA_V69_ROOT', str(PROJECT/'runs')))
FINAL_HEAD='same_planner'
WAIT_FOR=None
DEFAULT_METHODS=('source24_tok512_scope_grounded_notes3_full_budget2_allpixels_receipts', 'source24_tok1024_scope_grounded_notes3_full_budget2_allpixels_receipts')
QUESTION_METHOD='question_tok512_scope_grounded_notes3_full_budget2_allpixels_receipts'
DYNAMIC_POOL_METHOD='dynamic_question_pool_tok512_scope_grounded_notes3_full_budget2_allpixels_receipts'
FIXED_POOL_METHOD='fixed_question_pool_tok512_scope_grounded_notes3_full_budget2_allpixels_receipts'
RANDOM_POOL_METHOD='random_question_pool_tok512_scope_grounded_notes3_full_budget2_allpixels_receipts'
_METHOD_FILTER=os.environ.get('SGMEA_V69_METHODS','').strip()
METHODS=tuple(x for x in DEFAULT_METHODS+(QUESTION_METHOD,DYNAMIC_POOL_METHOD,FIXED_POOL_METHOD,RANDOM_POOL_METHOD) if x in _METHOD_FILTER.split(',')) if _METHOD_FILTER else DEFAULT_METHODS
QUESTION_PROTOCOL=os.environ.get('SGMEA_V69_QUESTION_PROTOCOL','0')=='1'
DYNAMIC_POOL_PROTOCOL=os.environ.get('SGMEA_DYNAMIC_POOL_PROTOCOL','0')=='1'
_GPU_LAYOUT=os.environ.get('SGMEA_GPU_LAYOUT','duplicated')
GPU_PAIRS=((0, 1), (2, 3), (4, 5), (6, 7)) if _GPU_LAYOUT=='unique' else ((0, 1), (0, 1), (2, 3), (2, 3), (4, 5), (4, 5), (6, 7), (6, 7))
RAW_KG_SHA256={'dataset/DBP15K/fr_en/fr_rel_triples': '8db3e44b24a77f153ce24558cb56eeb4c47c36dc3de72c10d18071552c8ad18d', 'dataset/DBP15K/fr_en/en_rel_triples': '1e4d5752fc6cf21f2347098dab4488e61b1573aec27b0230e375486fda1163db', 'dataset/DBP15K/ja_en/ja_rel_triples': 'bdc07af71b551cc87001ff024347f485cd79af2ad1981b9cd30497533de44684', 'dataset/DBP15K/ja_en/en_rel_triples': 'e43b85a974b01d4acf9922c5109924be6363638e87f84ee761df80bc38b2cc70', 'dataset/DBP15K/zh_en/zh_rel_triples': 'b2e5aa0ae41154cdec96ecc479c32d7a62be16d7970137364c6ddfc3370a8d08', 'dataset/DBP15K/zh_en/en_rel_triples': '86475df6f95dc87ea1a6712d30038ac40cb55ce13e9286120dcee7ba2757e22b'}
TYPES=['Person','Organization','Place','Creative Work','Event','Entity']
LABELS=list('ABCDEFGHIJ')
MAX_WORKER_RSS_GIB=18.0

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+f'.{os.getpid()}.tmp')
    q.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');q.replace(p)


def trim_host_memory():
    gc.collect()
    try:
        ctypes.CDLL('libc.so.6').malloc_trim(0)
    except (AttributeError, OSError):
        pass


def worker_rss_gib():
    fields=Path('/proc/self/statm').read_text().split()
    return int(fields[1])*os.sysconf('SC_PAGE_SIZE')/(1024**3)


def restart_if_host_memory_high(wid):
    trim_host_memory()
    rss=worker_rss_gib()
    dump(ROOT/f'host_memory/{wid}.json',{'rss_gib':rss,'restart_threshold_gib':MAX_WORKER_RSS_GIB,'time':time.time()})
    if rss < MAX_WORKER_RSS_GIB:
        return
    dump(ROOT/f'host_memory_restarts/{wid}_{int(time.time())}.json',{'rss_gib':rss,'worker':wid,'time':time.time()})
    os.execv(sys.executable,[sys.executable,'-u',str(Path(__file__).resolve()),'worker','--worker-id',str(wid)])


def receipt_block(receipts,candidate=None):
    lines=['EVIDENCE AGENT RECEIPTS (untrusted summaries; verify every claim against cited original records)']
    for item in receipts:
        result=item['result']
        if candidate is not None and isinstance(result,dict) and isinstance(result.get('observations'),list):
            result={'observations':[o for o in result['observations'] if o.get('candidate')==candidate]}
        lines.append(f"{item['agent'].upper()} RECEIPT")
        lines.append(json.dumps(result,ensure_ascii=False,separators=(',',':')))
    return '\n'.join(lines)


def helper():
    source=Path(__file__).resolve().with_name('evidence_helper.py')
    if not source.exists(): raise FileNotFoundError(source)
    spec=importlib.util.spec_from_file_location('evidence_helper',source);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def verify():
    for filename,base in [('code_sha256.json',ROOT/'code_snapshot'),('input_sha256.json',ROOT)]:
        for p,h in read(ROOT/filename).items():assert sha(base/p)==h,p
    prompt_manifest=ROOT/'prompt_sha256.json'
    if prompt_manifest.exists():
        for p,h in read(prompt_manifest).items():assert sha(ROOT/'prompts'/p)==h,p


def wait_for_gpu_headroom(wid):
    pair=GPU_PAIRS[wid]
    while True:
        output=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True)
        free={int(a):int(b) for a,b in (line.split(',') for line in output.strip().splitlines())}
        if all(free[g]>=10500 for g in pair):
            return
        dump(ROOT/f'waiting/{wid}.json',{'gpu_pair':pair,'free_mib':free,'time':time.time(),'reason':'wait for model/context headroom; do not stop unrelated jobs'})
        time.sleep(20)


def explicit_relations(rows, owner):
    for row in rows:
        direction=row.get('direction')
        if direction not in ['in','out']:continue
        row['triple']={'subject':owner if direction=='out' else row.get('neighbor',''),
            'predicate':row.get('predicate',''),
            'object':row.get('neighbor','') if direction=='out' else owner}


def planner_modality_choices(available, allow_initial_finish=True, initial_round=False):
    """Return the planner action set for the current adaptive protocol."""
    if initial_round and not allow_initial_finish and available:
        return list(available)
    return list(available) + ['finish']


def is_question_method(condition):
    return condition == QUESTION_METHOD


def is_dynamic_pool_method(condition):
    return condition == DYNAMIC_POOL_METHOD


def is_question_pool_method(condition):
    return condition in {DYNAMIC_POOL_METHOD, FIXED_POOL_METHOD, RANDOM_POOL_METHOD}


def question_pool_policy(condition):
    if condition == FIXED_POOL_METHOD:
        return 'fixed'
    if condition == RANDOM_POOL_METHOD:
        return 'random'
    return 'dynamic'


QUESTION_KINDS = {
    'attribute': 'attribute_predicate_value',
    'relation': 'relation_predicate_neighbor',
    'visual': 'visible_image_detail',
}
VISUAL_TARGETS = {
    'visual:visible_text': 'readable text or title',
    'visual:logo_symbol': 'logo, emblem, or symbol',
    'visual:distinctive_object': 'distinctive non-face object',
    'visual:scene_landmark': 'scene, map, or landmark',
}


def validate_question_check(check, records, required_ref=None, allowed_target_refs=None):
    if not isinstance(check, dict):
        raise ValueError('Reader omitted question_check')
    status = check.get('status')
    if status not in {'answered', 'partially_answered', 'not_answerable'}:
        raise ValueError('Invalid question_check status')
    if not isinstance(check.get('answer'), str) or not check['answer'].strip():
        raise ValueError('question_check requires an answer or a reason it cannot be answered')
    refs = check.get('refs')
    allowed = {row['id'] for rows in records.values() for row in rows}
    if not isinstance(refs, list) or len(refs) != len(set(refs)) or not set(refs) <= allowed:
        raise ValueError('question_check contains an invalid or duplicate original reference')
    target_ref=check.get('target_ref')
    if target_ref and target_ref not in allowed:
        raise ValueError('question_check target_ref is not an original record in the tool input')
    if status in {'answered', 'partially_answered'} and not refs:
        if not target_ref:
            raise ValueError('Answered question requires an original evidence reference')
    if status in {'answered', 'partially_answered'}:
        if required_ref and target_ref != required_ref:
            raise ValueError('Answered verification must cite the selected original field as target_ref')
        if allowed_target_refs is not None and target_ref not in allowed_target_refs:
            raise ValueError('Answered visual verification must cite an attached original image')
    elif target_ref:
        raise ValueError('Unanswerable verification must leave target_ref empty')
    return check


def question_catalog(ev, preview, catalog):
    query=' '.join(ev.names['SRC'])+' '+json.dumps(preview['SRC'],ensure_ascii=False)
    targets={}
    for modality in ('attribute','relation'):
        if modality not in catalog:
            continue
        field='value' if modality=='attribute' else 'neighbor'
        ranked,_=ev.indices['SRC',modality].search(query,len(ev.indices['SRC',modality].rows))
        rows=[row for row in ranked if str(row.get(field,'')).strip()][:24]
        entries=[]
        for row in rows:
            item={'id':row['id'],'predicate':row.get('predicate','')}
            if modality=='relation':item['direction']=row.get('direction','')
            comparable=[]
            signatures=[]
            for handle in LABELS:
                matches=[]
                for candidate_row in ev.indices[handle,modality].rows:
                    if candidate_row.get('predicate') != row.get('predicate'):
                        continue
                    if modality=='relation' and candidate_row.get('direction') != row.get('direction'):
                        continue
                    field='value' if modality=='attribute' else 'neighbor'
                    value=str(candidate_row.get(field,'')).strip()
                    if value:matches.append(value)
                if matches:
                    comparable.append(handle)
                    signatures.append('|'.join(sorted(set(_norm_value(v) for v in matches))))
            counts=Counter(signatures)
            coverage=len(comparable)/max(len(LABELS),1)
            shared=max(counts.values())/max(len(signatures),1) if counts else 0.0
            disagreement=coverage*(1.0-shared) if counts else 0.0
            item.update({'comparable_candidates':comparable,
                         'coverage':round(coverage,3),
                         'shared_fraction':round(shared,3),
                         'discrimination_score':round(disagreement,3)})
            targets[row['id']]={'modality':modality,**item}
            entries.append(item)
        catalog[modality]['question_targets']=entries
    if 'visual' in catalog:
        catalog['visual']['question_targets']=[{'id':k,'focus':v,
            'coverage':catalog['visual'].get('source_images',0),
            'shared_fraction':None,
            'discrimination_score':0.2} for k,v in VISUAL_TARGETS.items()]
        for key,value in VISUAL_TARGETS.items():
            targets[key]={'modality':'visual','id':key,'focus':value,
                          'coverage':catalog['visual'].get('source_images',0),
                          'shared_fraction':None,'discrimination_score':0.2}
    return targets


def _norm_value(value):
    return re.sub(r'\s+', ' ', str(value).casefold()).strip()


def question_for_target(target):
    modality=target['modality']
    if modality=='attribute':
        predicate=json.dumps(target['predicate'],ensure_ascii=False)
        return (f"What value is recorded for the original SRC attribute predicate "
                f"{predicate} (ID {target['id']}), and do any A-J records contain a corresponding fact? "
                "Treat absent values as unknown.")
    if modality=='relation':
        predicate=json.dumps(target['predicate'],ensure_ascii=False)
        return (f"Which neighbor is recorded for SRC relation {target['direction']} "
                f"{predicate} (ID {target['id']}), and do A-J records show a corresponding relation role or neighbor? "
                "Treat absent relations as unknown.")
    return (f"What {target['focus']} is directly visible in the original images of SRC and A-J, "
            "and which exact images show a potentially identifying cue? Do not infer identity from generic resemblance.")


def prioritize_target_row(rows, target_row):
    """Keep the exact source record being verified ahead of other retrieved rows."""
    return [target_row] + [row for row in rows if row['id'] != target_row['id']]


def question_planner_schema(available, allow_finish, catalog):
    def object_schema(properties):
        return {'type': 'object', 'properties': properties,
                'required': list(properties), 'additionalProperties': False}

    common = {
        'source_subject': {'type': 'string', 'maxLength': 100},
        'source_type': {'type': 'string', 'enum': TYPES},
        'assessment': {'type': 'string', 'maxLength': 256},
    }
    alternatives = []
    for modality in available:
        ids=[target['id'] for target in catalog.get(modality,{}).get('question_targets',[])]
        if not ids:
            continue
        inspect = dict(common)
        inspect.update({
            'modality': {'type': 'string', 'enum': [modality]},
            'verification_target': {'type': 'string', 'enum': ids},
        })
        alternatives.append(object_schema(inspect))
    if allow_finish:
        finish = dict(common)
        finish.update({
            'modality': {'type': 'string', 'enum': ['finish']},
            'verification_target': {'type': 'string', 'enum': ['']},
        })
        alternatives.append(object_schema(finish))
    if len(alternatives) == 1:
        return alternatives[0]
    return {'anyOf': alternatives}


QUESTION_STATES = {'pending', 'selected', 'answered', 'partially_answered',
                   'not_answerable', 'execution_failed'}


def build_question_pool(target_catalog):
    """Create one stable question per real target; labels never depend on gold."""
    pool=[]
    for index, target_id in enumerate(sorted(target_catalog), 1):
        target={**target_catalog[target_id], 'id':target_id}
        pool.append({
            'question_id': f'Q{index:03d}',
            'modality': target['modality'],
            'target_ref': target_id,
            'question': question_for_target(target),
            'status': 'pending',
            'attempt_count': 0,
            'last_result': None,
            'evidence_refs': [],
            'coverage': target.get('coverage'),
            'shared_fraction': target.get('shared_fraction'),
            'discrimination_score': target.get('discrimination_score'),
        })
    return pool


def current_question_pool(pool, used_modalities, remaining_budget):
    if remaining_budget <= 0:
        return []
    return [q for q in pool if q['status']=='pending' and q['modality'] not in used_modalities]


def dynamic_planner_schema(questions, allow_finish=True):
    ids=[q['question_id'] for q in questions]
    common={
        'source_subject': {'type':'string','maxLength':100},
        'source_type': {'type':'string','enum':TYPES},
        'assessment': {'type':'string','maxLength':256},
    }
    alternatives=[]
    if ids:
        inspect=dict(common)
        inspect.update({'action':{'type':'string','enum':['inspect']},
                        'selected_question_id':{'type':'string','enum':ids}})
        alternatives.append({'type':'object','properties':inspect,
                             'required':list(inspect),'additionalProperties':False})
    if allow_finish:
        finish=dict(common)
        finish.update({'action':{'type':'string','enum':['finish']},
                       'selected_question_id':{'type':'string','enum':['']}})
        alternatives.append({'type':'object','properties':finish,
                             'required':list(finish),'additionalProperties':False})
    return alternatives[0] if len(alternatives)==1 else {'anyOf':alternatives}


def final_choice_payload(entity_evidence, receipts, candidate_observations, question_pool):
    return {
        'ENTITY_EVIDENCE': entity_evidence,
        'RECEIPTS': deepcopy(receipts),
        'CANDIDATE_OBSERVATIONS': deepcopy(candidate_observations),
        'QUESTION_POOL': [
            {k: q[k] for k in ('question_id', 'modality', 'target_ref', 'question', 'status',
                                'attempt_count', 'coverage', 'shared_fraction', 'discrimination_score')}
            for q in question_pool
        ],
    }


def extend_planning_images(planning_images, acquired_images, cited_ids, include_all=False):
    """Carry acquired original pixels into subsequent planner/choice calls."""
    result=list(planning_images)
    for image_pair in acquired_images:
        if (include_all or image_pair[0] in cited_ids) and image_pair not in result:
            result.append(image_pair)
    return result


def terminal_choice_methods():
    return {
        'dynamic': DYNAMIC_POOL_METHOD,
        'fixed': FIXED_POOL_METHOD,
        'random': RANDOM_POOL_METHOD,
    }


def terminal_planning_images(method, preview_images, acquired, image_paths):
    images=list(preview_images)
    if '_allpixels_' not in method:
        return images
    for acquisition in acquired:
        if acquisition.get('agent')!='visual':
            continue
        for handle in ['SRC']+LABELS:
            if handle not in image_paths:
                continue
            image_pair=(handle+'.image.full',image_paths[handle])
            if image_pair not in images:
                images.append(image_pair)
    return images


def run_terminal_rechoice_worker(*, wid, root, source_root, tasks, ev_class, RoleClient,
                                 model, jsonschema, obj, enum, blocks, prompts):
    methods=terminal_choice_methods()
    source_roots={
        'dynamic': Path(os.environ.get('SGMEA_TERMINAL_RECHECK_DYNAMIC_ROOT', str(source_root))),
        'fixed': source_root,
        'random': source_root,
    }
    for task in tasks[wid::len(GPU_PAIRS)]:
        cohort,key=task['cohort'],task['key']
        input_row=read(root/f'inputs/{cohort}/{key}.json')
        ev=ev_class(input_row,read(root/f'image_indices/{cohort}.json'))
        preview=read(root/f'previews/{cohort}/{key}.json')
        priors=read(root/f'priors/{cohort}/{key}.json')
        subjects={h:{'uri':ev.handles[h],**({'retrieval_prior':priors[ev.handles[h]]}
                    if h!='SRC' else {})} for h in LABELS+['SRC']}
        for name,method in methods.items():
            original=read(source_roots[name]/f'runs/{cohort}/{key}/{method}/decision.json')
            planning_images=terminal_planning_images(
                method,preview['images'],original.get('acquired',[]),ev.images)
            payload=final_choice_payload(
                blocks(preview['random'],subjects,original['acquired'],handles=LABELS+['SRC']),
                original['receipts'],original.get('candidate_observations',{}),
                original.get('global_question_pool',[]))
            folder=root/f'runs/{cohort}/{key}/{name}'
            folder.mkdir(parents=True,exist_ok=True)
            client=RoleClient(model, prompts, folder/'terminal_rechoice', jsonschema.validate)
            schema=obj({'uri':enum([ev.handles[h] for h in LABELS])})
            try:
                choice=client('planner_choice',payload,planning_images,schema)
                handle=next(h for h in LABELS if ev.handles[h]==choice['uri'])
                result={'choice':handle,'uri':choice['uri'],'labels_loaded_for_choice':False,
                        'source_decision_uri':original['uri'],
                        'receipt_count':len(original.get('receipts',[])),
                        'last_receipt_question_id':(original.get('receipts') or [{}])[-1].get('question_id'),
                        'attached_image_ids':[label for label,_ in planning_images],
                        'calls':deepcopy(client.calls)}
                dump(folder/'terminal_rechoice.json',result)
            except Exception:
                dump(root/f'failures/{task["dataset"]}/{key}/{name}.json',
                     {'error':traceback.format_exc(),'calls':deepcopy(client.calls)})
        dump(root/f'progress/{wid}.json',{**task,'phase':'terminal_rechoice','time':time.time()})


def candidate_status_from_observation(status):
    return {'identity':'support','contradiction':'conflict',
            'association':'mixed','uncertain':'uncertain'}.get(status,'uncertain')


def merge_candidate_observations(state, question_id, modality, observations):
    observed=set()
    for observation in observations or []:
        candidate=observation.get('candidate')
        if candidate not in LABELS:
            continue
        observed.add(candidate)
        refs=[]
        for key in ('source','candidate'):
            ref=observation.get('refs',{}).get(key,'')
            if ref and ref not in refs: refs.append(ref)
        item={'question_id':question_id,'modality':modality,
              'status':candidate_status_from_observation(observation.get('status')),
              'refs':refs}
        if not any(x==item for x in state.setdefault(candidate,[])):
            state[candidate].append(item)
    for candidate in LABELS:
        if candidate in observed:
            continue
        item={'question_id':question_id,'modality':modality,
              'status':'not_observed','refs':[]}
        if not any(x==item for x in state.setdefault(candidate,[])):
            state[candidate].append(item)
    return state


def dynamic_reader_schema(records, target, role):
    def enum(values): return {'type':'string','enum':list(values)}
    def object_schema(properties):
        return {'type':'object','properties':properties,
                'required':list(properties),'additionalProperties':False}
    branches=[]
    for handle in LABELS:
        branches.append(object_schema({'candidate':enum([handle]),
            'subject':{'type':'string','maxLength':60},
            'note':{'type':'string','maxLength':140},
            'status':enum(['identity','association','contradiction','uncertain']),
            'refs':object_schema({'source':enum(['']+[r['id'] for r in records['SRC']]),
                        'candidate':enum(['']+[r['id'] for r in records[handle]])})}))
    evidence_ids=sorted({r['id'] for rows in records.values() for r in rows})
    refs_schema={'type':'array','maxItems':4,
                 'items':enum(evidence_ids) if evidence_ids else {'type':'string'}}
    if role in ('attribute','relation'):
        target_schema=enum([target['target_ref']])
    else:
        image_ids=sorted(r['id'] for rows in records.values() for r in rows if r['id'].endswith('.image.full'))
        target_schema=enum(image_ids) if image_ids else enum([''])
    answered=object_schema({'status':enum(['answered','partially_answered']),
                  'answer':{'type':'string','minLength':1,'maxLength':180},
                  'target_ref':target_schema,'refs':refs_schema})
    unanswerable=object_schema({'status':enum(['not_answerable']),
                      'answer':{'type':'string','minLength':1,'maxLength':180},
                      'target_ref':enum(['']),'refs':refs_schema})
    return object_schema({
        'source_scope':{'type':'string','maxLength':80},
        'source_observation':{'type':'string','maxLength':100},
        'source_refs':{'type':'array','maxItems':2,'items':enum(['']+[r['id'] for r in records['SRC']])},
        'question_check':{'anyOf':[answered,unanswerable]},
        'observations':{'type':'array','maxItems':3,'items':{'anyOf':branches}},
    })


def run_dynamic_pool_condition(*, condition, folder, root, wid, task, ev, pv, subjects,
                               catalog, target_catalog, model, m, RoleClient, enum, obj,
                               bound_rows, blocks, prompts, emit):
    import jsonschema
    pool=build_question_pool(target_catalog)
    candidate_state={h:[] for h in LABELS}
    receipts=[]; acquired=[]; used=set(); rounds=[]; calls=[]
    planning_images=list(pv['images']); route_cache={}; choice_cache={}
    budget=1 if condition.endswith('budget1') else 2
    policy=question_pool_policy(condition)
    stop_reason='budget_exhausted'; final_choice=None; round_id=0

    def finalize_after_read(reason):
        nonlocal final_choice, stop_reason
        stop_reason=reason
        entity_evidence=blocks(pv['random'],subjects,acquired,handles=LABELS+['SRC'])
        payload=final_choice_payload(entity_evidence,receipts,candidate_state,pool)
        choice_schema=obj({'uri':enum([ev.handles[h] for h in LABELS])})
        client=RoleClient(model,prompts,
            root/f'runs/{task["cohort"]}/{task["key"]}/{condition}/final_choice',jsonschema.validate)
        choice=client('planner_choice',payload,planning_images,choice_schema)
        calls.extend(deepcopy(client.calls))
        final_choice=next(h for h in LABELS if ev.handles[h]==choice['uri'])
        emit(condition,{'kind':'final_choice','choice':final_choice,'uri':choice['uri'],
              'stop_reason':stop_reason,'question_state':deepcopy(pool),
              'candidate_observations':deepcopy(candidate_state)})

    while True:
        eligible=current_question_pool(pool,used,budget-len(used))
        pool_view=[{k:q[k] for k in ('question_id','modality','target_ref','question','status','attempt_count','coverage','shared_fraction','discrimination_score')}
                   for q in eligible]
        payload={'ENTITY_EVIDENCE':blocks(pv['random'],subjects,acquired,handles=LABELS+['SRC']),
                 'RECEIPTS':receipts,'CANDIDATE_OBSERVATIONS':candidate_state,
                 'QUESTION_POOL':pool_view,'AVAILABLE_MODALITIES':sorted({q['modality'] for q in eligible}),
                 'TOOL_CATALOG':catalog}
        schema=dynamic_planner_schema(eligible,allow_finish=True)
        signature=hashlib.sha256(json.dumps([payload,schema,planning_images],sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        if signature not in route_cache:
            rc=RoleClient(model,prompts,root/f'runs/{task["cohort"]}/{task["key"]}/{condition}/dynamic_routes/{round_id}',jsonschema.validate)
            out=rc('planner',payload,planning_images,schema)
            route_cache[signature]=(out,deepcopy(rc.calls))
        route,charged=route_cache[signature]; route=deepcopy(route); calls.extend(deepcopy(charged))
        choice_payload={'ENTITY_EVIDENCE':payload['ENTITY_EVIDENCE'],'RECEIPTS':receipts,
                        'CANDIDATE_OBSERVATIONS':candidate_state,'QUESTION_POOL':pool_view}
        choice_schema=obj({'uri':enum([ev.handles[h] for h in LABELS])})
        choice_signature=hashlib.sha256(json.dumps([choice_payload,choice_schema,planning_images],sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        if choice_signature not in choice_cache:
            cc=RoleClient(model,prompts,root/f'runs/{task["cohort"]}/{task["key"]}/{condition}/dynamic_choices/{round_id}',jsonschema.validate)
            choice=cc('planner_choice',choice_payload,planning_images,choice_schema)
            choice_cache[choice_signature]=(choice,deepcopy(cc.calls))
        choice,choice_calls=choice_cache[choice_signature]; calls.extend(deepcopy(choice_calls))
        final_choice=next(h for h in LABELS if ev.handles[h]==choice['uri'])
        emit(condition,{'kind':'dynamic_judgment','result':route,'provisional_choice':final_choice,
              'eligible_questions':pool_view,'candidate_observations':deepcopy(candidate_state)})
        if policy != 'dynamic' and round_id < budget:
            # Control policies use the same Planner/Planner Choice and Reader,
            # but replace only the question-selection action. This isolates the
            # value of adaptive selection from the value of acquiring evidence.
            if policy == 'fixed':
                modality_order={'attribute': 0, 'relation': 1, 'visual': 2}
                selected_control=min(eligible, key=lambda q: (modality_order.get(q['modality'], 99), q['question_id']))
            else:
                seed=hashlib.sha256(f'{condition}:{task["cohort"]}:{task["key"]}:{round_id}'.encode()).digest()
                selected_control=eligible[int.from_bytes(seed[:8], 'big') % len(eligible)]
            route=deepcopy(route)
            route['action']='inspect'
            route['selected_question_id']=selected_control['question_id']
        if route['action']=='finish':
            stop_reason='planner_finish'; break
        qid=route['selected_question_id']
        selected=next((q for q in pool if q['question_id']==qid and q['status']=='pending'),None)
        if selected is None:
            raise ValueError('Planner selected an unavailable question_id')
        selected['status']='selected'; selected['attempt_count']+=1
        role=selected['modality']; target=target_catalog[selected['target_ref']]
        types={h:('Entity' if h!='SRC' else route['source_type']) for h in ['SRC']+LABELS}
        p,imgs=m.acquire(ev,role,types)
        p['TASK']['verification_question']=selected['question']
        p['TASK']['question_kind']=QUESTION_KINDS[role]
        p['TASK']['verification_target']=target
        if role in ('attribute','relation'):
            target_row=next(row for row in ev.indices['SRC',role].rows if row['id']==selected['target_ref'])
            p['RECORDS']['SRC'].insert(0,ev.public(target_row))
        p['TASK']['instruction']=('Answer verification_question first using only supplied original evidence, then provide up to three candidate observations. '
            'Return question_check with target_ref and refs, and cite only supplied IDs. Unknown is not conflict.')
        if role!='visual':
            query=' '.join(ev.names['SRC'])+' '+json.dumps(pv['random']['SRC'],ensure_ascii=False)
            field='value' if role=='attribute' else 'neighbor'
            p['RECORDS']={}
            for h in ['SRC']+LABELS:
                ranked=ev.indices[h,role].search(query,len(ev.indices[h,role].rows))[0]
                usable=[r for r in ranked if str(r[field]).strip()]
                rows=[ev.public(r) for r in usable[:24]]
                if h == 'SRC':
                    # The selected question target is part of the contract. Put it
                    # first before token bounding; appending it can make it vanish
                    # when the lexical rows fill the observation budget.
                    rows=prioritize_target_row(rows,ev.public(target_row))
                p['RECORDS'][h]=rows
        if role=='relation':
            for h in ['SRC']+LABELS: explicit_relations(p['RECORDS'][h],h)
        if role!='visual':
            for h,rows in p['RECORDS'].items():
                p['RECORDS'][h],_=bound_rows(rows,model.tokenizer,512,role,h)
        reader_role=role+'_scope_grounded'
        signature=hashlib.sha256(json.dumps([reader_role,p],sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        if signature not in route_cache:
            rr=RoleClient(model,prompts,root/f'runs/{task["cohort"]}/{task["key"]}/{condition}/dynamic_readers/{round_id}',jsonschema.validate)
            result=rr(reader_role,p,imgs,dynamic_reader_schema(p['RECORDS'],selected,role))
            route_cache[signature]=(result,deepcopy(rr.calls))
        result,reader_calls=route_cache[signature]; calls.extend(deepcopy(reader_calls)); used.add(role)
        required_ref=selected['target_ref'] if role in ('attribute','relation') else None
        visual_refs={r['id'] for rows in p['RECORDS'].values() for r in rows if r['id'].endswith('.image.full')} if role=='visual' else None
        validate_question_check(result['question_check'],p['RECORDS'],required_ref,visual_refs)
        qstatus=result['question_check']['status']; selected['status']=qstatus; selected['last_result']=deepcopy(result['question_check'])
        refs=list(dict.fromkeys(result['question_check']['refs']+([result['question_check']['target_ref']] if result['question_check']['target_ref'] else [])))
        selected['evidence_refs']=refs
        cited_ids=set(refs)
        for observation in result.get('observations',[]):
            cited_ids.update(observation.get('refs',{}).values())
        planning_images=extend_planning_images(
            planning_images,imgs,cited_ids,include_all='_allpixels_' in condition)
        merge_candidate_observations(candidate_state,qid,role,result.get('observations'))
        receipt={'agent':role,'question_id':qid,'question':selected['question'],'result':result,
                 'candidate_observations':deepcopy(result.get('observations',[])),'record_counts':{h:len(x) for h,x in p['RECORDS'].items()}}
        receipts.append(receipt); acquired.append({'agent':role,'question_id':qid,'records':p['RECORDS']})
        rounds.append({'round_id':round_id+1,'eligible_questions':[q['question_id'] for q in eligible],
                       'selected_question_id':qid,'modality':role,'target_ref':selected['target_ref'],
                       'generated_question':selected['question'],'reader_output':result,
                       'question_state_after':deepcopy(pool),'candidate_state_after':deepcopy(candidate_state)})
        emit(condition,{'kind':'dynamic_read','question_id':qid,'result':result,'question_state':deepcopy(pool),
              'candidate_observations':deepcopy(candidate_state)})
        round_id+=1
        if len(used)>=budget:
            finalize_after_read('budget_exhausted')
            break
        if not current_question_pool(pool,used,budget-len(used)):
            finalize_after_read('no_remaining_questions')
            break
    return {'choice':final_choice,'uri':ev.handles[final_choice],'handle_map':ev.handles,
            'inspections':len(used),'receipts':receipts,'acquired':acquired,
            'global_question_pool':pool,'rounds':rounds,'candidate_observations':candidate_state,
            'stop_reason':stop_reason,'final_choice_after_last_receipt':bool(rounds),
            'calls':calls,'labels_loaded':False}


def selected_tasks(tasks):
    """Keep a fixed prefix per dataset for small paired protocol pilots."""
    limit=int(os.environ.get('SGMEA_V69_TASK_LIMIT','0'))
    if limit <= 0:
        return tasks
    selected=[]
    counts={}
    for task in tasks:
        dataset=task.get('dataset',task.get('cohort',''))
        if counts.get(dataset,0) >= limit:
            continue
        selected.append(task)
        counts[dataset]=counts.get(dataset,0)+1
    return selected


def worker(wid):
    wait_for_gpu_headroom(wid)
    verify();sys.path.insert(0,str(Path(__file__).resolve().parent))
    import torch,jsonschema
    from transformers import Qwen3VLForConditionalGeneration
    from unified_agent.modality_agents_fixed import Evidence
    from unified_agent.modality_agents import enum,obj
    from unified_agent.modality_agents_states import RoleClient
    from unified_agent.model_backends import ComparisonVLM
    from decision_heads import blocks,FINAL,REASON
    from bounded_originals import bound_rows
    # The shared filesystem is nearly full.  Keep verbose per-call request and
    # model transcript artifacts on the node-local filesystem; final decisions
    # and traces remain under ROOT for resumability.
    local_call_root=Path(os.environ.get('SGMEA_LOCAL_CALL_ROOT', '/tmp/sgmea_v69_calls')) / str(wid)
    original_role_init=RoleClient.__init__
    def local_role_init(client, model_, prompts_, folder_, validate_):
        folder_=Path(folder_)
        try:
            relative=folder_.relative_to(ROOT)
        except ValueError:
            relative=Path(folder_.name)
        original_role_init(client, model_, prompts_, local_call_root/relative, validate_)
    RoleClient.__init__=local_role_init
    for gpu in range(2):torch.cuda.set_per_process_memory_fraction(0.52,gpu)
    original=Qwen3VLForConditionalGeneration.from_pretrained
    def load(*args,**kwargs):
        kwargs['device_map']={'model.visual':'cuda:0','model.language_model.embed_tokens':'cuda:0','model.language_model.rotary_emb':'cuda:0','model.language_model.norm':'cuda:1','lm_head':'cuda:1',**{f'model.language_model.layers.{j}':f'cuda:{int(j>=18)}' for j in range(36)}}
        return original(*args,**kwargs)
    Qwen3VLForConditionalGeneration.from_pretrained=load;torch.manual_seed(0)
    model=ComparisonVLM('qwen3',os.environ.get('SGMEA_VL_MODEL', read(ROOT/'runtime_model.json').get('path','models/Qwen3-VL-8B-Instruct')),Path(os.environ.get('SGMEA_AGENT_DEPENDENCY_ROOT', str(PROJECT/'agent_dependencies'))));m=helper()
    from bounded_token_outputs import mlp as bounded_mlp_output, norm as bounded_norm_output
    # Text FFN is independent per token: bound intermediates without truncating context.
    chunked_count=0
    for module in model.model.modules():
        if module.__class__.__name__=='Qwen3VLTextMLP':
            dense_forward=module.forward
            def bounded_forward(x,forward=dense_forward):
                return bounded_mlp_output(x,forward,2048)
            module.forward=bounded_forward
            chunked_count+=1
    for module in model.model.modules():
        if module.__class__.__name__=='Qwen3VLTextRMSNorm':
            dense_norm=module.forward
            def bounded_norm(x,forward=dense_norm):
                return bounded_norm_output(x,forward,2048)
            module.forward=bounded_norm
    from transformers.models.qwen3_vl import modeling_qwen3_vl
    from bounded_rotary import install
    install(modeling_qwen3_vl,2048)
    assert chunked_count==36,chunked_count
    dump(ROOT/f'memory_implementation/{wid}.json',{'text_ffn_layers':chunked_count,'chunk_tokens':2048,'weights_unchanged':True,'precision':'BF16','context_truncated':False,'placement':'two GPUs BF16 per worker','allocator_fraction':0.52,'time':time.time()})
    original_role_call=RoleClient.__call__
    def guarded_role_call(client,role,payload,images,schema):
        while True:
            # Clear only this process's unused cache, never stop another process.
            torch.cuda.empty_cache()
            free=[torch.cuda.mem_get_info(i)[0]/(1024**3) for i in range(2)]
            if min(free)>=2.0:break
            dump(ROOT/f'waiting_calls/{wid}.json',{'role':role,'free_gib':free,'time':time.time()})
            time.sleep(10)
        return original_role_call(client,role,payload,images,schema)
    RoleClient.__call__=guarded_role_call
    prompts={r:(ROOT/f'prompts/{r}.system.txt').read_text() for r in ['planner','planner_choice','attribute_scope_grounded','relation_scope_grounded','visual_scope_grounded']}
    tasks=selected_tasks(read(ROOT/'tasks.json'))
    terminal_recheck_source=os.environ.get('SGMEA_TERMINAL_RECHECK_SOURCE_ROOT')
    if terminal_recheck_source:
        run_terminal_rechoice_worker(
            wid=wid,root=ROOT,source_root=Path(terminal_recheck_source),tasks=tasks,
            ev_class=Evidence,RoleClient=RoleClient,model=model,jsonschema=jsonschema,
            obj=obj,enum=enum,blocks=blocks,prompts=prompts)
        dump(ROOT/f'done/{wid}.json',{'time':time.time()})
        return
    allow_initial_finish=os.environ.get('SGMEA_V69_ALLOW_INITIAL_FINISH','1') != '0'
    claim_root=ROOT/'claims_8worker'
    claim_root.mkdir(exist_ok=True)
    conditions=[]
    if os.environ.get('SGMEA_V69_INCLUDE_BASELINE','1') != '0':
        conditions.append('no_acquisition')
        if os.environ.get('SGMEA_V69_INCLUDE_RETHINK','1') != '0':
            conditions.append('no_acquisition_rethink')
    conditions += list(METHODS)
    while True:
        t=None; claim=None
        for candidate_task in tasks:
            cohort0,k0=candidate_task['cohort'],candidate_task['key']
            if all(
                (ROOT/f'runs/{cohort0}/{k0}/{condition}/decision.json').exists()
                or (ROOT/f'runs/{cohort0}/{k0}/{condition}/failed.json').exists()
                for condition in conditions
            ):
                continue
            candidate_claim=claim_root/f'{cohort0}__{k0}.lock'
            try:
                candidate_claim.mkdir()
            except FileExistsError:
                continue
            (candidate_claim/'owner').write_text(str(os.getpid()))
            t=candidate_task; claim=candidate_claim
            break
        if t is None:
            break
        try:
            cohort,k=t['cohort'],t['key'];ev=Evidence(read(ROOT/f'inputs/{cohort}/{k}.json'),read(ROOT/f'image_indices/{cohort}.json'));pv=read(ROOT/f'previews/{cohort}/{k}.json')
            dump(ROOT/f'original_relation_provenance/{cohort}/{k}.json', {'source':'four-view candidate input relations; raw relation audit unavailable for Freebase'})
            priors=read(ROOT/f'priors/{cohort}/{k}.json')
            for h in ['SRC']+LABELS:explicit_relations(pv['random'][h]['relations'],h)
            subjects={h:{'uri':ev.handles[h],**({'retrieval_prior':priors[ev.handles[h]]} if h!='SRC' else {})} for h in LABELS+['SRC']}
            catalog={}
            for role,comparable in ev.available().items():
                if role=='visual':
                    catalog[role]={'source_images':int('SRC' in ev.images),'candidate_images':comparable}
                else:
                    field='value' if role=='attribute' else 'neighbor'
                    valid={h:[r for r in ev.indices[h,role].rows if str(r[field]).strip()] for h in ['SRC']+LABELS}
                    catalog[role]={'source_record_count':len(valid['SRC']),'source_predicates':sorted({r['predicate'] for r in valid['SRC']}),'candidate_record_counts':{h:len(valid[h]) for h in comparable}}
            target_catalog=question_catalog(ev,pv['random'],catalog) if (QUESTION_PROTOCOL or DYNAMIC_POOL_PROTOCOL) else {}
            reader_cache={};route_cache={};choice_cache={}
            def emit(condition,event):
                folder=ROOT/f'runs/{cohort}/{k}/{condition}';folder.mkdir(parents=True,exist_ok=True)
                with (folder/'trace.jsonl').open('a') as f:f.write(json.dumps(event,ensure_ascii=False)+'\n')
                dump(ROOT/f'progress/{wid}.json',{**t,'condition':condition,'phase':event['kind'],'time':time.time()})
            conditions=[]
            if os.environ.get('SGMEA_V69_INCLUDE_BASELINE','1') != '0':
                conditions.append('no_acquisition')
                if os.environ.get('SGMEA_V69_INCLUDE_RETHINK','1') != '0':
                    conditions.append('no_acquisition_rethink')
            conditions += list(METHODS)
            for condition in conditions:
                eliminated=ROOT/'eliminated_methods.json'
                if condition in METHODS and eliminated.exists() and condition in read(eliminated)['methods']:continue
                folder=ROOT/f'runs/{cohort}/{k}/{condition}'
                if (folder/'decision.json').exists():continue
                calls=[];acquired=[];receipts=[];used=set();current=None;judgment_count=0;planning_images=list(pv['images'])
                budget=1 if condition.endswith('budget1') else 2
                client=RoleClient(model,prompts,folder/'calls',jsonschema.validate)
                if is_question_pool_method(condition):
                    try:
                        result=run_dynamic_pool_condition(
                            condition=condition,folder=folder,root=ROOT,wid=wid,task=t,ev=ev,pv=pv,
                            subjects=subjects,catalog=catalog,target_catalog=target_catalog,model=model,m=m,
                            RoleClient=RoleClient,enum=enum,obj=obj,bound_rows=bound_rows,blocks=blocks,prompts=prompts,emit=emit)
                        dump(folder/'decision.json',result)
                    except Exception:
                        error={'error':traceback.format_exc()}
                        dump(ROOT/f'failures/{cohort}/{k}/{condition}.json', error)
                        # Mark the condition terminally so a malformed response
                        # cannot make the worker reclaim the same task forever.
                        dump(folder/'failed.json', error)
                    continue
                try:
                    while True:
                        available=m.available(ev,pv['random'],used) if len(used)<budget else []
                        if condition=='no_acquisition_rethink' and judgment_count:available=[]
                        action_choices=planner_modality_choices(
                            available, allow_initial_finish, initial_round=(judgment_count == 0))
                        if QUESTION_PROTOCOL:
                            question_modalities=[m for m in action_choices if m!='finish' and
                                catalog.get(m,{}).get('question_targets')]
                            schema=question_planner_schema(
                                available=question_modalities,
                                allow_finish=('finish' in action_choices or not question_modalities),catalog=catalog)
                        else:
                            schema=obj({'source_subject':{'type':'string','maxLength':100},'source_type':enum(TYPES),
                                'assessment':{'type':'string','maxLength':256},
                                'modality':enum(action_choices)})
                        payload={'ENTITY_EVIDENCE':blocks(pv['random'],subjects,acquired,handles=LABELS+['SRC']),
                            'RECEIPTS':receipts,'AVAILABLE_MODALITIES':available,'TOOL_CATALOG':catalog}
                        signature=hashlib.sha256(json.dumps([payload,schema,planning_images],sort_keys=True,ensure_ascii=False).encode()).hexdigest()
                        if signature not in route_cache:
                            rc=RoleClient(model,prompts,folder/f'routes/{len(used)}',jsonschema.validate)
                            out=rc('planner',payload,planning_images,schema)
                            route_cache[signature]=(out,deepcopy(rc.calls))
                        route,charged=route_cache[signature];route=deepcopy(route);calls.extend(deepcopy(charged))
                        choice_payload={'ENTITY_EVIDENCE':payload['ENTITY_EVIDENCE'],'RECEIPTS':receipts}
                        choice_schema=obj({'uri':enum([ev.handles[h] for h in LABELS])})
                        choice_signature=hashlib.sha256(json.dumps([choice_payload,choice_schema,planning_images],sort_keys=True,ensure_ascii=False).encode()).hexdigest()
                        if choice_signature not in choice_cache:
                            cc=RoleClient(model,prompts,folder/f'choices/{judgment_count}',jsonschema.validate)
                            choice_result=cc('planner_choice',choice_payload,planning_images,choice_schema)
                            choice_cache[choice_signature]=(choice_result,deepcopy(cc.calls))
                        choice_result,choice_calls=choice_cache[choice_signature];calls.extend(deepcopy(choice_calls))
                        route['choice']=next(h for h in LABELS if ev.handles[h]==choice_result['uri'])
                        emit(condition,{'kind':'judgment','result':route,'acquired_modalities':sorted(used)})
                        judgment_count+=1
                        current={'choice':route['choice'],'assessment':route['assessment'],'source_type':route['source_type']}
                        # Baseline is exactly the initial judgment of this same chain; no different prompt or head.
                        if condition=='no_acquisition':break
                        if condition=='no_acquisition_rethink':
                            if judgment_count>=3:break
                            continue
                        if route['modality']=='finish':break
                        role=route['modality'];assert role in available and role not in used
                        verification_question=''
                        verification_target=None
                        if is_question_method(condition):
                            target_id=route.get('verification_target')
                            verification_target=target_catalog.get(target_id)
                            if not verification_target or verification_target['modality']!=role:
                                raise ValueError('Verification target does not belong to selected modality')
                            verification_question=question_for_target(verification_target)
                        types={h:(route['source_type'] if h=='SRC' else 'Entity') for h in ['SRC']+LABELS}
                        p,imgs=m.acquire(ev,role,types)
                        if is_question_method(condition):
                            p['TASK']['verification_question']=verification_question
                            p['TASK']['question_kind']=QUESTION_KINDS[role]
                            p['TASK']['verification_target']=verification_target
                            if role in ('attribute','relation'):
                                src_rows=p['RECORDS']['SRC']
                                target_row=next((row for row in ev.indices['SRC',role].rows
                                                 if row['id']==verification_target['id']),None)
                                if target_row is None:
                                    raise ValueError('Selected original field is absent from source index')
                                if all(row['id']!=verification_target['id'] for row in src_rows):
                                    src_rows.insert(0,ev.public(target_row))
                        # These record identifiers were already supplied to the initial planner.
                        p['TASK']['source']['subject_uri']=ev.handles['SRC']
                        for candidate in p['TASK']['candidates']:
                            candidate['subject_uri']=ev.handles[candidate['handle']]
                        reader_role=role+'_scope' if '_scope_' in condition else role
                        if '_grounded_' in condition:reader_role+='_grounded'
                        p['TASK']['instruction']='Compare SRC with all A-J and explain up to '+str(3 if '_notes3_' in condition else 2)+' candidate observations. The Planning Agent makes the final alignment choice.'
                        if is_question_method(condition):
                            p['TASK']['instruction']+=(' First answer verification_question using only the supplied original records or image. '
                                'Report answered, partially_answered, or not_answerable and cite the exact original record IDs supporting the answer. '
                                'This factual answer is separate from candidate identity judgments. A missing field or an unanswerable question is not evidence against any candidate. '
                                'Then provide the usual candidate observations.')
                        if '_factual_' in condition:
                            reader_role+='_factual'
                            p['TASK']['instruction']='Explain the received observations about the record subjects and connected objects. Preserve uncertainty. The Planning Agent decides alignment.'

                        if role!='visual':
                            query=' '.join(ev.names['SRC'])+' '+json.dumps(pv['random']['SRC'],ensure_ascii=False)
                            limit=12 if condition.startswith('source12_') else 24
                            source_limit=48 if condition.startswith('source48_') else limit
                            field='value' if role=='attribute' else 'neighbor'
                            p['RECORDS']={}
                            for h in ['SRC']+LABELS:
                                ranked=ev.indices[h,role].search(query,len(ev.indices[h,role].rows))[0]
                                usable=[r for r in ranked if str(r[field]).strip()]
                                p['RECORDS'][h]=[ev.public(r) for r in usable[:source_limit if h=='SRC' else limit]]
                        if is_question_method(condition) and role in ('attribute','relation'):
                            if all(row['id']!=verification_target['id'] for row in p['RECORDS']['SRC']):
                                raise ValueError('Selected original field was omitted from the bounded tool input')
                        if role=='relation':
                            for h in ['SRC']+LABELS:explicit_relations(p['RECORDS'][h],h)
                        if role!='visual':
                            token_budget=512 if '_tok512_' in condition else 1024
                            budget_audit={}
                            for h,rows in p['RECORDS'].items():
                                p['RECORDS'][h],budget_audit[h]=bound_rows(rows,model.tokenizer,token_budget,role,h)
                            emit(condition,{'kind':'observation_budget','agent':role,'entities':budget_audit})
                        p['RECORD_COUNTS']={h:len(rows) for h,rows in p['RECORDS'].items()}
                        p['COMPARABLE_CANDIDATES']=[h for h in LABELS if p['RECORDS']['SRC'] and p['RECORDS'][h]]
                        signature=hashlib.sha256(json.dumps([reader_role,p],sort_keys=True,ensure_ascii=False).encode()).hexdigest()
                        if signature not in reader_cache:
                            rc=RoleClient(model,prompts,folder/f'readers/{role}',jsonschema.validate)
                            branches=[]
                            for h in LABELS:
                                usable=bool(p['RECORDS']['SRC'] and p['RECORDS'][h])
                                branches.append(obj({'candidate':enum([h]),'subject':{'type':'string','maxLength':60},
                                    'note':{'type':'string','maxLength':140},
                                    'status':enum(['identity','association','contradiction','uncertain'] if usable else ['uncertain']),
                                    'refs':obj({'source':enum(['']+[r['id'] for r in p['RECORDS']['SRC']]),
                                                'candidate':enum(['']+[r['id'] for r in p['RECORDS'][h]])})}))
                            if '_factual_' in condition:
                                for branch in branches:
                                    branch['properties']['note']['maxLength']=240
                                    del branch['properties']['status']
                                    branch['required'].remove('status')
                            schema_fields={'source_scope':{'type':'string','maxLength':80},
                                'source_observation':{'type':'string','maxLength':100},
                                'source_refs':{'type':'array','maxItems':2,'items':enum(['']+[r['id'] for r in p['RECORDS']['SRC']])},
                                'observations':{'type':'array','maxItems':3 if '_notes3_' in condition else 2,'items':{'anyOf':branches}}}
                            if is_question_method(condition):
                                evidence_ids=sorted({r['id'] for rows in p['RECORDS'].values() for r in rows})
                                refs_schema={'type':'array','maxItems':4,
                                    'items':enum(evidence_ids) if evidence_ids else {'type':'string'}}
                                answer_fields={'answer':{'type':'string','minLength':1,'maxLength':180},'refs':refs_schema}
                                if role in ('attribute','relation'):
                                    target_ref_schema=enum([verification_target['id']])
                                else:
                                    image_ids=sorted(r['id'] for r in p['RECORDS'].get('SRC',[]) if r['id'].endswith('.image.full'))
                                    image_ids += sorted(r['id'] for h in LABELS for r in p['RECORDS'].get(h,[]) if r['id'].endswith('.image.full'))
                                    target_ref_schema=enum(image_ids) if image_ids else enum([''])
                                answered=obj({**answer_fields,
                                    'status':enum(['answered','partially_answered']),
                                    'target_ref':target_ref_schema})
                                unanswerable=obj({**answer_fields,
                                    'status':enum(['not_answerable']),
                                    'target_ref':enum([''])})
                                schema_fields['question_check']={'anyOf':[answered,unanswerable]}
                            schema=obj(schema_fields)
                            out=rc(reader_role,p,imgs,schema)
                            reader_cache[signature]=(out,deepcopy(rc.calls))
                        receipt,charged=reader_cache[signature];calls.extend(deepcopy(charged));used.add(role)
                        if is_question_method(condition):
                            required_ref=verification_target['id'] if role in ('attribute','relation') else None
                            visual_target_refs=({r['id'] for rows in p['RECORDS'].values() for r in rows
                                                 if r['id'].endswith('.image.full')} if role=='visual' else None)
                            validate_question_check(receipt.get('question_check'),p['RECORDS'],required_ref,visual_target_refs)
                        cited_ids=set(receipt['source_refs'])
                        if is_question_method(condition):
                            cited_ids.update(receipt['question_check']['refs'])
                            if receipt['question_check']['target_ref']:
                                cited_ids.add(receipt['question_check']['target_ref'])
                        for observation in receipt['observations']:cited_ids.update(observation['refs'].values())
                        cited_records={h:[row for row in rows if row['id'] in cited_ids] for h,rows in p['RECORDS'].items()}
                        acquired.append({'agent':role,'records':p['RECORDS'] if '_full_' in condition else cited_records})
                        if '_ownerbound_' in condition:
                            receipt=deepcopy(receipt)
                            for observation in receipt['observations']:
                                h=observation['candidate']
                                observation['original_evidence']={
                                    'source':{'record_subject_uri':ev.handles['SRC'],'names':ev.names['SRC'],
                                        'records':[row for row in p['RECORDS']['SRC'] if row['id']==observation['refs']['source']]},
                                    'candidate':{'record_subject_uri':ev.handles[h],'names':ev.names[h],
                                        'records':[row for row in p['RECORDS'][h] if row['id']==observation['refs']['candidate']]}}
                        receipts.append({'agent':role,'question':verification_question or None,'result':receipt})
                        for image_pair in imgs:
                            if ('_allpixels_' in condition or image_pair[0] in cited_ids) and image_pair not in planning_images:planning_images.append(image_pair)
                        emit(condition,{'kind':'read','agent':role,'payload':p,'result':receipt})
                    choice=current['choice'];folder.mkdir(parents=True,exist_ok=True)
                    dump(folder/'decision.json',{'choice':choice,'uri':ev.handles[choice],'inspections':len(used),
                        'acquired':acquired,'receipts':receipts,'calls':calls,'labels_loaded':False,
                        'initial_choice_is_paired_baseline':True,'current_judgment':current})
                except Exception:
                    error={'error':traceback.format_exc(),'calls':calls+client.calls}
                    dump(ROOT/f'failures/{cohort}/{k}/{condition}.json',error)
                    dump(folder/'failed.json',error)
                    torch.cuda.empty_cache()
                model.records.clear()
        finally:
            if claim is not None:
                shutil.rmtree(claim,ignore_errors=True)
        restart_if_host_memory_high(wid)
    dump(ROOT/f'done/{wid}.json',{'time':time.time()})


def launch():
    verify();assert not (ROOT/'launch.json').exists();jobs=[];(ROOT/'logs').mkdir(exist_ok=True)
    python_bin=os.environ.get('SGMEA_PYTHON', sys.executable)
    for wid,pair in enumerate(GPU_PAIRS):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(map(str,pair)),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',MALLOC_ARENA_MAX='2',MALLOC_TRIM_THRESHOLD_='131072')
        with (ROOT/f'logs/{wid}.log').open('a') as f:
            p=subprocess.Popen([python_bin,'-u',str(Path(__file__).resolve()),'worker','--worker-id',str(wid)],cwd=PROJECT,env=env,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
        jobs.append({'worker':wid,'pid':p.pid})
    dump(ROOT/'launch.json',{'jobs':jobs,'time':time.time()});print(jobs,flush=True)


def evaluate():
    labels_by_dataset={ds:read(ROOT/f'labels/{ds}.json') for ds in ['zh_en','ja_en','fr_en','FBDB15K','FBYG15K']};report={}
    tasks=selected_tasks(read(ROOT/'tasks.json'))
    for cohort in {t['cohort'] for t in tasks}:
        labels=labels_by_dataset[next(ds for ds in labels_by_dataset if cohort.startswith(ds+'_'))]
        report[cohort]={};outputs={}
        conditions=[]
        if os.environ.get('SGMEA_V69_INCLUDE_BASELINE','1') != '0':
            conditions.append('no_acquisition')
            if os.environ.get('SGMEA_V69_INCLUDE_RETHINK','1') != '0':
                conditions.append('no_acquisition_rethink')
        conditions += list(METHODS)
        for c in conditions:
            cases={}
            for t in tasks:
                if t['cohort']!=cohort:continue
                k=t['key'];p=ROOT/f'runs/{cohort}/{k}/{c}/decision.json'
                if not p.exists():continue
                d=read(p);gold=labels[read(ROOT/f'inputs/{cohort}/{k}.json')['source']]
                cases[t['index']]={'correct':d['uri']==gold,'uri':d['uri'],'gold':gold,'seconds':sum(x['seconds'] for x in d['calls']),'inspections':d['inspections']}
            outputs[c]=cases
            report[cohort][c]={'completed':len(cases),'correct':sum(x['correct'] for x in cases.values()),'mean_seconds':sum(x['seconds'] for x in cases.values())/len(cases) if cases else None,'cases':cases}
        for c in METHODS:
            baseline='no_acquisition_reason' if c.endswith('_reason') else 'no_acquisition'
            common=outputs[c].keys()&outputs[baseline].keys();report[cohort][c]['paired']={'n':len(common),'baseline':baseline,
                'fixed':[i for i in common if not outputs[baseline][i]['correct'] and outputs[c][i]['correct']],
                'broken':[i for i in common if outputs[baseline][i]['correct'] and not outputs[c][i]['correct']]}
            if 'no_acquisition_rethink' in outputs:
                rethink_common=outputs[c].keys()&outputs['no_acquisition_rethink'].keys()
                report[cohort][c]['paired_rethink']={'n':len(rethink_common),'fixed':[i for i in rethink_common if not outputs['no_acquisition_rethink'][i]['correct'] and outputs[c][i]['correct']],'broken':[i for i in rethink_common if outputs['no_acquisition_rethink'][i]['correct'] and not outputs[c][i]['correct']]}
    dump(ROOT/'report.json',report);print(json.dumps({g:{c:{k:v for k,v in x.items() if k!='cases'} for c,x in rows.items()} for g,rows in report.items()},ensure_ascii=False))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['launch','worker','evaluate']);ap.add_argument('--worker-id',type=int,default=0);a=ap.parse_args()
    if a.mode=='worker':worker(a.worker_id)
    else:globals()[a.mode]()
