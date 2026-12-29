import os,sys,hashlib,json,time,traceback
from pathlib import Path
here=Path(__file__).resolve().parent
base=here.parents[1]/'output'
root=base/'MMEA_V38_20261222_run7'
snapshot=root/('resume_code' if (root/'resume_code').is_dir() else 'code_snapshot')
fit=base/'MMEA_V38_run7_fit_20261224_2251'
ranks=here.parent/'mrr'
prev=here
work=base/here.name
def rd(p):return json.loads(p.read_bytes())
def write(p,data):
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix('.'+str(os.getpid())+'.tmp')
    with tmp.open('x') as f:json.dump(data,f,ensure_ascii=False,allow_nan=False)
    os.link(tmp,p)
    tmp.unlink()
def digest(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
cfg=rd(root/'protocol.json')
src=Path(cfg['source'])
tasks={t['dataset']+'/'+t['key']:t for t in rd(root/'tasks.json')}
H='ABCDEFGHIJ'
def rel(case):
    t=tasks[case];return Path(t['cohort'])/t['key']
def pool(s):
    return [dict(question_id=b['id'],modality=b['modality'],question=b['question'],query=b['query'],priority_candidates=[]) for b in s['branches']]
def preview(case):
    folder=root/'runs'/rel(case)/'calls'
    file,=folder.glob('*_planner_choice.user.json')
    return rd(file)['ENTITY_EVIDENCE'],rd(file.with_name(file.name.replace('user','meta')))['images']
def start():
    for name in ['unified_agent_dependencies_py39','review_validation_dependencies_py39']:sys.path.insert(0,str(base/name))
    sys.path.insert(0,str(snapshot))
    import jsonschema,torch
    from run_partition_model_pilot import load_model
    from unified_agent.modality_agents_states import RoleClient
    model=load_model({'model':cfg['model'],'gpus_per_worker':1})
    for k in ['shared_image_max_pixels','long_context_cache','cache_offload_threshold','force_eos_on_json_complete','fast_boundary_cache','compact_prediction_rows_json','compact_predictor_json']:
        setattr(model,k,cfg[k])
    prompts={p.name.split('.system.txt')[0]:p.read_text() for p in (root/'prompts').glob('*.system.txt')}
    def client(folder):
        return RoleClient(model,prompts,folder/('calls_'+str(time.time_ns())),jsonschema.validate)
    return model,client
