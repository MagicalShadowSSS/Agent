from common import *
wid=int(sys.argv[1])
states=rd(prev/'states.json')
model,client=start()
print('model loaded',wid,time.ctime())
def select(s):
    case=s['case']
    folder=work/'llm'/case
    if (folder/'result.json').exists():return
    qs=pool(s)
    ids=[q['question_id'] for q in qs]
    if len(qs)<2:answer=next(iter(ids),None)
    else:
        evidence,images=preview(case)
        inp=rd(src/'inputs'/rel(case).with_suffix('.json'))
        uris=[c['uri'] for c in inp['candidates']]
        initial=rd(base/'MMEA_V38_run7_branch_choice_20261224'/'runs'/rel(case)/'initial.json')['choice']
        z={h:float(inp['baseline']['scores'][u])+.35*(h==initial) for h,u in zip(H,uris)}
        payload=dict(CANDIDATE_QUESTIONS=qs,ENTITY_EVIDENCE=evidence,HISTORY=[],SELECTION_POLICY='LLM question selection; do not compute EVSI.',CANDIDATE_BELIEFS={h:0.1 for h in H},INITIAL_SCORES=z)
        schema=dict(type='object',properties={'question_id':{'type':'string','enum':ids}},required=['question_id'],additionalProperties=False)
        answer=client(folder)('question_selector',payload,images,schema)['question_id']
        assert answer in ids
    write(folder/'result.json',dict(case=case,question_pool_id=digest([case,qs]),selected=answer,called=len(qs)>1))
errors=0
for i,s in enumerate(states[wid::4]):
    try: select(s)
    except Exception:
        traceback.print_exc()
        errors+=1
        if errors>=3:raise
    if i%20==0:print(i,s['case'],time.ctime(),errors)
print('finished',time.ctime(),errors)
