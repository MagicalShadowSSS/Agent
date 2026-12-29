from common import *
from collections import Counter
from templates import inputs,restore,d,torch
from partition_model_adapter import acquire_joint_question
from candidate_conditioned_predictor import forecast_questions
from sequential_contracts import (reference_set_reader_schema,missing_modality_reader_schema,canonicalize_joint_reader_refs,normalize_joint_reader,cited_original_records,observations_to_categories)
from sequential_policy import observation_context
from evsi import update_beliefs
import jsonschema
plans=rd(here/'fixed_plan.json')
features=rd(work/'features.json')
def execute(case,model,client,net):
    folder=work/'fixed'/case
    path=folder/'result.json'
    if path.exists():return
    plan=plans[case]
    result=dict(case=case,question_pool_id=plan['question_pool_id'],selected=None)
    if plan['chosen'] is None:
        write(path,result)
        return
    q=plan['pool'][plan['chosen']]
    m=q['modality'];qid=q['question_id']
    result['selected']=qid
    inp,ev,contexts=inputs(case)
    evidence,images=preview(case)
    uris=[c['uri'] for c in inp['candidates']]
    call=client(folder)
    stage=folder/'branch.json'
    if not stage.exists():
        forecast_path=folder/'forecast.json'
        if not forecast_path.exists():
            predictions,fail=forecast_questions(call,[dict(question_id=qid,modality=m)],{qid:q},contexts,images)
            write(forecast_path,dict(predictions=predictions,fail=fail))
        forecasts=rd(forecast_path)
        pred=next(iter(forecasts['predictions']),None)
        payload,pixels=acquire_joint_question(ev,{},q,model.tokenizer,row_token_limit=cfg['reader_row_token_limit'])
        role='sequential_reader_'+m
        payload['READER_ROUTE']=role
        records=payload['RECORDS']
        schema=missing_modality_reader_schema(reference_set_reader_schema(q,records),records)
        for attempt in range(2):
            try:
                response=call(role,payload,pixels,schema)
                response,audit=canonicalize_joint_reader_refs(response)
                output=normalize_joint_reader(response,q,records)
                if audit:output['reference_deduplication']=audit
                break
            except (ValueError,jsonschema.ValidationError) as exc:
                if attempt:output=dict(question_id=qid,valid=False,status='invalid_joint_receipt',error=str(exc))
                else:payload['FORMAT_CORRECTION']=str(exc)
        branch={k:q[k] for k in ['question_id','modality','question','query']}
        branch.update(target_ref=None,reader_output=output,cited_records=cited_original_records(output,records),prediction=pred)
        write(stage,branch)
    branch=rd(stage)
    output=branch['reader_output'];pred=branch['prediction']
    beliefs={h:.1 for h in H}
    if pred and output.get('valid') and output.get('source_available'):
        try:
            beliefs=update_beliefs(pred,beliefs,tuple(H),observations_to_categories(output),observed_labels=[h for h in H if h not in output.get('invalid_handles',[])])['beliefs']
        except Exception:beliefs={h:.1 for h in H}
    receipt={k:v for k,v in branch.items() if k!='prediction'}
    receipt['reader_output']=observation_context(output)
    choice=folder/'choice.json'
    if not choice.exists():
        schema={'type':'object','properties':{'uri':{'type':'string','enum':uris}},'required':['uri'],'additionalProperties':False}
        vote=call('planner_choice',dict(ENTITY_EVIDENCE=evidence,RECEIPTS=[receipt],CANDIDATE_BELIEFS=beliefs),images,schema)
        write(choice,vote)
    vote=uris.index(rd(choice)['uri'])
    obs,measure,measured=d.receipt(branch,['sequential_reader_'+m],Counter())
    b={k:torch.tensor([v]) for k,v in features[case].items()}
    with torch.no_grad():
        x,z=net.initial(b)
        v,di,r=net.update(z,b['c0'],*[torch.tensor([[val]]) for val in [vote,obs,measure,measured]])
        scores=z+(v+di+r)[:,0]
        assert torch.isfinite(scores).all()
        order=scores.argsort(dim=-1,descending=True,stable=True)[0].tolist()
    result.update(final_order=[uris[j] for j in order],reader_valid=bool(output.get('valid')),source_available=bool(output.get('source_available')),has_forecast=bool(pred),vote=vote)
    write(path,result)
def main():
    wid=int(sys.argv[1])
    net=restore()
    model,client=start()
    print('ready',time.ctime())
    cases=list(plans)[wid::4]
    for attempt in range(2):
        failed=[]
        for i,case in enumerate(cases):
            try:execute(case,model,client,net)
            except Exception:
                traceback.print_exc()
                failed.append(case)
                torch.cuda.empty_cache()
                if len(failed)>=4 and i<6:raise
            if i<4 or i%10==0:print(i,case,time.ctime(),len(failed))
        cases=failed
        if not cases:break
    print('finished',time.ctime(),cases)
    assert not cases
if __name__=='__main__':main()
