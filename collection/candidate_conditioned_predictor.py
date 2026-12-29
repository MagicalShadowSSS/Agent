"""Two internal tasks of the same Predictor and same model, not new agents.

The question task sees all candidates and may read belief. The conditional
forecast task sees a fixed question, actual observation history and the local
SRC/candidate Preview, but no belief or derived priority. Every A-J is forecast;
no candidate filtering or probability correction is performed.
"""
from copy import deepcopy
import re

from sequential_contracts import PROBABILITY_TRIPLES, decode_mn_predictions

LABELS=tuple('ABCDEFGHIJ')
POLICY_KEYS={'CANDIDATE_BELIEFS','BELIEF_GROUPS','belief_before','belief_after',
             'leading_handles','leading_observation_statuses','priority_candidates',
             'ranked_candidates','BELIEF_AWARE_CONTEXT'}


def observation_only(value):
    if isinstance(value,dict):
        return {k:observation_only(v) for k,v in value.items() if k not in POLICY_KEYS}
    if isinstance(value,list):
        return [observation_only(v) for v in value]
    return deepcopy(value)

FORECAST_TASK_PROMPT="""PREDICTOR_PHASE identifies your current internal task.
For question_generation, follow the question-generation instructions and schema:
use all SRC/A-J Preview, current belief and actual cross-modal history to propose
up to QUESTION_GENERATION_LIMIT executable, complementary questions. Do not emit
M/N in this phase. Questions must apply to all ten candidates, even when motivated
by a leading ambiguity. Names guide context; visual observations require pixels.

For mn_forecast, do NOT generate or choose a question, read hidden originals,
choose an entity or estimate identity probability. The question is already fixed.
Forecast only FOCUS_CANDIDATE's future comparison with SRC under two hypotheses:
M = P(Support,Conflict,Unknown | this candidate truly matches, question, history);
N = P(Support,Conflict,Unknown | this candidate does NOT match, question, history).
These are future Reader observation distributions, not probabilities of identity.
There is deliberately no belief in this forecast input. Never infer it from handle
order, or turn apparent plausibility into manufactured Support likelihood.

Reader will search complete originals with the supplied native query and bounded
page, or inspect the actual images. Preview omission is not original-record absence.
Predict AFTER retrieval: uncertainty about an unread value is not automatically
Reader Unknown. Unknown means no usable comparable evidence after that operation:
missing records, unreadable pixels, unmatched roles/units, or a bounded-page miss.
Marginalize over availability and values; do not invent a hidden value. A true match
can still yield Conflict/Unknown through noise or missingness. A false match can
still yield Support through a shared fact. N does not mean Conflict by definition.

Keep already visible facts fixed under both hypotheses. Compare exactly the same
semantic property/role in both branches. Shared country/type or a related entity
may be nonunique; incoming/outgoing roles and inverse KG encodings matter. Do not
copy another candidate's observation, force M/N separation, or suppress Unknown to
create EVSI. For visual, use the supplied pixels; names/history are attention context,
not new visual facts. CANDIDATE_MODALITY_AVAILABLE=false means no originals/images:
the schema then requires this same model to emit Unknown with probability100 in
both branches. No program fills or edits probability values.

Return the focused handle, O and complete M/N percentage strings using the existing
five-point grid summing to100 in Support,Conflict,Unknown order. O: D=directly
comparable, S=shared/nonunique, A=unread/ambiguous/low quality, N=no usable evidence.
No per-candidate prose, EVSI calculation, ranking or final URI."""


def forecast_payload(payload, question, handle):
    if handle not in LABELS:
        raise ValueError('Focused candidate must be A-J')
    evidence=payload['EVIDENCE']
    records={match.group(1):match.group(0).rstrip('\n') for match in re.finditer(
        r'^RECORD (SRC|[A-J])\n.*?^END RECORD \1(?:\n|$)',evidence,flags=re.M|re.S)}
    if 'SRC' not in records or handle not in records:
        raise ValueError('Cannot isolate actual SRC and candidate Preview records')
    history=[]
    for receipt in payload.get('HISTORY',[]):
        history.append({k:observation_only(receipt[k]) for k in
            ('question_id','modality','question','query','reader_output','cited_records')
            if k in receipt})
    context=payload['QUESTION_GENERATION_CONTEXT']
    return {'PREDICTOR_PHASE':'mn_forecast','MODALITY':payload['MODALITY'],
        'FOCUS_CANDIDATE':handle,'ALL_CANDIDATE_HANDLES':list(LABELS),
        'QUESTION':{k:deepcopy(question[k]) for k in
            ('question_id','modality','question','query') if k in question},
        'EVIDENCE':'EVIDENCE_MODALITY '+payload['MODALITY']+'\n'+records['SRC']+'\n'+records[handle],
        'VISIBLE_NAMES':{h:deepcopy(payload['VISIBLE_NAMES'][h]) for h in ('SRC',handle)},
        'HISTORY':history,
        'EXECUTED_QUESTIONS':{'question_ids':deepcopy(context['previous_question_ids']),
                             'query_focuses':deepcopy(context['previous_query_focuses'])},
        'CANDIDATE_MODALITY_AVAILABLE':context['candidate_modality_available'][handle],
        'OBSERVATION_ORDER':['Support','Conflict','Unknown']}


def forecast_schema(handle, available):
    properties={'candidate':{'type':'string','enum':[handle]},
        'O':{'type':'string','enum':['D','S','A','N'] if available else ['N']},
        'M':{'type':'string','enum':list(PROBABILITY_TRIPLES) if available else ['0,0,100']},
        'N':{'type':'string','enum':list(PROBABILITY_TRIPLES) if available else ['0,0,100']}}
    return {'type':'object','properties':properties,'required':list(properties),
            'additionalProperties':False}


def forecast_images(images, handle):
    return [(label,path) for label,path in images if label.split('.',1)[0] in {'SRC',handle}]


def forecast_questions(client, predictions, questions, contexts, visual_images, batch_size=4):
    if batch_size not in (2,4):
        raise ValueError('Forecast batches must be bounded to2 or4')
    requests,keys=[],[]
    for prediction in predictions:
        qid=prediction['question_id'];question=questions[qid]
        for h in LABELS:
            payload=forecast_payload(contexts[question['modality']],question,h)
            requests.append(('sequential_predictor',payload,
                forecast_images(visual_images,h) if question['modality']=='visual' else [],
                forecast_schema(h,payload['CANDIDATE_MODALITY_AVAILABLE'])))
            keys.append((qid,h))
    emitted={};failures=[]
    for start in range(0,len(requests),batch_size):
        chunk=requests[start:start+batch_size]
        outputs=client.batch(chunk) if len(chunk)>1 else [client(*chunk[0])]
        if len(outputs)!=len(chunk):
            raise ValueError('Forecast batch omitted a candidate response')
        for (qid,h),output,request in zip(keys[start:start+batch_size],outputs,chunk):
            if isinstance(output,Exception):
                failures.append({'question_id':qid,'handle':h,'error':str(output)})
                continue
            available=request[1]['CANDIDATE_MODALITY_AVAILABLE']
            if (output.get('candidate')!=h or set(output)!={'candidate','O','M','N'}
                    or any(output.get(k) not in PROBABILITY_TRIPLES for k in ('M','N'))
                    or (not available and (output['O']!='N'
                        or any(output[k]!='0,0,100' for k in ('M','N'))))):
                failures.append({'question_id':qid,'handle':h,'error':'invalid_unmodified_model_forecast'})
                continue
            emitted[qid,h]={k:output[k] for k in ('O','M','N')}
    result=[]
    for prediction in predictions:
        qid=prediction['question_id'];question=questions[qid]
        if any((qid,h) not in emitted for h in LABELS):
            continue
        row={**deepcopy(prediction),'candidate_predictions':{h:emitted[qid,h] for h in LABELS},
             'observability':question.get('observability',''),
             'generated_question':question['question'],'generated_query':question['query']}
        try:
            result+=decode_mn_predictions({qid:row},[question])
        except ValueError as error:
            failures.append({'question_id':qid,'error':str(error)})
    return result,failures
