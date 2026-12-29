"""Every owner is forecast, unchanged numbers, and no belief channel to M/N."""
from copy import deepcopy
import json
import unittest
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import jsonschema
from candidate_conditioned_predictor import (forecast_payload, forecast_schema,
                                            forecast_questions, forecast_images)


class CandidateForecastTest(unittest.TestCase):
    def setUp(self):
        self.context={'MODALITY':'attribute',
            'EVIDENCE':'EVIDENCE_MODALITY attribute\n'+'\n'.join(
                'RECORD '+h+'\n'+('['+h+'.attribute.0] fact '+h+'\n' if h!='C' else '')+
                'END RECORD '+h for h in ['SRC']+list('ABCDEFGHIJ')),
            'VISIBLE_NAMES':{h:[h] for h in ['SRC']+list('ABCDEFGHIJ')},
            'CANDIDATE_BELIEFS':{h:.1 for h in 'ABCDEFGHIJ'},
            'BELIEF_GROUPS':[{'belief':.1,'handles':list('ABCDEFGHIJ')}],
            'HISTORY':[{'question_id':'relation.r1.1','modality':'relation',
                'reader_output':{'source_available':True,'source_observation':{'status':'Support'},
                                 'belief_after':{'A':.99}},'belief_after':{'A':.99}}],
            'QUESTION_GENERATION_CONTEXT':{'previous_question_ids':['relation.r1.1'],
                'previous_query_focuses':['relation:artist'],
                'candidate_modality_available':{h:h!='C' for h in 'ABCDEFGHIJ'}}}
        self.question={'question_id':'attribute.r2.1','modality':'attribute',
            'question':'Compare actual source birth year.','query':{'kind':'attribute_predicate_value',
            'focus':'birthYear'},'observability':'Source preview anchor; unread counterpart.'}

    def test_belief_only_change_cannot_change_fixed_question_forecast_input(self):
        a=forecast_payload(self.context,self.question,'A')
        changed=deepcopy(self.context)
        changed['CANDIDATE_BELIEFS']={'A':.99}
        changed['BELIEF_GROUPS']=[{'belief':.99,'handles':['A']}]
        changed['HISTORY'][0]['belief_after']={'B':.99}
        changed['HISTORY'][0]['reader_output']['belief_after']={'B':.99}
        b=forecast_payload(changed,self.question,'A')
        self.assertEqual(a,b)
        for forbidden in ('belief_after','CANDIDATE_BELIEFS','BELIEF_GROUPS'):
            self.assertNotIn(forbidden,json.dumps(a))
        self.assertEqual(a['HISTORY'][0]['modality'],'relation')
        self.assertEqual(a['EXECUTED_QUESTIONS']['question_ids'],['relation.r1.1'])

    def test_only_src_and_focused_preview_but_all_ten_forecasts_required(self):
        x=forecast_payload(self.context,self.question,'B')
        self.assertIn('RECORD SRC',x['EVIDENCE'])
        self.assertIn('RECORD B',x['EVIDENCE'])
        self.assertNotIn('RECORD A',x['EVIDENCE'])
        self.assertEqual(set(x['VISIBLE_NAMES']),{'SRC','B'})
        self.assertEqual(x['ALL_CANDIDATE_HANDLES'],list('ABCDEFGHIJ'))
        self.assertFalse(forecast_payload(self.context,self.question,'C')['CANDIDATE_MODALITY_AVAILABLE'])

    def test_images_are_actual_src_and_owner_only(self):
        images=[(h+'.image.preview',h+'.png') for h in ['SRC','A','B','C']]
        self.assertEqual(forecast_images(images,'B'),[images[0],images[2]])

    def test_known_absence_schema_does_not_allow_fake_probability_separation(self):
        schema=forecast_schema('C',False)
        valid={'candidate':'C','O':'N','M':'0,0,100','N':'0,0,100'}
        jsonschema.validate(valid,schema)
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate({**valid,'M':'70,10,20'},schema)

    def test_complete_predictions_preserve_each_emitted_probability(self):
        class Client:
            def __init__(inner):inner.calls=[];inner.batch_sizes=[]
            def __call__(inner,role,payload,images,schema):
                inner.calls.append(payload)
                h=payload['FOCUS_CANDIDATE']
                result=({'candidate':h,'O':'D','M':'70,10,20','N':'20,50,30'}
                        if payload['CANDIDATE_MODALITY_AVAILABLE'] else
                        {'candidate':h,'O':'N','M':'0,0,100','N':'0,0,100'})
                jsonschema.validate(result,schema)
                return result
            def batch(inner,requests):
                inner.batch_sizes.append(len(requests))
                return [inner(*r) for r in requests]
        client=Client();qid=self.question['question_id']
        predictions,failures=forecast_questions(client,[{'question_id':qid,'modality':'attribute'}],
            {qid:self.question},{'attribute':self.context},[])
        self.assertEqual(failures,[])
        self.assertEqual(len(client.calls),10)
        self.assertEqual(client.batch_sizes,[4,4,2])
        row=predictions[0]['candidate_predictions']
        self.assertEqual(set(row),set('ABCDEFGHIJ'))
        self.assertEqual(row['A']['M'],[.7,.1,.2])
        self.assertEqual(row['A']['N'],[.2,.5,.3])
        self.assertEqual(row['C']['M'],[0.,0.,1.])

    def test_internal_phase_dispatch_keeps_same_role_and_model_interface(self):
        from unified_agent.modality_agents_states import phase_system_prompt
        prompts={'sequential_predictor':'Generate questions',
                 'sequential_predictor_mn':'Forecast conditional observations'}
        self.assertEqual(phase_system_prompt(prompts,'sequential_predictor',
            {'PREDICTOR_PHASE':'question_generation'}),'Generate questions')
        self.assertEqual(phase_system_prompt(prompts,'sequential_predictor',
            {'PREDICTOR_PHASE':'mn_forecast'}),'Forecast conditional observations')
        self.assertEqual(phase_system_prompt(prompts,'sequential_predictor',{}),'Generate questions')

    def invoke(self,no_mn=False,no_receipts=False,limit=1,collect=False):
        from test_sequential_evsi import SequentialWorkflowTest, FixtureTokenizer
        from run_partition_model_pilot import run_case_sequential
        captured=[]
        class Client:
            def __init__(inner,*args):inner.calls=[]
            def batch(inner,requests):return [inner(*r) for r in requests]
            def __call__(inner,role,payload,images,schema):
                captured.append((role,deepcopy(payload)))
                inner.calls.append({'role':role,'seconds':0})
                if role=='sequential_predictor':
                    if payload.get('PREDICTOR_PHASE')=='mn_forecast':
                        if no_mn:raise AssertionError('No-M/N must not forecast')
                        return {'candidate':payload['FOCUS_CANDIDATE'],'O':'D',
                                'M':'80,10,10','N':'15,65,20'}
                    n=len(payload['QUESTION_GENERATION_CONTEXT']['previous_question_ids'])
                    count = payload['QUESTION_GENERATION_LIMIT']
                    self.assertEqual(schema['properties']['questions']['maxItems'], count)
                    return {'questions':[{'question':f'Compare source birth year {i}.',
                        'query':{'focus':f'birthYear {n} {i}'},'observability':'Actual source year comparison.'}
                        for i in range(count)]}
                if role.startswith('sequential_reader'):
                    return {'question_id':payload['TASK']['question_id'],
                        'source_observation':{'status':'Support','signature':'year1980',
                            'evidence_refs':[payload['RECORDS']['SRC'][0]['id']]},
                        'candidate_observations':{h:{'status':'Support' if h=='A' else 'Conflict',
                            'signature':'year1980' if h=='A' else 'year1990',
                            'evidence_refs':[payload['RECORDS'][h][0]['id']]} for h in 'ABCDEFGHIJ'}}
                if role=='question_selector':
                    return {'question_id':payload['CANDIDATE_QUESTIONS'][0]['question_id']}
                return {'uri':'uri:B'}
        with tempfile.TemporaryDirectory() as tmp:
            root,source,task=SequentialWorkflowTest().fixture(Path(tmp))
            config={'budget':2,'sequential_context':'compact_clean','predictor_encoding':'rows',
                'predictor_batching':'joint',
                'candidate_conditioned_predictor':True,'known_absence_constraint':True,
                'matched_initial_information':True,'choice_images':'individual',
                'choice_records':'preview5','selection_strategy':'llm_selection_no_mn' if no_mn else 'adaptive_evsi',
                'early_stop':'none','choice_reference':'none',
                'ablation_flags':{'no_belief':False,'no_receipts':no_receipts}}
            if limit is not None:
                config['questions_per_modality'] = limit
            if collect:
                config.update(budget=1, collect_all_proposals=True)
            (root/'protocol.json').write_text(json.dumps(config))
            with patch('unified_agent.modality_agents_states.RoleClient',Client):
                result=run_case_sequential(root,source,task,SimpleNamespace(tokenizer=FixtureTokenizer()))
        return result,captured

    def test_one_round_collects_every_question_with_default_and_custom_limits(self):
        for limit, expected in ((None, 3), (1, 1), (4, 4)):
            with self.subTest(limit=limit):
                result, _ = self.invoke(limit=limit, collect=True)
                self.assertEqual(result['questions_per_modality'], expected)
                self.assertEqual(len(result['rounds']), 1)
                branches = result['branch_receipts']
                self.assertEqual(len({b['question_id'] for b in branches}), expected)
                self.assertTrue(all(b['reader_output']['valid'] for b in branches))

    def test_mock_end_to_end_exact_evsi_update_and_actual_llm_choice_remain(self):
        result,calls=self.invoke()
        forecasts=[p for role,p in calls if p.get('PREDICTOR_PHASE')=='mn_forecast']
        self.assertTrue(forecasts)
        self.assertTrue(result['rounds'])
        self.assertEqual(result['uri'],'uri:B')
        self.assertGreater(result['beliefs']['A'],result['beliefs']['B'])
        for attempt in result['selection_attempts']:
            for d in attempt['selection']['diagnostics']:
                self.assertEqual(d['observation_outcomes'],59049)
        self.assertFalse(result['labels_loaded'])

    def test_mock_no_mn_never_forecasts_and_retains_uniform_belief(self):
        result,calls=self.invoke(no_mn=True)
        self.assertFalse(any(p.get('PREDICTOR_PHASE')=='mn_forecast' for _,p in calls))
        self.assertTrue(all(abs(p-.1)<1e-12 for p in result['beliefs'].values()))
        self.assertTrue(all(not a['selection']['diagnostics'] for a in result['selection_attempts']))

    def test_mock_no_receipts_keeps_queries_without_observation_leak(self):
        _,calls=self.invoke(no_receipts=True)
        forecasts=[p for _,p in calls if p.get('PREDICTOR_PHASE')=='mn_forecast']
        self.assertTrue(forecasts)
        self.assertTrue(any(p['EXECUTED_QUESTIONS']['question_ids'] for p in forecasts))
        for p in forecasts:
            self.assertEqual(p['HISTORY'],[])
            if p['EXECUTED_QUESTIONS']['question_ids']:
                self.assertTrue(p['EXECUTED_QUESTIONS']['query_focuses'])


if __name__=='__main__':
    unittest.main()
