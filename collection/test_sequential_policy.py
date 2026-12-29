"""Stop safeguards, clean ablations and lossless wire regression checks."""
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from hypothesis_partition import LABELS
from sequential_policy import (before_generation_stop, compact_predictor_context,
    belief_frontier, evidence_separation, expand_row_generation,
    evsi_stopping, row_generation_schema, choice_evidence_stop,
    weak_attribute_question_reason)
from sequential_contracts import decode_mn_question_generation, mn_question_generation_schema
from evsi import select_mn_question


def receipt(support='A', conflicts=('B',), valid=True, available=True):
    return {'question_id': 'attribute.r1.1', 'modality': 'attribute',
            'question': 'Compare date', 'query': {'focus': 'date'},
            'reader_output': {'valid': valid, 'source_available': available,
                'source_observation': {'status': 'Support', 'signature': '2000',
                                       'evidence_refs': ['SRC.attribute.7']},
                'invalid_handles': [], 'candidate_observations': {
                    h: {'status': 'Support' if h == support else 'Conflict' if h in conflicts else 'Unknown',
                        'signature': '2000' if h == support else '1999' if h in conflicts else None,
                        'evidence_refs': [h+'.attribute.8'] if h == support or h in conflicts else []}
                    for h in LABELS}}}


class StoppingTest(unittest.TestCase):
    def test_known_absence_model_schema_retains_every_emitted_probability(self):
        import jsonschema
        from lmformatenforcer import JsonSchemaParser
        schema = row_generation_schema('attribute',max_questions=1,known_unavailable={'B'})
        row_schema = schema['properties']['questions']['items']['properties']['candidate_predictions']['properties']
        item = {'question':'Compare the actual original birth years.',
                'query':{'focus':'birthYear'},'observability':'Actual birth year is to be retrieved.',
                'candidate_predictions':{h:['A','70,10,20','20,45,35'] for h in LABELS}}
        item['candidate_predictions']['B'] = {'O':'N','M':'0,0,100','N':'0,0,100'}
        raw = {'questions':[item]}
        before = deepcopy(raw)
        jsonschema.validate(raw,schema)
        parser = JsonSchemaParser(row_schema['B'])
        for char in json.dumps(item['candidate_predictions']['B']):
            self.assertIn(char,parser.get_allowed_characters())
            parser = parser.add_character(char)
        self.assertTrue(parser.can_end())
        expanded = expand_row_generation(raw,'attribute',known_unavailable={'B'})
        self.assertEqual(raw,before)
        for h in LABELS:
            row = item['candidate_predictions'][h]
            expected = row if isinstance(row,dict) else dict(zip(('O','M','N'),row))
            self.assertEqual(expanded['questions'][0]['candidate_predictions'][h],expected)
        invalid = deepcopy(raw)
        invalid['questions'][0]['candidate_predictions']['B']['M'] = '70,10,20'
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate(invalid,schema)
        with self.assertRaisesRegex(ValueError,'deterministic Unknown'):
            expand_row_generation(invalid,'attribute',known_unavailable={'B'})

    def test_known_absence_is_supported_in_pairs_object_and_question_only(self):
        for encoding in ('pairs','object','questions_only'):
            schema = row_generation_schema('visual',encoding=encoding,max_questions=1,known_unavailable={'C'})
            props = schema['properties']['questions']['items']['properties']
            if encoding=='questions_only':
                self.assertNotIn('candidate_predictions',props)
            elif encoding=='pairs':
                self.assertEqual(props['candidate_predictions']['properties']['C']['items']['enum'],['0,0,100'])
            else:
                self.assertEqual(props['candidate_predictions']['properties']['C']['properties']['M']['enum'],['0,0,100'])
        with self.assertRaises(ValueError):
            row_generation_schema('visual',known_unavailable={'SRC'})

    def test_absence_metadata_is_boolean_and_complete_not_a_belief_threshold(self):
        from sequential_policy import known_unavailable_handles
        payload = {'QUESTION_GENERATION_CONTEXT':{'candidate_modality_available':{h:h!='G' for h in LABELS}}}
        self.assertEqual(known_unavailable_handles(payload),{'G'})
        payload['CANDIDATE_BELIEFS'] = {h:float(h=='G') for h in LABELS}
        self.assertEqual(known_unavailable_handles(payload),{'G'})
        payload['QUESTION_GENERATION_CONTEXT']['candidate_modality_available']['G'] = .01
        with self.assertRaises(ValueError):
            known_unavailable_handles(payload)

    def test_decision_query_and_no_mn_share_question_task(self):
        from sequential_policy import decision_query_prompt
        full = decision_query_prompt(1)
        no_mn = decision_query_prompt(1, no_mn=True)
        common = no_mn.split('\nReturn only questions', 1)[0]
        self.assertTrue(full.startswith(common))
        self.assertIn('Generate up to 1', full)
        self.assertIn('M_i=P(Y_i |', full)
        self.assertNotIn('M_i=P(Y_i |', no_mn)
        self.assertNotIn('80,10,10', full)
        self.assertIn('not an exhaustive menu', common)
        self.assertIn('real cross-modal HISTORY', common)
        self.assertIn('every A-J by the same standard', common)
        self.assertIn('existing five-point grid', full)
        self.assertIn('Generate up to 3', decision_query_prompt())
        for invalid in (0, -1, True, 1.5, '3'):
            with self.assertRaises(ValueError):
                decision_query_prompt(invalid)

    def test_cited_original_history_is_removed_only_by_receipt_ablation(self):
        r = receipt()
        r['cited_records'] = {'SRC':[{'id':'SRC.attribute.7','value':'ACTUAL_CITED_FACT'}]}
        preview = {h:{'name':[], 'attributes':[], 'relations':[], 'images':[]}
                   for h in ('SRC',)+LABELS}
        def payload(no_belief=False, no_receipts=False):
            return compact_predictor_context(preview, {}, 'relation',
                {h:.1 for h in LABELS}, [r], {r['question_id']}, {'attribute:date'},
                {h:1 for h in LABELS}, no_belief=no_belief, no_receipts=no_receipts,
                question_limit=1, preview_only_metadata=True)
        self.assertIn('ACTUAL_CITED_FACT', json.dumps(payload()['HISTORY']))
        self.assertIn('ACTUAL_CITED_FACT', json.dumps(payload(no_belief=True)['HISTORY']))
        no_history = payload(no_receipts=True)
        self.assertNotIn('ACTUAL_CITED_FACT', json.dumps(no_history))
        self.assertEqual(no_history['HISTORY'], [])
        self.assertEqual(no_history['QUESTION_GENERATION_CONTEXT']['previous_question_ids'],
                         [r['question_id']])
        self.assertEqual(no_history['QUESTION_GENERATION_CONTEXT']['previous_query_focuses'],
                         ['attribute:date'])

    def test_presence_and_format_checks_are_not_alignment_questions(self):
        for text in (
                "Does the candidate have a termStart date recorded in YYYY-MM-DD format?",
                "Does the candidate have a recorded population value in integer format?",
                "Does the candidate have a recorded areaTotal value in square kilometers?",
                "Does the candidate have a recorded subdivisionType value?"):
            self.assertIsNotNone(weak_attribute_question_reason(
                {'modality':'attribute','question':text}), text)
        for text in (
                "Does the candidate's termStart equal SRC's termStart value?",
                "Does the candidate have a deathDate recorded as '--11-11'?",
                "Does the candidate have a 'name' attribute containing the Japanese text 'エドワード・ジョン・スペンサー'?"):
            self.assertIsNone(weak_attribute_question_reason(
                {'modality':'attribute','question':text}), text)
        self.assertIsNone(weak_attribute_question_reason(
            {'modality':'relation','question':'Does the candidate have a spouse relation?'}))

    def test_choice_agreement_stop_cannot_use_an_unsupported_planner_choice(self):
        self.assertFalse(choice_evidence_stop([receipt()], 'B', True, False)['stop'])
        self.assertTrue(choice_evidence_stop([receipt()], 'A', True, False)['stop'])
        self.assertFalse(choice_evidence_stop([receipt()], 'A', True, True)['stop'])

    def test_concentrated_wrong_belief_without_support_never_stops(self):
        b = {h: .01 for h in LABELS}; b['B'] = .91
        self.assertFalse(before_generation_stop(b, [receipt()], ['attribute'])['stop'])

    def test_posterior_with_grounded_separation_stops(self):
        b = {h: .002 for h in LABELS}; b['A'] = .982
        self.assertTrue(before_generation_stop(b, [receipt()], ['attribute'])['stop'])

    def test_unknown_or_source_unavailable_is_not_clear_identity(self):
        b = {h: .002 for h in LABELS}; b['A'] = .982
        for r in [receipt(available=False), receipt(support=None, conflicts=()),
                  receipt(support='A', conflicts=())]:
            self.assertFalse(before_generation_stop(b, [r], ['visual'])['stop'])

    def test_conflicting_history_blocks_certificate(self):
        r = receipt(support='B', conflicts=('A',))
        self.assertFalse(evidence_separation([receipt(), r]))

    def test_wrong_owner_citations_cannot_certify_stop(self):
        r = receipt(); r['reader_output']['candidate_observations']['A']['evidence_refs'] = ['B.attribute.8']
        self.assertFalse(evidence_separation([r]))

    def test_no_available_modality_stops_without_likelihoods(self):
        self.assertEqual(before_generation_stop({h:.1 for h in LABELS}, [], [])['reason'],
                         'no_available_comparable_modality')

    def test_evsi_stop_is_only_a_threshold_on_unchanged_scores(self):
        selection = {'diagnostics': [{'evsi': .003}, {'evsi': .008}]}
        before = deepcopy(selection)
        self.assertFalse(evsi_stopping(selection, .005)['stop'])
        self.assertTrue(evsi_stopping(selection, .01)['stop'])
        self.assertEqual(before, selection)


class ContextAndWireTest(unittest.TestCase):
    def test_compact_json_filter_preserves_spaces_inside_string_values(self):
        from lmformatenforcer.jsonschemaparser import StringParsingState
        from unified_agent.decoder_optimization import compact_structural_json

        enforcer = SimpleNamespace(
            tokenizer_tree=SimpleNamespace(tokens_to_strs={1: ' ', 2: 'A', 3: ' B'}),
            _compute_allowed_tokens=lambda tokens, state: setattr(state, 'allowed_tokens', [1, 2, 3]))
        compact_structural_json(SimpleNamespace(token_enforcer=enforcer))
        outside = SimpleNamespace(parser=SimpleNamespace(object_stack=[]), allowed_tokens=[])
        enforcer._compute_allowed_tokens((), outside)
        self.assertEqual(outside.allowed_tokens, [2])
        inside_parser = StringParsingState.__new__(StringParsingState)
        inside_parser.seen_opening_quote = True
        inside_parser.seen_closing_quote = False
        inside = SimpleNamespace(parser=SimpleNamespace(object_stack=[inside_parser]), allowed_tokens=[])
        enforcer._compute_allowed_tokens((), inside)
        self.assertEqual(inside.allowed_tokens, [1, 2, 3])

    def test_row_only_compaction_leaves_question_options_untouched(self):
        from lmformatenforcer.jsonschemaparser import StringParsingState
        from unified_agent.decoder_optimization import compact_prediction_rows_json

        enforcer = SimpleNamespace(
            tokenizer_tree=SimpleNamespace(tokens_to_strs={1: ' ', 2: 'A', 3: ' B'}),
            _compute_allowed_tokens=lambda tokens, state: setattr(state, 'allowed_tokens', [1, 2, 3]))
        compact_prediction_rows_json(SimpleNamespace(token_enforcer=enforcer))
        question = SimpleNamespace(parser=SimpleNamespace(
            object_stack=[SimpleNamespace(current_key='question')]), allowed_tokens=[])
        enforcer._compute_allowed_tokens((), question)
        self.assertEqual(question.allowed_tokens, [1, 2, 3])
        rows = SimpleNamespace(parser=SimpleNamespace(
            object_stack=[SimpleNamespace(current_key='candidate_predictions')]), allowed_tokens=[])
        enforcer._compute_allowed_tokens((), rows)
        self.assertEqual(rows.allowed_tokens, [2])
        inside = StringParsingState.__new__(StringParsingState)
        inside.seen_opening_quote = True
        inside.seen_closing_quote = False
        row_text = SimpleNamespace(parser=SimpleNamespace(object_stack=[
            SimpleNamespace(current_key='candidate_predictions'), inside]), allowed_tokens=[])
        enforcer._compute_allowed_tokens((), row_text)
        self.assertEqual(row_text.allowed_tokens, [1, 2, 3])

    def test_query_schema_uses_only_current_visible_src_literals(self):
        attribute = row_generation_schema('attribute', max_questions=1,
            source_hints=[{'predicate':'lieuDeDécès'}, {'predicate':'nom'}])
        query = attribute['properties']['questions']['items']['properties']['query']['properties']
        self.assertEqual(set(query['focus']['enum']), {'lieuDeDécès', 'nom'})
        relation = row_generation_schema('relation', max_questions=1,
            source_hints=[{'predicate':'mère','direction':'in',
                           'source_neighbor':'Marie-Christine de Bourbon-Siciles'},
                          {'predicate':'enfants','direction':'out',
                           'source_neighbor':'Louis de Bourbon-Siciles'}])
        rq = relation['properties']['questions']['items']['properties']['query']['properties']
        self.assertEqual(set(rq['focus']['enum']), {'mère', 'enfants'})
        self.assertEqual(set(rq['direction']['enum']), {'incoming', 'outgoing'})
        self.assertIn('Marie-Christine de Bourbon-Siciles', rq['neighbor']['enum'])
        self.assertNotIn('mother', rq['focus']['enum'])

    def test_fixed_one_question_contract_preserves_all_candidate_likelihoods(self):
        preview = {h: {'attributes': [], 'relations': [], 'images': []}
                   for h in ['SRC'] + list(LABELS)}
        payload = compact_predictor_context(
            preview, {}, 'attribute', {h: .1 for h in LABELS},
            [], set(), set(), {}, question_limit=1)
        schema = row_generation_schema('attribute', max_questions=1)
        self.assertEqual(payload['QUESTION_GENERATION_LIMIT'], 1)
        self.assertEqual(schema['properties']['questions']['maxItems'], 1)
        candidate = schema['properties']['questions']['items']['properties']['candidate_predictions']
        self.assertEqual(set(candidate['required']), set(LABELS))
        self.assertEqual(row_generation_schema('attribute', max_questions=3)
                         ['properties']['questions']['maxItems'], 3)
        self.assertEqual(row_generation_schema('attribute', max_questions=9)
                         ['properties']['questions']['maxItems'], 9)

    def test_direction_word_cannot_make_missing_source_predicate_executable(self):
        from partition_model_adapter import generated_source_query_available
        from unified_agent.modality_agents import InvertedIndex
        row = {'id':'SRC.relation.1', 'direction':'out', 'predicate':'containedby',
               'neighbor':'opaque123', 'raw':'out containedby: opaque123'}
        ev = SimpleNamespace(indices={('SRC','relation'):InvertedIndex([row])},images={})
        q = {'modality':'relation','query':{'focus':'out country Australia'}}
        self.assertFalse(generated_source_query_available(ev,q))
        q['query']['focus']='out containedby'
        self.assertTrue(generated_source_query_available(ev,q))

    def test_uniform_frontier_preserves_all_ties(self):
        self.assertEqual(belief_frontier({h:.1 for h in LABELS}),
                         [{'belief': .1, 'handles': list(LABELS)}])

    def test_float_ties_do_not_duplicate_candidates_between_groups(self):
        b = {h:.1 for h in LABELS}; b['B'] += 1e-15
        groups = belief_frontier(b)
        self.assertEqual(len(groups), 1)
        self.assertEqual(set(groups[0]['handles']), set(LABELS))

    def test_receipt_ablation_keeps_dedup_but_no_factual_leak(self):
        preview = {h: {'attributes': [], 'relations': [], 'images': []} for h in ['SRC']+list(LABELS)}
        r = receipt(); r['belief_after'] = {'A': .99}
        payload = compact_predictor_context(preview, {}, 'relation', {h:.1 for h in LABELS},
            [r], {'attribute.r1.1'}, {('attribute','attribute_predicate_value','date')}, {},
            no_receipts=True)
        self.assertEqual(payload['HISTORY'], [])
        self.assertNotIn('2000', json.dumps(payload))
        self.assertNotIn('SRC.attribute.7', json.dumps(payload))
        self.assertEqual(payload['QUESTION_GENERATION_CONTEXT']['previous_question_ids'], ['attribute.r1.1'])
        self.assertNotIn('PAST_RECEIPTS', payload)

    def test_no_belief_keeps_cross_modal_facts_and_citations(self):
        preview = {h: {'attributes': [], 'relations': [], 'images': []} for h in ['SRC']+list(LABELS)}
        r = receipt(); r['belief_after'] = {'A': .99}
        payload = compact_predictor_context(preview, {}, 'visual', {h:.1 for h in LABELS},
            [r], {'old'}, set(), {}, no_belief=True)
        self.assertNotIn('CANDIDATE_BELIEFS', payload)
        self.assertNotIn('BELIEF_GROUPS', payload)
        self.assertNotIn('belief_after', json.dumps(payload))
        self.assertIn('SRC.attribute.7', json.dumps(payload))
        self.assertEqual(payload['HISTORY'][0]['modality'], 'attribute')
        self.assertNotIn('leading_handles', payload['HISTORY_DECISION_CONTEXT'])

    def test_history_guidance_appears_only_after_a_real_receipt(self):
        preview = {h: {'attributes': [], 'relations': [], 'images': []}
                   for h in ['SRC'] + list(LABELS)}
        beliefs = {h: .1 for h in LABELS}
        initial = compact_predictor_context(preview, {}, 'relation', beliefs,
            [], set(), set(), {})
        self.assertNotIn('HISTORY_DECISION_CONTEXT', initial)
        self.assertNotIn('HISTORY_GENERATION_RULE', initial)
        later = compact_predictor_context(preview, {}, 'relation', beliefs,
            [receipt(support=None, conflicts=())], set(), set(), {})
        self.assertTrue(later['HISTORY_DECISION_CONTEXT']['all_candidates_unknown'])
        self.assertEqual(later['HISTORY_DECISION_CONTEXT']['leading_handles'],
                         list(LABELS))
        self.assertIn('another modality', later['HISTORY_GENERATION_RULE'])

    def test_rows_decode_exactly_preserves_evsi_and_all_handles(self):
        raw = {'questions': [{'question': 'Compare date', 'query': {'focus': 'date'},
            'observability': 'Visible date', 'candidate_predictions': {
                h: ['D', '80,10,10', '15,65,20'] for h in LABELS}}]}
        converted = expand_row_generation(raw, 'attribute')
        decoded = decode_mn_question_generation(converted, 'attribute', compact_rows=True)
        self.assertEqual(decoded['valid_count'], 1)
        prediction = decoded['valid'][0]['prediction']
        same = {'question_id': prediction['question_id'], 'candidate_predictions': {
            h: {'M': [.8,.1,.1], 'N': [.15,.65,.2]} for h in LABELS}}
        a = select_mn_question([prediction], {h:.1 for h in LABELS}, LABELS)
        b = select_mn_question([same], {h:.1 for h in LABELS}, LABELS)
        self.assertEqual(a, b)
        self.assertEqual(a['diagnostics'][0]['observation_outcomes'], 59049)
        self.assertEqual(prediction['priority_candidates'], [])

    def test_rows_wrong_order_or_probability_are_rejected_not_repaired(self):
        for invalid in [['80,10,10','D','15,65,20'], ['D','80,20,10','15,65,20']]:
            raw = {'questions': [{'question': 'x', 'query': {'focus': 'date'},
                'observability': 'x', 'candidate_predictions': {h: invalid for h in LABELS}}]}
            with self.assertRaises(ValueError):
                expand_row_generation(raw, 'attribute')


class WorkflowTest(unittest.TestCase):
    def invoke(self, early='evidence', no_receipts=False, budget=2, batching='serial',
               planner_advice=None, stronger_second=True,
               weak_filter=False, weak_question=False, question_limit=2,
               compact_reader=False, compact_fallback_threshold=None,
               selection_strategy='adaptive_evsi', encoding='rows',
               choice_records='preview5', neutral_policy_context=False,
               visual=False, capture_images=None, canonical_refs=False, duplicate_refs=False,
               matched_info=False):
        import test_sequential_evsi as legacy
        from run_partition_model_pilot import run_case_sequential
        captured = []
        class Client:
            def __init__(self, model, prompts, folder, validator): self.calls = []
            def batch(self, requests):
                return [self(*request) for request in requests]
            def __call__(self, role, payload, images, schema):
                self.calls.append({'role': role})
                captured.append((role, deepcopy(payload)))
                if capture_images is not None:
                    capture_images.setdefault(role, []).append(list(images))
                if role == 'sequential_predictor':
                    n = len(payload['QUESTION_GENERATION_CONTEXT']['previous_question_ids'])
                    prediction=['D','95,0,5','0,95,5'] if n and stronger_second else ['D','80,10,10','15,65,20']
                    wording = ('Does the candidate have a recorded birthYear value?'
                               if weak_question else 'Compare year')
                    output = {'questions': [{'question': wording, 'query': {'focus': 'birthYear '+str(n)},
                        'observability': 'Original year records', 'candidate_predictions': {
                            h: prediction
                            for h in LABELS}}]}
                    properties = schema['properties']['questions']['items']['properties']
                    if 'candidate_predictions' not in properties:
                        del output['questions'][0]['candidate_predictions']
                    elif encoding == 'pairs':
                        output['questions'][0]['candidate_predictions'] = {
                            h: prediction[1:] for h in LABELS}
                    return output
                if role.startswith('sequential_reader'):
                    verbose = {'question_id': payload['TASK']['question_id'],
                        'source_observation': {'status':'Support','signature':'1980',
                            'evidence_refs':[payload['RECORDS']['SRC'][0]['id']]},
                        'candidate_observations': {h:{'status':'Support' if h=='A' else 'Conflict',
                            'signature':'1980' if h=='A' else '1990',
                            'evidence_refs':[payload['RECORDS'][h][0]['id']]} for h in LABELS}}
                    if duplicate_refs:
                        verbose['source_observation']['evidence_refs'] *= 3
                        for item in verbose['candidate_observations'].values():
                            item['evidence_refs'] *= 3
                    if 'q' in schema['properties']:
                        def short(item):
                            return {'s':item['status'],'v':item['signature'],
                                    'r':item['evidence_refs']}
                        return {'q':verbose['question_id'], 'o':{
                            'SRC':short(verbose['source_observation']),
                            **{h:short(verbose['candidate_observations'][h]) for h in LABELS}}}
                    return verbose
                if role == 'question_selector':
                    return {'question_id': payload['CANDIDATE_QUESTIONS'][0]['question_id']}
                result = {'uri': payload['ENTITY_EVIDENCE'].split('"uri": "')[1].split('"')[0]}
                if 'continue_acquisition' in schema['properties']:
                    result['continue_acquisition'] = False
                return result
        with tempfile.TemporaryDirectory() as temp:
            root, source, task = legacy.SequentialWorkflowTest().fixture(Path(temp))
            if visual:
                from PIL import Image
                image_path = Path(temp) / 'actual.png'
                Image.new('RGB', (16, 16), 'white').save(image_path)
                row = json.loads((source/'inputs/cohort/0001.json').read_text())
                uris = [row['source']] + row['baseline']['rank'][:10]
                (source/'image_indices/cohort.json').write_text(json.dumps(
                    {uri: str(image_path) for uri in uris}))
            config = {'budget':budget,
                'sequential_context':'compact_clean','predictor_encoding':encoding,
                'predictor_batching':batching,
                'questions_per_modality':question_limit,
                'compact_reader_wire':compact_reader,
                'canonicalize_reader_refs':canonical_refs,
                'compact_reader_fallback_support_threshold': compact_fallback_threshold,
                'selection_strategy': selection_strategy,
                'choice_records': choice_records,
                'choice_images': 'individual' if matched_info else 'initial_preview',
                'matched_initial_information': matched_info,
                'shared_image_max_pixels': 256*32*32 if matched_info else None,
                'neutral_policy_context': neutral_policy_context,
                'weak_question_filter':weak_filter,
                'early_stop':early, 'checkpoint_choice':True, 'choice_reference':'none',
                'ablation_flags': {'no_belief':False,'no_receipts':no_receipts}}
            if planner_advice is not None:config['planner_stop_advice'] = planner_advice
            (root/'protocol.json').write_text(json.dumps(config))
            model = SimpleNamespace(tokenizer=legacy.FixtureTokenizer())
            with patch('unified_agent.modality_agents_states.RoleClient', Client):
                result = run_case_sequential(root, source, task, model)
        return result, captured

    def test_stop_reuses_llm_choice_and_skips_next_predictor(self):
        result, calls = self.invoke()
        self.assertEqual(result['inspections'], 1)
        self.assertEqual(sum(role=='planner_choice' for role,_ in calls), 1)
        self.assertEqual(result['stop_reason'], 'planner_and_grounded_evidence')

    def test_weak_question_guard_prevents_vacuous_reader_call(self):
        unfiltered, unfiltered_calls = self.invoke(
            early='none', budget=1, weak_question=True)
        filtered, filtered_calls = self.invoke(
            early='none', budget=1, weak_question=True, weak_filter=True)
        self.assertEqual(unfiltered['inspections'], 1)
        self.assertEqual(filtered['inspections'], 0)
        self.assertEqual(filtered['stop_reason'], 'no_valid_predictions')
        self.assertFalse(any(role.startswith('sequential_reader')
                             for role,_ in filtered_calls))
        self.assertTrue(any(role.startswith('sequential_reader')
                            for role,_ in unfiltered_calls))

    def test_batched_interface_preserves_policy_result_and_full_mn(self):
        serial, a = self.invoke()
        batched, b = self.invoke(batching='joint')
        self.assertEqual(serial['choice'], batched['choice'])
        self.assertEqual(serial['beliefs'], batched['beliefs'])
        self.assertEqual(a, b)

    def test_evidence_stop_keeps_original_uri_only_choice_interface(self):
        result, calls = self.invoke(early='evidence_choice', planner_advice=False)
        self.assertEqual(set(result['planner_output']), {'uri'})
        self.assertEqual(result['stop_reason'], 'grounded_evidence_and_choice_agreement')
        self.assertEqual(result['inspections'], 1)

    def test_no_new_receipt_reuses_choice_after_zero_evsi_generation(self):
        result, calls = self.invoke(early='none', stronger_second=False)
        self.assertEqual(result['stop_reason'], 'no_positive_evsi')
        self.assertEqual(sum(role=='planner_choice' for role,_ in calls), 1)
        self.assertEqual(sum(role=='sequential_predictor' for role,_ in calls), 2)

    def test_full_control_has_two_rounds_and_same_first_context(self):
        stop, stop_calls = self.invoke()
        full, full_calls = self.invoke(early='none')
        self.assertEqual(full['inspections'], 2)
        self.assertEqual(stop_calls[0], full_calls[0])
        self.assertEqual(full['choice'], stop['choice'])

    def test_fixed_one_question_runs_two_rounds_and_keeps_exact_evsi(self):
        full, calls = self.invoke(early='none', question_limit=1)
        self.assertEqual(full['inspections'], 2)
        self.assertEqual(full['questions_per_modality'], 1)
        predictors = [p for role, p in calls if role == 'sequential_predictor']
        self.assertEqual(len(predictors), 2)
        self.assertTrue(all(p['QUESTION_GENERATION_LIMIT'] == 1 for p in predictors))
        self.assertTrue(all(a['selection']['diagnostics'][0]['observation_outcomes'] == 59049
                            for a in full['selection_attempts']))

    def test_no_receipts_preserves_history_ids_and_no_facts_round_two(self):
        full, calls = self.invoke(early='none', no_receipts=True)
        predictors = [p for role,p in calls if role=='sequential_predictor']
        self.assertTrue(predictors[1]['QUESTION_GENERATION_CONTEXT']['previous_question_ids'])
        self.assertEqual(predictors[1]['HISTORY'], [])
        self.assertNotIn('1990', predictors[1]['EVIDENCE'])

    def test_compact_reader_wire_keeps_full_receipt_and_belief_update(self):
        original, _ = self.invoke(early='none')
        compact, calls = self.invoke(early='none', compact_reader=True)
        self.assertEqual(original['choice'], compact['choice'])
        self.assertEqual(original['beliefs'], compact['beliefs'])
        self.assertEqual(original['rounds'], compact['rounds'])
        self.assertTrue(any(role.startswith('sequential_reader') for role,_ in calls))

    def test_compact_reader_falls_back_on_weak_support_receipt(self):
        result, calls = self.invoke(
            early='none', compact_reader=True, compact_fallback_threshold=1)
        self.assertEqual(result['inspections'], 2)
        self.assertTrue(any(role.endswith('_verbose_fallback') for role, _ in calls))
        self.assertTrue(all(r['reader_output']['valid'] for r in result['rounds']))

    def test_llm_selection_controls_and_no_mn_keeps_beliefs_uniform(self):
        selected, _ = self.invoke(
            early='none', selection_strategy='llm_selection')
        self.assertEqual(selected['selection_strategy'], 'llm_selection')
        with patch('run_partition_model_pilot.select_mn_question',
                   side_effect=AssertionError('No-M/N must not compute EVSI')), patch(
                   'run_partition_model_pilot.update_beliefs',
                   side_effect=AssertionError('No-M/N must not update likelihood beliefs')):
            no_mn, _ = self.invoke(
                early='none', selection_strategy='llm_selection_no_mn')
        self.assertEqual(no_mn['selection_strategy'], 'llm_selection_no_mn')
        self.assertTrue(all(abs(value - .1) < 1e-12
                            for value in no_mn['beliefs'].values()))
        self.assertTrue(all('candidate_predictions' not in p
                            for a in no_mn['selection_attempts'] for p in a['predictions']))
        self.assertTrue(all(a['selection']['diagnostics'] == []
                            for a in no_mn['selection_attempts']))

    def test_likelihood_pairs_preserve_exact_evsi_and_updates(self):
        old, _ = self.invoke(early='none')
        pairs, _ = self.invoke(early='none', encoding='pairs')
        self.assertEqual(old['beliefs'], pairs['beliefs'])
        self.assertEqual(old['choice'], pairs['choice'])
        self.assertEqual([a['selection'] for a in old['selection_attempts']],
                         [a['selection'] for a in pairs['selection_attempts']])

    def test_one_shot_uses_actual_full_originals_without_predictor_or_reader(self):
        result, calls = self.invoke(early='none', budget=0, choice_records='all_original',
                                   neutral_policy_context=True)
        self.assertEqual([role for role, _ in calls], ['planner_choice'])
        self.assertNotIn('SEQUENTIAL_POLICY', calls[0][1])
        self.assertFalse(result['labels_loaded'])
        self.assertEqual(result['choice_records'], 'all_original')
        self.assertTrue(result['full_original_audit']['SRC']['attribute']['evidence_refs'])

    def test_terminal_choice_does_not_see_ablation_name_when_neutralized(self):
        for strategy in ('adaptive_evsi', 'llm_selection_no_mn'):
            _, calls = self.invoke(early='none', selection_strategy=strategy,
                                   neutral_policy_context=True)
            terminal = [payload for role, payload in calls if role == 'planner_choice']
            self.assertTrue(terminal)
            self.assertTrue(all('SEQUENTIAL_POLICY' not in payload for payload in terminal))

    def test_no_mn_selector_sees_actual_visual_preview_without_expanding_choice_images(self):
        images = {}
        self.invoke(early='none', budget=1, selection_strategy='llm_selection_no_mn',
                    visual=True, capture_images=images)
        selector = images['question_selector'][0]
        self.assertEqual({label for label, _ in selector},
                         {h + '.image.preview' for h in ('SRC',) + LABELS})
        self.assertEqual(images['planner_choice'][0], [])

    def test_verbose_duplicate_refs_do_not_discard_otherwise_valid_observations(self):
        invalid, _ = self.invoke(early='none', budget=1, duplicate_refs=True)
        corrected, _ = self.invoke(early='none', budget=1, duplicate_refs=True, canonical_refs=True)
        self.assertFalse(invalid['rounds'][0]['reader_output']['source_available'])
        receipt = corrected['rounds'][0]['reader_output']
        self.assertTrue(receipt['source_available'])
        self.assertEqual(len(receipt['reference_deduplication']), 11)
        self.assertEqual(receipt['source_observation']['evidence_refs'],
                         [corrected['rounds'][0]['target_ref']])
        self.assertGreater(corrected['beliefs']['A'], .1)

    def test_reference_option_without_duplicates_keeps_receipt_and_update_identical(self):
        old, _ = self.invoke(early='none', budget=1)
        new, _ = self.invoke(early='none', budget=1, canonical_refs=True)
        self.assertEqual(old['rounds'], new['rounds'])
        self.assertEqual(old['beliefs'], new['beliefs'])

    def test_matched_information_has_same_initial_images_and_no_hidden_row_counts(self):
        images = {}
        _, calls = self.invoke(early='none', budget=1, visual=True,
                               matched_info=True, capture_images=images)
        visual_index = next(i for i, (_, p) in enumerate(
            [(r, p) for r, p in calls if r == 'sequential_predictor']) if p['MODALITY']=='visual')
        self.assertEqual(images['sequential_predictor'][visual_index], images['planner_choice'][0])
        for role, payload in calls:
            if role != 'sequential_predictor': continue
            context = payload['QUESTION_GENERATION_CONTEXT']
            self.assertNotIn('candidate_modality_counts', context)
            self.assertEqual(set(context['candidate_modality_available']), set(LABELS))
            self.assertTrue(all(type(v) is bool for v in context['candidate_modality_available'].values()))

    def test_shared_image_budget_is_identical_across_model_roles(self):
        from unified_agent.modality_agents_states import image_budget_kwargs
        model = SimpleNamespace(shared_image_max_pixels=256*32*32)
        expected = {'images_kwargs':{'min_pixels':128*32*32,'max_pixels':256*32*32}}
        for role in ('sequential_predictor', 'sequential_reader_visual', 'planner_choice', 'question_selector'):
            self.assertEqual(image_budget_kwargs(model, role), expected)
        self.assertEqual(image_budget_kwargs(model, has_images=False), {})

    def test_candidate_query_field_is_executable_without_dropping_mn_candidates(self):
        from sequential_policy import row_generation_schema
        for mode in ('rows','questions_only'):
            schema = row_generation_schema('relation', mode, 1, separate_candidate_query=True)
            item = schema['properties']['questions']['items']
            query = item['properties']['query']
            self.assertIn('candidate_focus', query['required'])
            if mode == 'rows':
                self.assertEqual(set(item['properties']['candidate_predictions']['properties']), set(LABELS))
            else:
                self.assertNotIn('candidate_predictions', item['properties'])
        visual = row_generation_schema('visual', 'rows', 1, separate_candidate_query=True)
        self.assertNotIn('candidate_focus', visual['properties']['questions']['items']['properties']['query']['properties'])

    def test_model_history_excludes_format_diagnostics_but_preserves_real_observations(self):
        from sequential_policy import observation_context
        original = {'question_id':'q','valid':True,'source_available':True,
                    'source_observation':{'status':'Support','signature':'actual fact',
                        'evidence_refs':['SRC.attribute.0']},
                    'candidate_observations':{},'reference_deduplication':['diagnostic'],
                    'error':'private parser traceback'}
        actual = observation_context(original)
        self.assertEqual(actual['source_observation'], original['source_observation'])
        self.assertNotIn('reference_deduplication', actual)
        self.assertNotIn('error', actual)
        self.assertIn('error', original)


if __name__ == '__main__': unittest.main()
