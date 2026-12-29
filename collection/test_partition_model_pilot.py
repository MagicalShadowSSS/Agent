"""Exercise real evidence adapters and terminal Choice without a GPU."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from run_partition_model_pilot import METHOD, run_case
from partition_model_adapter import HANDLES


class ModelPilotTest(unittest.TestCase):
    def make_source(self, parent):
        root, source = parent / 'pilot', parent / 'source'
        task = {'cohort': 'cohort', 'dataset': 'test', 'key': '0001'}
        rank = ['uri:' + h for h in 'ABCDEFGHIJ']
        row = {'source': 'uri:SRC',
               'record': {'name': ['source'], 'attribute': ['occupation: director'], 'relation': []},
               'candidates': [
                   {'uri': uri, 'record': {'name': [uri],
                    'attribute': ['occupation: ' + ('director' if i < 5 else 'producer')],
                    'relation': []}} for i, uri in enumerate(rank)],
               'baseline': {'rank': rank}}
        preview = {'random': {h: {'name': [h],
                                  'attributes': [{'id': h + '.attribute.0',
                                                  'predicate': 'occupation',
                                                  'value': 'director'}],
                                  'relations': [], 'images': []} for h in HANDLES},
                   'images': []}
        question = {'question_id': 'Q001', 'modality': 'attribute',
                    'target_ref': 'SRC.attribute.0', 'question': 'Verify occupation.',
                    'last_result': 'FUTURE_RECEIPT_MUST_NOT_LEAK',
                    'status': 'answered', 'coverage': 1,
                    'shared_fraction': .5, 'discrimination_score': .5}
        files = {
            source / 'inputs/cohort/0001.json': row,
            source / 'previews/cohort/0001.json': preview,
            source / 'priors/cohort/0001.json': {uri: {} for uri in rank},
            source / 'image_indices/cohort.json': {},
            source / 'runs/cohort/0001' / METHOD / 'decision.json': {
                'global_question_pool': [question], 'uri': 'FUTURE_CHOICE_MUST_NOT_LEAK'},
            source / 'runs/cohort/0001/no_acquisition/decision.json': {
                'uri': 'uri:A', 'calls': []},
        }
        for path, value in files.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(value))
        for name in ('partition_predictor', 'planner_choice', 'attribute_scope_grounded',
                     'relation_scope_grounded', 'visual_scope_grounded'):
            path = root / 'prompts' / (name + '.system.txt')
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('Test prompt.')
        return root, source, task

    def test_prepare_question_limit_and_prompt(self):
        from run_partition_model_pilot import main
        with tempfile.TemporaryDirectory() as tmp:
            fixture, source, task = self.make_source(Path(tmp))
            (fixture / 'prompts').rename(source / 'prompts')
            (source / 'runtime_model.json').write_text('{}')
            (source / 'tasks.json').write_text(json.dumps([task]))
            for n, options, wording in [
                (3, [], 'up to 3'),
                (4, ['--questions-per-modality', '4', '--predictor-encoding', 'rows',
                     '--sequential-context', 'compact_clean', '--candidate-conditioned-predictor',
                     '--matched-initial-information', '--known-absence-constraint'], 'up to 4'),
                (1, ['--questions-per-modality', '1', '--strict-question-quota'], 'exactly 1'),
            ]:
                root = Path(tmp) / str(n)
                argv = ['pilot', 'prepare', '--policy-mode', 'sequential_evsi', '--budget', '1',
                        '--source', str(source), '--root', str(root), '--n', '1', *options]
                with patch('sys.argv', argv):
                    main()
                config = json.loads((root / 'protocol.json').read_text())
                self.assertEqual(config['questions_per_modality'], n)
                self.assertEqual(config['budget'], 1)
                prompt = (root / 'prompts/sequential_predictor.system.txt').read_text()
                self.assertIn('Generate ' + wording, prompt)
                self.assertNotIn('{QUOTA}', prompt)

    def invoke(self, positive, reader_valid=True, predictor_fail=False):
        captured = []

        class Tokenizer:
            def encode(self, text, add_special_tokens=False):
                return list(text)

        class Client:
            def __init__(self, model, prompts, folder, validator):
                self.calls = []

            def __call__(self, role, payload, images, schema):
                captured.append((role, payload))
                self.calls.append({'role': role, 'seconds': 0})
                if role == 'partition_predictor':
                    if predictor_fail:
                        raise ValueError('mock batch failure')
                    return {qid: {
                        h: {
                            'availability': ('observable' if positive else 'predictor_abstain'),
                            'signature': ('occupation=director' if h in
                                          ('SRC', 'A', 'B', 'C', 'D', 'E') else 'occupation=producer')
                            if positive else None,
                            'basis_ref': h + '.attribute.0' if positive else '',
                        } for h in HANDLES} for qid in schema['properties']}
                if role == 'planner_choice':
                    return {'uri': 'uri:A'}
                if not reader_valid:
                    return {'question_id': 'Q001',
                            'source_observation': {
                                'status': 'observable', 'signature': 'occupation=director',
                                'evidence_refs': []}}
                return {'question_id': 'Q001',
                        'source_observation': {
                            'status': 'observable',
                            'signature': 'occupation=director',
                            'evidence_refs': ['SRC.attribute.0']}}

        with tempfile.TemporaryDirectory() as tmp:
            root, source, task = self.make_source(Path(tmp))
            # No labels directory is created: inference must not attempt to read it.
            with patch('unified_agent.modality_agents_states.RoleClient', Client):
                result = run_case(root, source, task,
                                  SimpleNamespace(tokenizer=Tokenizer()))
            probe = (root / 'runs/cohort/0001/reader_probe.json').exists()
        return result, captured, probe

    def test_no_positive_score_stops_and_keeps_reader_probe_separate(self):
        result, captured, probe = self.invoke(False)
        self.assertEqual(result['inspections'], 0)
        self.assertEqual(result['stop_reason'], 'no_positive_candidate_partition')
        self.assertEqual([c['role'] for c in result['policy_calls']],
                         ['partition_predictor'])
        self.assertEqual(result['fallback'],
                         'frozen_same_input_no_acquisition_choice')
        self.assertTrue(probe)
        predictor_payload = next(p for role, p in captured if role == 'partition_predictor')
        self.assertEqual(predictor_payload['MODALITY'], 'attribute')
        self.assertIn('SRC.attribute.0', predictor_payload['EVIDENCE'])
        self.assertNotIn('SRC.relation.0', predictor_payload['EVIDENCE'])
        self.assertNotIn('SRC.image.preview', predictor_payload['EVIDENCE'])
        self.assertNotIn('SRC.name', predictor_payload['EVIDENCE'])
        initial = json.dumps(predictor_payload)
        self.assertNotIn('FUTURE_RECEIPT', initial)
        self.assertNotIn('FUTURE_CHOICE', initial)
        self.assertNotIn('discrimination_score', initial)

    def test_selected_question_uses_all_candidates_and_last_receipt_in_choice(self):
        result, captured, probe = self.invoke(True)
        self.assertEqual(result['inspections'], 1)
        self.assertFalse(probe)
        reader = next(p for role, p in captured if role == 'attribute_scope_grounded')
        self.assertEqual(set(reader['RECORDS']), set(HANDLES))
        self.assertTrue(reader['RECORDS']['SRC'])
        self.assertTrue(all(not reader['RECORDS'][handle] for handle in 'ABCDEFGHIJ'))
        choice = next(p for role, p in captured if role == 'planner_choice')
        self.assertEqual(len(choice['RECEIPTS']), 1)
        self.assertEqual(choice['RECEIPTS'][0]['result']['source_observation']['status'],
                         'observable')
        self.assertFalse(result['labels_loaded'])

    def test_invalid_source_receipt_is_logged_and_skipped_without_case_failure(self):
        result, captured, _ = self.invoke(True, reader_valid=False)
        self.assertEqual(result['inspections'], 1)
        receipt = result['rounds'][0]['reader_output']
        self.assertFalse(receipt['valid'])
        self.assertEqual(receipt['status'], 'invalid_receipt')
        choice = next(p for role, p in captured if role == 'planner_choice')
        self.assertEqual(choice['RECEIPTS'], [])

    def test_batch_failure_is_separate_from_question_level_invalid_prediction(self):
        result, _, _ = self.invoke(False, predictor_fail=True)
        attempt = result['selection_attempts'][0]
        self.assertEqual(len(attempt['batch_failures']), 1)
        self.assertEqual(attempt['batch_failures'][0]['question_ids'], ['Q001'])
        self.assertEqual(sum(item['failure_scope'] == 'question'
                             for item in attempt['invalid_predictions']), 0)
        self.assertEqual(sum(item['failure_scope'] == 'batch'
                             for item in attempt['invalid_predictions']), 1)
        self.assertEqual(attempt['questions_evaluated'],
                         len(attempt['selection']['diagnostics']))
        self.assertEqual(attempt['selection']['diagnostics'][0]['reason'],
                         'predictor_batch_failure')
        self.assertEqual(result['stop_reason'], 'no_positive_candidate_partition')


if __name__ == '__main__':
    unittest.main()
