"""Source-first calls preserve actual observations and owner validation."""
from copy import deepcopy
import unittest

import jsonschema
from sequential_contracts import joint_reader_schema, normalize_joint_reader
from sequential_reader_execution import execute_isolated_reader, UNKNOWN


class FakeClient:
    def __init__(self, source=None, bad_owner=None):
        self.source = source
        self.bad_owner = bad_owner
        self.calls = []
        self.batches = []

    def __call__(self, role, payload, images, schema):
        self.calls.append((role, payload, images, schema))
        task = payload['TASK']
        if task['execution_phase'] == 'source_fact':
            result = {'question_id': task['question_id'], 'source_observation': deepcopy(
                self.source if self.source is not None else {'status': 'Support',
                    'signature': 'actual source fact',
                    'evidence_refs': [payload['RECORDS']['SRC'][0]['id']]})}
        else:
            h = task['candidates'][0]['handle']
            if h == self.bad_owner:
                return ValueError('Recorded schema failure')
            result = {'question_id': task['question_id'], 'candidate_observations': {
                h: {'status': 'Support', 'signature': 'birth year 1950',
                    'evidence_refs': [payload['RECORDS'][h][0]['id']]}}}
        jsonschema.validate(result, schema)
        return result

    def batch(self, requests):
        self.batches.append(len(requests))
        return [self(*r) for r in requests]


class ReaderExecutionTest(unittest.TestCase):
    def setUp(self):
        self.question = {'question_id': 'attribute.r1.1', 'modality': 'attribute',
                         'target_ref': 'SRC.attribute.0', 'question': 'Compare birth year.'}
        self.records = {h: [{'id': h+'.attribute.0', 'text': 'birth year 1950'}]
                        for h in ['SRC']+list('ABCDEFGHIJ')}
        self.payload = {'TASK': {'question_id': self.question['question_id'],
            'modality': 'attribute', 'verification_question': self.question['question'],
            'source': {'handle': 'SRC', 'name': ['Source']},
            'candidates': [{'handle': h, 'name': [h]} for h in 'ABCDEFGHIJ']},
            'RECORDS': self.records, 'READER_ROUTE': 'sequential_reader_attribute'}
        self.images = [(h+'.image.full', h+'.png') for h in ['SRC']+list('ABCDEFGHIJ')]

    def run_reader(self, client, **options):
        return execute_isolated_reader(client, 'sequential_reader_attribute', self.payload,
            self.images, joint_reader_schema(self.question, self.records), self.question, **options)

    def test_complete_aj_actual_observations_same_role_and_isolated_owners(self):
        c = FakeClient()
        result, invalid = self.run_reader(c)
        self.assertEqual(invalid, [])
        self.assertEqual(set(result['candidate_observations']), set('ABCDEFGHIJ'))
        self.assertEqual(len(c.calls), 11)
        self.assertEqual(c.batches, [2]*5)
        for role, payload, images, _ in c.calls:
            self.assertEqual(role, 'sequential_reader_attribute')
            phase = payload['TASK']['execution_phase']
            owners = set(payload['RECORDS'])
            self.assertEqual(len(owners), 1 if phase == 'source_fact' else 2)
            self.assertEqual({label.split('.')[0] for label, _ in images}, owners)
            if phase == 'candidate_comparison':
                self.assertEqual(payload['TASK']['source_observation'], result['source_observation'])
                self.assertEqual(len(payload['TASK']['candidates']), 1)
        normalized = normalize_joint_reader(result, self.question, self.records)
        self.assertTrue(normalized['source_available'])
        self.assertEqual(normalized['invalid_handles'], [])

    def test_source_unavailable_does_not_invent_candidate_observations(self):
        c = FakeClient(source=UNKNOWN)
        result, invalid = self.run_reader(c)
        self.assertEqual(len(c.calls), 1)
        self.assertEqual(invalid, [])
        self.assertTrue(all(x == UNKNOWN for x in result['candidate_observations'].values()))
        self.assertFalse(normalize_joint_reader(result, self.question, self.records)['source_available'])

    def test_absent_owner_is_unknown_without_a_model_call(self):
        self.records['C'] = []
        c = FakeClient()
        result, invalid = self.run_reader(c)
        self.assertEqual(len(c.calls), 10)
        self.assertEqual(result['candidate_observations']['C'], UNKNOWN)
        self.assertNotIn('C', invalid)

    def test_schema_failure_is_excluded_not_genuine_unknown(self):
        result, invalid = self.run_reader(FakeClient(bad_owner='B'))
        self.assertEqual(invalid, ['B'])
        self.assertEqual(result['candidate_observations']['B'], UNKNOWN)
        self.assertEqual(result['candidate_observations']['A']['status'], 'Support')

    def test_source_duplicate_refs_use_existing_opt_in_canonicalizer(self):
        c = FakeClient(source={'status': 'Support', 'signature': 'birth year 1950',
                              'evidence_refs': ['SRC.attribute.0', 'SRC.attribute.0']})
        # Joint schema can require unique refs; use the existing reference-set
        # schema for the canonicalization test, matching actual production.
        from sequential_contracts import reference_set_reader_schema
        result, invalid = execute_isolated_reader(c, 'sequential_reader_attribute',
            self.payload, self.images, reference_set_reader_schema(self.question, self.records),
            self.question, canonicalize_refs=True)
        self.assertEqual(len(c.calls), 11)
        self.assertEqual(invalid, [])
        self.assertEqual(result['source_observation']['evidence_refs'], ['SRC.attribute.0']*2)

    def test_wrong_owner_refs_still_fail_original_normalizer(self):
        result, _ = self.run_reader(FakeClient())
        result['candidate_observations']['A']['evidence_refs'] = ['B.attribute.0']
        normalized = normalize_joint_reader(result, self.question, self.records)
        self.assertIn('A', normalized['invalid_handles'])
        self.assertEqual(normalized['candidate_observations']['A'], UNKNOWN)

    def test_visual_uses_real_visual_route_and_only_corresponding_image_handles(self):
        self.question.update(modality='visual', target_ref='SRC.image.full')
        self.payload['TASK']['modality'] = 'visual'
        self.payload['READER_ROUTE'] = 'sequential_reader_visual'
        self.records = {h: [{'id': h+'.image.full'}] for h in ['SRC']+list('ABCDEFGHIJ')}
        self.payload['RECORDS'] = self.records
        c = FakeClient()
        result, invalid = execute_isolated_reader(c, 'sequential_reader_visual', self.payload,
            self.images, joint_reader_schema(self.question, self.records), self.question)
        self.assertTrue(normalize_joint_reader(result, self.question, self.records)['source_available'])
        self.assertEqual(invalid, [])
        for role, payload, images, _ in c.calls:
            self.assertEqual(role, 'sequential_reader_visual')
            self.assertEqual({x.split('.')[0] for x, _ in images}, set(payload['RECORDS']))


if __name__ == '__main__':
    unittest.main()
