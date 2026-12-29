"""Check probability conservation and the sequential inference boundary."""
from copy import deepcopy
from itertools import product
import json
import os
from math import prod
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evsi import evsi, observation_likelihood, select_mn_question, update_beliefs, validate_mn
from hypothesis_partition import LABELS
from partition_model_adapter import (HANDLES, acquire_joint_question,
                                      generated_source_query_available)
from partition_v2_contracts import build_predictor_payload
from run_partition_model_pilot import METHOD, expand_sequential_preview, run_case_sequential
from run_partition_model_pilot import choose_question_for_strategy
from sequential_contracts import (
    PROBABILITY_TRIPLES, decode_mn_predictions, decode_mn_question_generation,
    normalize_joint_reader, joint_reader_schema,
    compact_joint_reader_schema, expand_compact_joint_reader,
)
import test_partition_model_pilot as legacy_pilot


class FixtureTokenizer:
    def encode(self, text, add_special_tokens=False):
        return list(text)

    def decode(self, tokens, skip_special_tokens=True):
        return ''.join(tokens)


def prediction(labels=LABELS, m=(.8, .1, .1), n=(.1, .8, .1), qid="Q001"):
    return {"question_id": qid, "candidate_predictions": {
        h: {"M": list(m), "N": list(n)} for h in labels}}


class ProbabilityTest(unittest.TestCase):
    def test_known_missing_observation_is_identity_neutral_and_full_evsi_is_kept(self):
        prior = {h:.1 for h in LABELS}
        old = prediction()
        old['candidate_predictions']['B'] = {'M':[.1,.1,.8],'N':[.1,.1,.8]}
        fixed = deepcopy(old)
        fixed['candidate_predictions']['B'] = {'M':[0.,0.,1.],'N':[0.,0.,1.]}
        a = select_mn_question([old],prior,LABELS,3)
        b = select_mn_question([fixed],prior,LABELS,3)
        self.assertAlmostEqual(a['diagnostics'][0]['evsi'],b['diagnostics'][0]['evsi'],places=12)
        self.assertEqual(b['diagnostics'][0]['observation_outcomes'],59049)
        observed = {h:2 for h in LABELS}
        observed['A'] = 0
        before = update_beliefs(old,prior,LABELS,observed)['beliefs']
        after = update_beliefs(fixed,prior,LABELS,observed)['beliefs']
        for h in LABELS:
            self.assertAlmostEqual(before[h],after[h],places=12)
        only_missing = update_beliefs(fixed,prior,LABELS,observed,observed_labels=['B'])['beliefs']
        for h in LABELS:
            self.assertAlmostEqual(only_missing[h],prior[h],places=12)

    def test_missing_reader_modalities_only_allow_unknown_without_changing_other_owners(self):
        import jsonschema
        from sequential_contracts import missing_modality_reader_schema
        q = {'question_id':'q','modality':'attribute','target_ref':'SRC.attribute.0'}
        records = {h:[{'id':h+'.attribute.0'}] for h in HANDLES}
        records['B'] = []
        old = joint_reader_schema(q,records)
        schema = missing_modality_reader_schema(old,records)
        old_a = old['properties']['candidate_observations']['properties']['A']
        self.assertEqual(schema['properties']['candidate_observations']['properties']['A'],old_a)
        raw = {'question_id':'q','source_observation':{
            'status':'Support','signature':'1980','evidence_refs':['SRC.attribute.0']},
            'candidate_observations':{h:{'status':'Unknown','signature':None,'evidence_refs':[]} for h in LABELS}}
        jsonschema.validate(raw,schema)
        bad = deepcopy(raw)
        bad['candidate_observations']['B'] = {'status':'Support','signature':'invented','evidence_refs':['SRC.attribute.0']}
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate(bad,schema)
        compact = missing_modality_reader_schema(compact_joint_reader_schema(q,records),records)
        self.assertEqual(compact['properties']['o']['properties']['B']['properties']['s']['enum'],['Unknown'])

    def test_receipt_originals_include_only_valid_cited_acquired_rows(self):
        from sequential_contracts import cited_original_records
        records = {h:[{'id':h+'.attribute.0','predicate':'birthYear','value':'1980'},
                      {'id':h+'.attribute.1','predicate':'unread_other_fact','value':'SECRET'}]
                   for h in HANDLES}
        output = {'valid':True, 'source_available':True, 'invalid_handles':['C'],
            'source_observation':{'status':'Support','signature':'1980',
                                  'evidence_refs':['SRC.attribute.0']},
            'candidate_observations':{h:{'status':'Unknown','signature':None,'evidence_refs':[]}
                                      for h in LABELS}}
        output['candidate_observations']['A'] = {'status':'Support','signature':'1980',
            'evidence_refs':['A.attribute.0','B.attribute.1']}
        output['candidate_observations']['C'] = {'status':'Conflict','signature':'1990',
            'evidence_refs':['C.attribute.0']}
        rows = cited_original_records(output, records)
        self.assertEqual(set(rows), {'SRC','A'})
        self.assertEqual(rows['A'], [records['A'][0]])
        self.assertNotIn('SECRET', json.dumps(rows))
        rows['A'][0]['value'] = 'changed'
        self.assertEqual(records['A'][0]['value'], '1980')
        self.assertEqual(cited_original_records({**output,'source_available':False}, records), {})
        self.assertEqual(cited_original_records({**output,'valid':False}, records), {})

    def test_fact_first_reader_retains_all_semantic_checks(self):
        import jsonschema
        from sequential_contracts import fact_first_reader_schema, reference_set_reader_schema
        q = {'question_id':'q', 'modality':'relation', 'target_ref':'SRC.relation.0'}
        records = {h:[{'id':h+'.relation.0'}] for h in HANDLES}
        before = reference_set_reader_schema(q, records)
        schema = fact_first_reader_schema(before)
        entries = [schema['properties']['source_observation']]
        entries += list(schema['properties']['candidate_observations']['properties'].values())
        self.assertEqual(list(before['properties']['source_observation']['properties']),
                         ['status', 'signature', 'evidence_refs'])
        for entry in entries:
            self.assertEqual(list(entry['properties']), ['signature', 'evidence_refs', 'status'])
            self.assertEqual(entry['properties']['status']['enum'],
                             ['Support', 'Conflict', 'Unknown'])
        result = {'question_id':'q', 'source_observation':{
            'signature':'X --mother--> SRC', 'evidence_refs':['SRC.relation.0'], 'status':'Support'},
            'candidate_observations':{h:{'signature':None, 'evidence_refs':[], 'status':'Unknown'}
                                      for h in LABELS}}
        result['candidate_observations']['A'] = {
            'signature':'X --mother--> A', 'evidence_refs':['A.relation.0'], 'status':'Support'}
        jsonschema.validate(result, schema)
        jsonschema.validate(result, before)
        normalized = normalize_joint_reader(result, q, records)
        self.assertTrue(normalized['source_available'])
        self.assertEqual(normalized['candidate_observations']['A'],
                         result['candidate_observations']['A'])
        self.assertEqual(normalized['candidate_observations']['J']['status'], 'Unknown')
        wrong = deepcopy(result)
        wrong['candidate_observations']['A']['evidence_refs'] = ['B.relation.0']
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate(wrong, schema)
        self.assertIn('A', normalize_joint_reader(wrong, q, records)['invalid_handles'])
        wrong_source = deepcopy(result)
        wrong_source['source_observation']['evidence_refs'] = ['SRC.relation.999']
        self.assertFalse(normalize_joint_reader(wrong_source, q, records)['source_available'])

    def test_verbose_reference_set_normalization_preserves_facts_and_owner_checks(self):
        import jsonschema
        from sequential_contracts import reference_set_reader_schema, canonicalize_joint_reader_refs
        q = {'question_id':'q', 'modality':'attribute', 'target_ref':'SRC.attribute.0'}
        records = {h:[{'id':h+'.attribute.0'}] for h in HANDLES}
        raw = {'question_id':'q',
               'source_observation':{'status':'Support','signature':'1980',
                                     'evidence_refs':['SRC.attribute.0']*3},
               'candidate_observations':{h:{'status':'Support' if h=='A' else 'Conflict',
                   'signature':'1980' if h=='A' else '1990',
                   'evidence_refs':[h+'.attribute.0']*3} for h in LABELS}}
        before = deepcopy(raw)
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate(raw, joint_reader_schema(q, records))
        jsonschema.validate(raw, reference_set_reader_schema(q, records))
        canonical, audit = canonicalize_joint_reader_refs(raw)
        self.assertEqual(raw, before)
        self.assertEqual(len(audit), 11)
        normalized = normalize_joint_reader(canonical, q, records)
        self.assertTrue(normalized['source_available'])
        self.assertEqual(normalized['invalid_handles'], [])
        for h in LABELS:
            self.assertEqual(canonical['candidate_observations'][h]['status'], raw['candidate_observations'][h]['status'])
            self.assertEqual(canonical['candidate_observations'][h]['signature'], raw['candidate_observations'][h]['signature'])
        wrong_owner = deepcopy(raw)
        wrong_owner['candidate_observations']['A']['evidence_refs'] = ['B.attribute.0']*3
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate(wrong_owner, reference_set_reader_schema(q, records))
        source_only = deepcopy(raw)
        source_only['candidate_observations']['A']['evidence_refs'] = ['SRC.attribute.0']*3
        canonical, _ = canonicalize_joint_reader_refs(source_only)
        normalized = normalize_joint_reader(canonical, q, records)
        self.assertIn('A', normalized['invalid_handles'])
        self.assertEqual(normalized['candidate_observations']['A']['status'], 'Unknown')
        self.assertTrue(normalized['source_available'])

    def test_compact_reader_wire_preserves_owner_and_status_contract(self):
        import jsonschema
        q = {'question_id': 'Q001', 'modality': 'attribute',
             'target_ref': 'SRC.attribute.0'}
        records = {h: [{'id': h + '.attribute.0'}] for h in HANDLES}
        wire = {'q': 'Q001', 'o': {h: {'s': 'Unknown', 'v': None, 'r': []}
                                 for h in HANDLES}}
        wire['o']['SRC'] = {'s': 'Support', 'v': 'source fact',
                            'r': ['SRC.attribute.0']}
        wire['o']['A'] = {'s': 'Support', 'v': 'matching fact',
                          'r': ['A.attribute.0']}
        wire['o']['B'] = {'s': 'Conflict', 'v': 'incompatible fact',
                          'r': ['B.attribute.0']}
        schema = compact_joint_reader_schema(q, records)
        jsonschema.validate(wire, schema)
        normalized = normalize_joint_reader(
            expand_compact_joint_reader(wire), q, records)
        self.assertTrue(normalized['source_available'])
        self.assertEqual(normalized['candidate_observations']['A']['status'], 'Support')
        self.assertEqual(normalized['candidate_observations']['B']['status'], 'Conflict')
        self.assertEqual(normalized['candidate_observations']['C']['status'], 'Unknown')
        invalid = deepcopy(wire)
        invalid['o']['B']['r'] = ['A.attribute.0']
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate(invalid, schema)

    def test_selection_controls_keep_generated_pool_but_change_only_choice_rule(self):
        predictions = [
            {"question_id": "attribute.1", "modality": "attribute"},
            {"question_id": "relation.1", "modality": "relation"},
            {"question_id": "visual.1", "modality": "visual"},
        ]
        selection = {"selected_question_id": "visual.1"}
        self.assertEqual(choose_question_for_strategy(
            selection, predictions, "adaptive_evsi", "cohort/0001", 0)[0], "visual.1")
        self.assertEqual(choose_question_for_strategy(
            selection, predictions, "fixed_order", "cohort/0001", 0)[0], "attribute.1")
        first = choose_question_for_strategy(
            selection, predictions, "random", "cohort/0001", 0)[0]
        second = choose_question_for_strategy(
            selection, predictions, "random", "cohort/0001", 0)[0]
        self.assertEqual(first, second)

    def test_random_control_seeds_are_reproducible_and_not_the_same_policy(self):
        predictions = [{'question_id': str(i), 'modality': 'attribute'} for i in range(6)]
        paths = []
        for seed in (0, 1, 2):
            a = [choose_question_for_strategy({}, predictions, 'random',
                     'cohort/' + str(case), 0, random_seed=seed)[0] for case in range(20)]
            b = [choose_question_for_strategy({}, predictions, 'random',
                     'cohort/' + str(case), 0, random_seed=seed)[0] for case in range(20)]
            self.assertEqual(a, b)
            paths.append(a)
        self.assertEqual(len({tuple(path) for path in paths}), 3)

    def test_full_record_control_keeps_records_outside_preview_and_does_not_mutate_it(self):
        from run_partition_model_pilot import original_choice_records, original_choice_blocks
        rows = { (h, m): SimpleNamespace(rows=[{'id': h + '.' + m + '.' + str(i),
                 'predicate': 'p', 'value': str(i), 'raw': 'raw-' + str(i)} for i in range(9)])
                 for h in HANDLES for m in ('attribute', 'relation')}
        evidence = SimpleNamespace(names={h: [] if h == 'SRC' else [h] for h in HANDLES},
            indices=rows, public=lambda r: {k: v for k, v in r.items() if k != 'raw'})
        preview = {h: {'name': ['old'], 'attributes': [], 'relations': [],
                       'images': [{'id': h + '.image.preview'}]} for h in HANDLES}
        before = deepcopy(preview)
        actual, audit = original_choice_records(evidence, preview)
        self.assertEqual(preview, before)
        self.assertEqual(actual['SRC']['name'], [])
        self.assertEqual(len(actual['A']['attributes']), 9)
        self.assertEqual(actual['A']['attributes'][-1]['id'], 'A.attribute.8')
        self.assertEqual(actual['A']['attributes'][-1]['text'], 'raw-8')
        self.assertEqual(actual['A']['images'], before['A']['images'])
        self.assertEqual(audit['J']['relation']['supplied_rows'], 9)
        self.assertFalse(audit['J']['relation']['truncated'])
        text = original_choice_blocks(actual, {h: {'uri': 'uri:' + h} for h in HANDLES})
        for h in HANDLES:
            for m in ('attribute', 'relation'):
                for row in rows[h, m].rows:
                    self.assertIn('[' + row['id'] + '] ' + row['raw'], text)

    def test_modality_question_generation_accepts_two_structured_questions(self):
        from sequential_contracts import mn_question_generation_schema
        questions = ["Q001", "Q002"]
        item = lambda q: {
            "question_id": q, "modality": "visual",
            "question": "Compare the visible title.",
            "priority_candidates": ["A", "B"],
            "m_n_basis": "The title is directly visible in the supplied images.",
            "query": {"kind": "visual_feature",
                       "focus": "visible title " + q},
            "observability": "Text is visible in the supplied images.",
            "candidate_predictions": {
                h: {"O": "D", "M": ("80,10,10" if h < "F" else "70,10,20"),
                    "N": ("10,80,10" if h < "F" else "15,65,20")}
                for h in LABELS},
        }
        decoded = decode_mn_question_generation(
            {"questions": [item(q) for q in questions]}, "visual",
            id_prefix="visual.r1")
        self.assertEqual(decoded["valid_count"], 2)
        self.assertEqual(mn_question_generation_schema("visual")["properties"]["questions"]["maxItems"], 3)
        self.assertEqual(mn_question_generation_schema("visual", 2)["properties"]["questions"]["maxItems"], 2)

    def test_near_deterministic_n_cannot_omit_unknown(self):
        from sequential_contracts import decode_mn_question_generation
        item = {
            "question_id": "Qbad", "modality": "visual",
            "question": "Compare a cue that is not visible.",
            "priority_candidates": ["A"],
            "m_n_basis": "The cue is not visibly comparable.",
            "query": {"kind": "visual_feature", "focus": "unavailable cue"},
            "observability": "not visible", "candidate_predictions": {
                h: {"O": "N", "M": "5,5,90",
                    "N": ("95,5,0" if h == "A" else "90,5,5")}
                for h in LABELS}}
        decoded = decode_mn_question_generation({"questions": [item]}, "visual")
        self.assertEqual(decoded["valid_count"], 0)
        self.assertIn("zero N Unknown", decoded["invalid"][0]["reason"])

    def test_compact_candidate_contract_contains_o_m_n(self):
        from sequential_contracts import mn_question_generation_schema
        schema = mn_question_generation_schema("attribute")
        candidate = schema["properties"]["questions"]["items"]["properties"]["candidate_predictions"]["properties"]["A"]
        self.assertEqual(set(candidate["properties"]), {"O", "M", "N"})
        self.assertEqual(set(candidate["required"]), {"O", "M", "N"})

    def test_direct_observability_preserves_original_n_unknown_guard(self):
        item = {
            "question_id": "Qdirect", "modality": "visual",
            "question": "Compare a directly visible cue.",
            "priority_candidates": ["A"],
            "m_n_basis": "A visible logo is directly comparable.",
            "query": {"kind": "visual_feature", "focus": "visible logo"},
            "observability": "A logo is visible in the images.",
            "candidate_predictions": {
                h: {"O": "D", "M": "80,10,10",
                    "N": ("95,5,0" if h == "A" else "90,5,5")}
                for h in LABELS}}
        decoded = decode_mn_question_generation({"questions": [item]}, "visual")
        self.assertEqual(decoded["valid_count"], 1)

    def test_modality_question_generation_rejects_wrong_target_and_duplicate(self):
        from sequential_contracts import decode_mn_question_generation
        base = {"question_id": "Q001", "modality": "relation",
                "question": "new", "query": {
                    "kind": "relation_predicate_direction_neighbor", "focus": "artist",
                    "direction": "outgoing", "neighbor": "person"},
                "priority_candidates": ["A", "B"], "m_n_basis": "The relation is visible in the supplied records.",
                "observability": "visible", "candidate_predictions": {
                    h: {"O": "D", "M": ("80,10,10" if h < "F" else "70,10,20"),
                        "N": ("10,80,10" if h < "F" else "15,65,20")}
                    for h in LABELS}}
        decoded = decode_mn_question_generation({"questions": [base, base]}, "relation")
        self.assertEqual(decoded["valid_count"], 1)
        self.assertIn("duplicate_question_id", [x["reason"] for x in decoded["invalid"]])

    def test_relation_same_predicate_different_direction_is_not_duplicate(self):
        from sequential_contracts import generated_query_key
        first = {"kind": "relation_predicate_direction_neighbor", "focus": "parent",
                 "direction": "incoming", "neighbor": "Alice"}
        second = dict(first, direction="outgoing")
        third = dict(first, neighbor="Bob")
        self.assertNotEqual(generated_query_key("relation", first), generated_query_key("relation", second))
        self.assertNotEqual(generated_query_key("relation", first), generated_query_key("relation", third))
        base = {"question_id": "first", "modality": "relation", "question": "Check relation",
                "query": first, "priority_candidates": ["A", "B"],
                "m_n_basis": "The relation is visible in the supplied records.",
                "observability": "visible", "candidate_predictions": {
                    h: {"O": "D", "M": ("80,10,10" if h < "F" else "70,10,20"),
                        "N": ("10,80,10" if h < "F" else "15,65,20")}
                    for h in LABELS}}
        other = dict(base, question_id="second", query=second)
        self.assertEqual(decode_mn_question_generation({"questions": [base, other]}, "relation")["valid_count"], 2)
    def test_exact_enumeration_agrees_with_independent_scalar_formula(self):
        labels = ("A", "B", "C")
        model = prediction(labels)
        model["candidate_predictions"]["B"] = {"M": [.4, .3, .3], "N": [.2, .4, .4]}
        prior = {"A": .5, "B": .3, "C": .2}
        total = 0.0
        masses = {h: 0.0 for h in labels}
        for outcome in product(range(3), repeat=3):
            likelihoods = {h: prod(model["candidate_predictions"][j][
                "M" if j == h else "N"][outcome[k]] for k, j in enumerate(labels))
                for h in labels}
            total += max(prior[h] * likelihoods[h] for h in labels)
            for h in labels:
                masses[h] += likelihoods[h]
        measured = evsi(model, prior, labels)
        self.assertAlmostEqual(measured["evsi"], total - max(prior.values()), places=12)
        self.assertTrue(all(abs(value - 1) < 1e-12 for value in masses.values()))

    def test_ten_candidate_uninformative_model_has_zero_gain_and_no_selection(self):
        model = prediction(m=(0, 0, 1), n=(0, 0, 1))
        prior = {h: .1 for h in LABELS}
        result = evsi(model, prior, LABELS)
        self.assertEqual(result["observation_outcomes"], 59049)
        self.assertEqual(result["evsi"], 0)
        self.assertAlmostEqual(result["likelihood_mass_min"], 1, places=10)
        self.assertIsNone(select_mn_question([model], prior, LABELS)["selected_question_id"])

    def test_small_joint_likelihoods_keep_their_relative_evidence(self):
        model = prediction(m=(.1, .2, .7), n=(.01, .29, .7))
        observation = {h: 0 if h == "A" else 1 for h in LABELS}
        likelihoods = observation_likelihood(model, LABELS, observation)
        expected_a = .1 * .29 ** 9
        expected_b = .01 * .2 * .29 ** 8
        self.assertLess(expected_a, 1e-5)
        self.assertAlmostEqual(likelihoods["A"] / likelihoods["B"], expected_a / expected_b)
        prior = {h: .1 for h in LABELS}
        result = update_beliefs(model, prior, LABELS, observation)
        self.assertAlmostEqual(result["beliefs"]["A"], expected_a / (expected_a + 9 * expected_b))
        self.assertAlmostEqual(sum(result["beliefs"].values()), 1)

    def test_invalid_distributions_cannot_silently_become_uniform(self):
        for branch in ([0, 0, 0], [.8, .8, 0], [float("nan"), 0, 1], [-.1, .1, 1]):
            model = prediction()
            model["candidate_predictions"]["A"]["N"] = branch
            with self.subTest(branch=branch), self.assertRaises(ValueError):
                validate_mn(model, LABELS)

    def test_invalid_findings_are_marginalized_instead_of_observed_as_unknown(self):
        prior = {h: .1 for h in LABELS}
        observation = {h: 2 for h in LABELS}
        model = prediction(m=(.1, .1, .8), n=(.45, .45, .1))
        result = update_beliefs(model, prior, LABELS, observation, observed_labels=[])
        self.assertTrue(all(abs(result['beliefs'][h] - prior[h]) < 1e-12 for h in LABELS))

    def test_every_wire_triple_is_a_complete_distribution(self):
        self.assertEqual(len(PROBABILITY_TRIPLES), 231)
        for encoded in PROBABILITY_TRIPLES:
            self.assertEqual(sum(map(int, encoded.split(","))), 100)
        output = {"Q001": {"candidate_predictions": {
            h: {"O": "D", "M": "80,10,10", "N": "15,65,20"} for h in LABELS}}}
        decoded = decode_mn_predictions(output, [{"question_id": "Q001", "modality": "attribute"}])
        self.assertEqual(decoded[0]["candidate_predictions"]["A"]["M"], [.8, .1, .1])


class SequentialWorkflowTest(unittest.TestCase):
    def test_aggregated_preview_text_reaches_predictor_without_other_modalities(self):
        preview = {h: {'name': ['NAME_SHOULD_NOT_LEAK'],
                       'attributes': [{'id': h + '.attribute.preview',
                                       'text': h + ' actual attribute value'}],
                       'relations': [{'id': h + '.relation.preview',
                                      'text': 'OTHER_MODALITY_SHOULD_NOT_LEAK'}]}
                   for h in HANDLES}
        question = {'question_id': 'Q001', 'modality': 'attribute',
                    'target_ref': 'SRC.attribute.0', 'question': 'Compare a fact.'}
        payload = build_predictor_payload(preview, [], [question])
        self.assertIn('SRC actual attribute value', payload['EVIDENCE'])
        self.assertIn('J actual attribute value', payload['EVIDENCE'])
        self.assertNotIn('SHOULD_NOT_LEAK', payload['EVIDENCE'])

    def test_visual_predictor_payload_has_only_visual_evidence(self):
        preview = {h: {'name': ['NAME_MUST_NOT_BE_USED'],
                       'attributes': [{'id': h + '.attribute.0', 'text': 'attribute leak'}],
                       'relations': [{'id': h + '.relation.0', 'text': 'relation leak'}],
                       'images': [{'id': h + '.image.preview'}]}
                   for h in HANDLES}
        question = {'question_id': 'Q001', 'modality': 'visual',
                    'target_ref': 'SRC.image.preview', 'question': 'visual target'}
        payload = build_predictor_payload(preview, [], [question])
        self.assertEqual(payload['MODALITY'], 'visual')
        self.assertIn('SRC.image.preview', payload['VISIBLE_REFERENCE_IDS']['SRC'])
        self.assertIn('EVIDENCE_MODALITY visual', payload['EVIDENCE'])
        self.assertNotIn('attribute leak', payload['EVIDENCE'])
        self.assertNotIn('relation leak', payload['EVIDENCE'])
        self.assertNotIn('NAME_MUST_NOT_BE_USED', json.dumps(payload))

    def fixture(self, parent, budget=2):
        root, source, task = legacy_pilot.ModelPilotTest().make_source(parent)
        (root / "protocol.json").write_text(json.dumps({"budget": budget}))
        input_path = source / "inputs/cohort/0001.json"
        row = json.loads(input_path.read_text())
        for record in [row["record"], *[c["record"] for c in row["candidates"]]]:
            record["attribute"].append("birthYear: 1980")
        input_path.write_text(json.dumps(row))
        pool_path = source / "runs/cohort/0001" / METHOD / "decision.json"
        pool = json.loads(pool_path.read_text())
        pool["global_question_pool"].append({
            "question_id": "Q002", "modality": "attribute",
            "target_ref": "SRC.attribute.1", "question": "Compare birth years."})
        pool_path.write_text(json.dumps(pool))
        return root, source, task

    def invoke(self, informative=True, source_available=True, hidden_source_dataset=None,
               budget=2, config_overrides=None):
        captured = []

        class Client:
            def __init__(self, model, prompts, folder, validator):
                self.calls = []

            def __call__(self, role, payload, images, schema):
                captured.append((role, deepcopy(payload)))
                self.calls.append({"role": role})
                if role == "sequential_predictor":
                    later = max(payload.get("CANDIDATE_BELIEFS", {h: .1 for h in LABELS}).values()) > .5
                    m, n = ("90,5,5", "5,90,5") if later else ("80,10,10", "10,80,10")
                    modality = payload["MODALITY"]
                    return {"questions": [{
                        "question_id": "mock_question",
                        "modality": modality,
                        "question": "Compare supplied original field values.",
                        "priority_candidates": ["A", "B"],
                        "m_n_basis": "The query compares the supplied target across all candidates.",
                        "query": {"kind": {
                            "attribute": "attribute_predicate_value",
                            "relation": "relation_predicate_direction_neighbor",
                            "visual": "visual_feature",
                        }[modality], "focus": "birthYear round " + str(
                            len(payload["QUESTION_GENERATION_CONTEXT"]["previous_question_ids"]) + 1)},
                        "observability": "Compare supplied original field values.",
                        "candidate_predictions": {h: {
                            "O": "D",
                            "M": ((m if h == "A" else "70,10,20") if informative else
                                  ("60,20,20" if h < "F" else "70,15,15")),
                            "N": ((n if h == "A" else "15,65,20") if informative else
                                  ("60,20,20" if h < "F" else "70,15,15"))}
                            for h in LABELS},
                    }]}
                if role.startswith("sequential_reader"):
                    target = payload["RECORDS"]["SRC"][0]["id"]
                    return {"question_id": payload["TASK"]["question_id"],
                            "source_observation": {
                                "status": "Support" if source_available else "Unknown",
                                "signature": "Source fact" if source_available else None,
                                "evidence_refs": [target] if source_available else []},
                            "candidate_observations": {h: {
                                "status": "Support" if h == "A" else "Conflict",
                                "signature": "Actual compared fact",
                                "evidence_refs": [payload["RECORDS"][h][0]["id"]]}
                                for h in LABELS}}
                if schema['required'] != ['uri']:
                    raise AssertionError('Final Choice must retain the existing URI interface')
                return {"uri": "uri:B"}

        with tempfile.TemporaryDirectory() as tmp:
            root, source, task = self.fixture(Path(tmp), budget=budget)
            if config_overrides:
                config_path = root/'protocol.json'
                config_path.write_text(json.dumps({**json.loads(config_path.read_text()),
                                                   **config_overrides}))
            if hidden_source_dataset:
                task['dataset'] = hidden_source_dataset
                path = source / 'inputs/cohort/0001.json'
                row = json.loads(path.read_text())
                row['record']['name'] = ['SOURCE_GARBLED_NAME']
                path.write_text(json.dumps(row))
                path = source / 'previews/cohort/0001.json'
                preview = json.loads(path.read_text())
                preview['random']['SRC']['name'] = ['SOURCE_GARBLED_NAME']
                path.write_text(json.dumps(preview))
            with patch("unified_agent.modality_agents_states.RoleClient", Client):
                result = run_case_sequential(root, source, task, SimpleNamespace(tokenizer=FixtureTokenizer()))
        return result, captured

    def test_cited_acquired_originals_reach_choice_and_clean_history(self):
        overrides = {'sequential_context':'compact_clean', 'receipt_original_evidence':True,
                     'fact_first_reader':True, 'canonicalize_reader_refs':True}
        result, captured = self.invoke(config_overrides=overrides)
        self.assertEqual(result['inspections'], 2)
        first = result['rounds'][0]
        self.assertTrue(first['cited_records']['SRC'])
        predictors = [p for role,p in captured if role == 'sequential_predictor']
        self.assertEqual(predictors[0]['HISTORY'], [])
        self.assertEqual(predictors[1]['HISTORY'][0]['cited_records'], first['cited_records'])
        choice = next(p for role,p in captured if role == 'planner_choice')
        self.assertEqual(choice['RECEIPTS'][0]['cited_records'], first['cited_records'])
        self.assertFalse(result['labels_loaded'])
        self.assertEqual(result['choice'], 'B')
        with patch.dict(os.environ, {'SEQUENTIAL_ABLATION_NO_RECEIPTS':'1'}):
            result, calls = self.invoke(config_overrides=overrides)
        predictors = [p for role,p in calls if role == 'sequential_predictor']
        self.assertEqual(predictors[1]['HISTORY'], [])
        self.assertTrue(predictors[1]['QUESTION_GENERATION_CONTEXT']['previous_query_focuses'])
        choice = next(p for role,p in calls if role == 'planner_choice')
        self.assertTrue(choice['RECEIPTS'][0]['cited_records'])

    def test_zero_budget_is_one_shot_choice_without_predictors_or_readers(self):
        result, captured = self.invoke(budget=0)
        self.assertEqual(result["inspections"], 0)
        self.assertEqual([role for role, _ in captured], ["planner_choice"])
        self.assertEqual(result["choice"], "B")
        final = captured[0][1]
        self.assertEqual(final["RECEIPTS"], [])

    def test_freebase_source_name_is_hidden_from_predictors_reader_and_choice(self):
        for dataset in ('FBDB15K', 'FBYG15K'):
            with self.subTest(dataset=dataset):
                _, captured = self.invoke(hidden_source_dataset=dataset)
                for role, payload in captured:
                    if role == 'sequential_predictor':
                        self.assertEqual(payload['VISIBLE_NAMES']['SRC'], [])
                        self.assertTrue(payload['VISIBLE_NAMES']['A'])
                    elif role.startswith('sequential_reader'):
                        self.assertEqual(payload['TASK']['source']['name'], [])
                    self.assertNotIn('SOURCE_GARBLED_NAME', json.dumps(payload))

    def test_second_round_repredicts_with_real_history_and_preserves_llm_choice(self):
        result, captured = self.invoke()
        predictions = [p for role, p in captured if role == "sequential_predictor"]
        self.assertEqual(result["inspections"], 2)
        self.assertEqual(len(predictions), 2)
        self.assertTrue(all(value == .1 for value in predictions[0]["CANDIDATE_BELIEFS"].values()))
        self.assertGreater(predictions[1]["CANDIDATE_BELIEFS"]["A"], .5)
        self.assertEqual(predictions[1]["HISTORY"][0]["observation"]["source_observation"]["signature"],
                         "Source fact")
        self.assertEqual(predictions[1]["PAST_RECEIPTS"][0]["source_observation"]["signature"],
                         "Source fact")
        self.assertNotEqual(result["rounds"][0]["question_id"], result["rounds"][1]["question_id"])
        self.assertEqual(result["choice"], "B")
        reader_roles = [role for role, _ in captured if role.startswith("sequential_reader")]
        self.assertEqual(reader_roles, ["sequential_reader_attribute", "sequential_reader_attribute"])
        self.assertGreater(result["beliefs"]["A"], .9)
        self.assertEqual(result["choice_policy"], "planner_choice")
        self.assertFalse(result["labels_loaded"])
        final = next(p for role, p in captured if role == "planner_choice")
        self.assertEqual(len(final["RECEIPTS"]), 2)
        self.assertNotIn("FUTURE_RECEIPT", json.dumps(captured))
        self.assertNotIn("FUTURE_CHOICE", json.dumps(captured))

    def test_no_belief_ablation_removes_derived_belief_from_history(self):
        with patch.dict(os.environ, {"SEQUENTIAL_ABLATION_NO_BELIEF": "1"}, clear=False):
            _, captured = self.invoke()
        predictors = [payload for role, payload in captured if role == "sequential_predictor"]
        self.assertGreaterEqual(len(predictors), 2)
        for payload in predictors:
            self.assertNotIn("CANDIDATE_BELIEFS", payload)
            self.assertNotIn("BELIEF_AWARE_CONTEXT", payload)
            self.assertTrue(all("belief_after" not in item for item in payload["HISTORY"]))
            self.assertTrue(all("belief_after" not in item for item in payload["PAST_RECEIPTS"]))

    def test_no_receipts_ablation_removes_cross_round_receipts(self):
        with patch.dict(os.environ, {"SEQUENTIAL_ABLATION_NO_RECEIPTS": "1"}, clear=False):
            _, captured = self.invoke()
        predictors = [payload for role, payload in captured if role == "sequential_predictor"]
        self.assertGreaterEqual(len(predictors), 2)
        for payload in predictors:
            self.assertEqual(payload["HISTORY"], [])
            self.assertEqual(payload["PAST_RECEIPTS"], [])
        self.assertEqual(predictors[0]["EVIDENCE"], predictors[1]["EVIDENCE"])
        self.assertTrue(predictors[1]["QUESTION_GENERATION_CONTEXT"]["previous_question_ids"])
        self.assertTrue(predictors[1]["QUESTION_GENERATION_CONTEXT"]["previous_query_focuses"])

    def test_zero_evsi_stops_before_reader_and_still_calls_choice(self):
        result, captured = self.invoke(informative=False)
        self.assertEqual(result["stop_reason"], "no_positive_evsi")
        self.assertEqual(result["inspections"], 0)
        self.assertFalse(any(role.startswith("sequential_reader") for role, _ in captured))
        self.assertEqual(result["choice"], "B")

    def test_unavailable_shared_source_does_not_update_beliefs(self):
        result, _ = self.invoke(source_available=False)
        self.assertTrue(all(abs(value - .1) < 1e-12 for value in result["beliefs"].values()))
        self.assertTrue(all(not r["reader_output"]["source_available"] for r in result["rounds"]))

    def test_reader_originals_are_not_limited_to_preview_or_24_rows(self):
        from unified_agent.modality_agents_fixed import Evidence

        with tempfile.TemporaryDirectory() as tmp:
            _, source, _ = self.fixture(Path(tmp))
            row = json.loads((source / "inputs/cohort/0001.json").read_text())
            for record in [row["record"], *[c["record"] for c in row["candidates"]]]:
                record["attribute"] = ["alias: Original " + str(i) for i in range(40)]
            ev = Evidence(row, {})
            q = {"question_id": "Q001", "modality": "attribute",
                 "target_ref": "SRC.attribute.39", "question": "Compare aliases."}
            payload, _ = acquire_joint_question(ev, {}, q, None)
            self.assertEqual(set(payload["RECORDS"]), set(HANDLES))
            self.assertTrue(all(len(rows) == 40 for rows in payload["RECORDS"].values()))
            self.assertEqual(payload["RECORDS"]["SRC"][0]["id"], "SRC.attribute.39")
            self.assertTrue(all(not a["truncated"] for a in payload["RETRIEVAL_AUDIT"].values()))

    def test_optional_reader_page_cap_preserves_generated_src_anchor(self):
        from unified_agent.modality_agents_fixed import Evidence
        with tempfile.TemporaryDirectory() as tmp:
            _, source, _ = self.fixture(Path(tmp))
            row = json.loads((source / "inputs/cohort/0001.json").read_text())
            for record in [row["record"], *[c["record"] for c in row["candidates"]]]:
                record["attribute"] = ["birthYear: 1980"] + [
                    "alias: Original " + str(i) for i in range(40)]
            ev = Evidence(row, {})
            q = {"question_id": "Q001", "modality": "attribute",
                 "question": "Compare original field values.",
                 "query": {"kind": "attribute_predicate_value", "focus": "birthYear"},
                 "generated": True}
            payload, _ = acquire_joint_question(
                ev, {}, q, FixtureTokenizer(), row_token_limit=96)
            self.assertEqual(payload["RECORDS"]["SRC"][0]["id"], "SRC.attribute.0")
            self.assertTrue(all(len(rows) <= 1 for rows in payload["RECORDS"].values()))

    def test_generated_query_reads_full_original_index_without_target_ref(self):
        from unified_agent.modality_agents_fixed import Evidence

        with tempfile.TemporaryDirectory() as tmp:
            _, source, _ = self.fixture(Path(tmp))
            path = source / "inputs/cohort/0001.json"
            row = json.loads(path.read_text())
            for record in [row["record"], *[c["record"] for c in row["candidates"]]]:
                record["attribute"] = ["alias: Original " + str(i) for i in range(8)]
            ev = Evidence(row, {})
            q = {"question_id": "attribute.r1.1", "modality": "attribute",
                 "question": "Which alias is recorded?",
                 "query": {"kind": "attribute_predicate_value", "focus": "alias"},
                 "generated": True}
            payload, _ = acquire_joint_question(ev, {}, q, None)
            self.assertNotIn("target_ref", q)
            self.assertEqual(payload["RETRIEVAL_AUDIT"]["SRC"]["scope"],
                             "generated_query_full_index")
            self.assertEqual(len(payload["RECORDS"]["SRC"]), 8)
            self.assertIn("SRC.attribute.7",
                          payload["RETRIEVAL_AUDIT"]["SRC"]["evidence_refs"])
            self.assertEqual(payload["TASK"]["verification_target"]["id"],
                             payload["RECORDS"]["SRC"][0]["id"])

    def test_source_and_candidate_query_languages_retrieve_beyond_the_first_page(self):
        from unified_agent.modality_agents_fixed import Evidence
        with tempfile.TemporaryDirectory() as tmp:
            _, source, _ = self.fixture(Path(tmp))
            row = json.loads((source/'inputs/cohort/0001.json').read_text())
            row['record']['attribute'] = ['人口: 900']
            for i, candidate in enumerate(row['candidates']):
                candidate['record']['attribute'] = ['noise'+str(k)+': filler' for k in range(45)] + [
                    'population: '+str(900+i)]
            ev = Evidence(row, {})
            q = {'question_id':'q', 'modality':'attribute', 'generated':True,
                 'question':'Compare the population recorded for SRC with each candidate.',
                 'query':{'kind':'attribute_predicate_value','focus':'人口'}}
            legacy, _ = acquire_joint_question(ev, {}, q, None)
            self.assertNotIn('A.attribute.45', [x['id'] for x in legacy['RECORDS']['A']])
            q['query']['candidate_focus'] = 'population'
            actual, _ = acquire_joint_question(ev, {}, q, None)
            self.assertEqual(actual['TASK']['verification_target']['id'], 'SRC.attribute.0')
            self.assertEqual(actual['RETRIEVAL_AUDIT']['SRC']['structured_retrieval_query'], '人口')
            for h in LABELS:
                self.assertEqual(actual['RECORDS'][h][0]['id'], h+'.attribute.45')
                self.assertLessEqual(len(actual['RECORDS'][h]), 24)
                self.assertIn('population', actual['RETRIEVAL_AUDIT'][h]['structured_retrieval_query'])
                self.assertIn('900', actual['RETRIEVAL_AUDIT'][h]['structured_retrieval_query'])

    def test_relation_query_keeps_source_direction_and_uses_candidate_schema(self):
        from unified_agent.modality_agents_fixed import Evidence
        from sequential_contracts import generated_query_key
        with tempfile.TemporaryDirectory() as tmp:
            _, source, _ = self.fixture(Path(tmp))
            row = json.loads((source/'inputs/cohort/0001.json').read_text())
            row['record']['relation'] = ['out 母親: 爱丽丝']
            for candidate in row['candidates']:
                candidate['record']['relation'] = ['out noise'+str(k)+': Person'+str(k)
                    for k in range(35)] + ['out mother: Alice']
            ev = Evidence(row, {})
            q = {'question_id':'q', 'modality':'relation','generated':True,
                 'question':'Compare the mother of SRC with the mother of each candidate.',
                 'query':{'kind':'relation_predicate_direction_neighbor','focus':'母親',
                          'candidate_focus':'mother','direction':'outgoing','neighbor':'爱丽丝'}}
            actual, _ = acquire_joint_question(ev, {}, q, None)
            target = actual['TASK']['verification_target']
            self.assertEqual((target['predicate'], target['direction'], target['neighbor']),
                             ('母親', 'out', '爱丽丝'))
            self.assertTrue(all(actual['RECORDS'][h][0]['predicate']=='mother' for h in LABELS))
            q2 = deepcopy(q['query']);q2['candidate_focus']='parent mother'
            self.assertEqual(generated_query_key('relation', q['query']),
                             generated_query_key('relation', q2))

    def test_generated_source_anchor_blocks_unrelated_cited_date(self):
        q = {"question_id":"attribute.r1.1", "modality":"attribute",
             "generated":True, "target_ref":"SRC.attribute.4",
             "query":{"focus":"deathDate"}}
        records = {h:[{"id":h+".attribute.1"}] for h in LABELS}
        records["SRC"] = [{"id":"SRC.attribute.4", "predicate":"dateDeDécès",
                          "value":"1848-09-13"},
                         {"id":"SRC.attribute.0", "predicate":"officeEnd",
                          "value":"1830-11-08"}]
        schema=joint_reader_schema(q,records)
        refs=schema["properties"]["source_observation"]["properties"]["evidence_refs"]
        self.assertEqual(refs["items"]["enum"],["SRC.attribute.4"])
        output={"question_id":q["question_id"],
                "source_observation":{"status":"Support","signature":"1830-11-08",
                                      "evidence_refs":["SRC.attribute.0"]},
                "candidate_observations":{h:{"status":"Support","signature":"1848-09-13",
                    "evidence_refs":[h+".attribute.1"]} for h in LABELS}}
        normalized=normalize_joint_reader(output,q,records)
        self.assertFalse(normalized["source_available"])
        self.assertTrue(all(x["status"]=="Unknown" for x in
                            normalized["candidate_observations"].values()))

    def test_generated_relation_retrieval_uses_structured_neighbor_and_direction(self):
        from unified_agent.modality_agents_fixed import Evidence

        with tempfile.TemporaryDirectory() as tmp:
            _,source,_=self.fixture(Path(tmp))
            row=json.loads((source/'inputs/cohort/0001.json').read_text())
            for record in [row['record'],*[c['record'] for c in row['candidates']]]:
                record['relation']=[
                    'out region: Idaho', 'out region: Colorado',
                    'in region: Colorado']
            ev=Evidence(row,{})
            q={'question_id':'relation.r1.1','modality':'relation','generated':True,
               'question':'Compare outgoing Colorado region.',
               'query':{'kind':'relation_predicate_direction_neighbor',
                        'focus':'region','direction':'outgoing','neighbor':'Colorado'}}
            payload,_=acquire_joint_question(ev,{},q,None)
            self.assertEqual(payload['TASK']['verification_target']['id'],
                             'SRC.relation.1')
            self.assertEqual(payload['TASK']['verification_target']['neighbor'],
                             'Colorado')
            self.assertIn('Colorado',payload['RETRIEVAL_AUDIT']['SRC'][
                'structured_retrieval_query'])
            self.assertTrue(generated_source_query_available(ev,q))
            q['query']['neighbor'] = 'British Columbia'
            self.assertFalse(generated_source_query_available(ev,q))
            unavailable,_ = acquire_joint_question(ev,{},q,None)
            self.assertEqual(unavailable['RECORDS']['SRC'],[])
            q['query']['direction'] = 'incoming'
            q['query']['neighbor'] = 'Colorado'
            self.assertTrue(generated_source_query_available(ev,q))
            incoming,_ = acquire_joint_question(ev,{},q,None)
            self.assertEqual(incoming['TASK']['verification_target']['id'],
                             'SRC.relation.2')
            q['query']['neighbor'] = 'region'
            self.assertTrue(generated_source_query_available(ev,q))
            # An English question may describe a French SRC literal, but the
            # retrieval query must carry that actual source-side literal.
            row['record']['relation'] = ['out région: Idaho',
                                         'out région: Colombie-Britannique']
            french = Evidence(row,{})
            q['question'] = 'Compare the British Columbia region.'
            q['query'] = {'kind':'relation_predicate_direction_neighbor',
                          'focus':'out region','direction':'outgoing',
                          'neighbor':'Colombie-Britannique'}
            self.assertTrue(generated_source_query_available(french,q))
            translated,_ = acquire_joint_question(french,{},q,None)
            self.assertEqual(translated['TASK']['verification_target']['id'],
                             'SRC.relation.1')

    def test_generated_query_requires_a_source_lexical_hit(self):
        class Index:
            rows = [{"id": "SRC.attribute.0", "value": "1978"}]

            def __init__(self, lexical_hit):
                self.lexical_hit = lexical_hit

            def search(self, focus, limit):
                return self.rows, {"lexical_hit": self.lexical_hit}

        fake = SimpleNamespace(
            images={},
            indices={('SRC', 'attribute'): Index(True)},
        )
        q = {"modality": "attribute", "query": {"focus": "release date"}}
        self.assertTrue(generated_source_query_available(fake, q))
        fake.indices[('SRC', 'attribute')] = Index(False)
        self.assertFalse(generated_source_query_available(fake, q))

    def test_sequential_preview_expands_to_five_and_logs_refs(self):
        import hashlib
        import random
        from unified_agent.modality_agents_fixed import Evidence

        with tempfile.TemporaryDirectory() as tmp:
            _, source, _ = self.fixture(Path(tmp))
            path = source / "inputs/cohort/0001.json"
            row = json.loads(path.read_text())
            for record in [row["record"], *[c["record"] for c in row["candidates"]]]:
                record["attribute"] = ["a: " + str(i) for i in range(8)]
            path.write_text(json.dumps(row))
            ev = Evidence(row, {})
            preview = json.loads((source / "previews/cohort/0001.json").read_text())
            expanded, audit = expand_sequential_preview(preview, ev, FixtureTokenizer(), limit=5)
            self.assertEqual(len(expanded["random"]["SRC"]["attributes"]), 1)
            self.assertTrue(audit["SRC"]["attribute"]["truncated"])
            self.assertEqual(len(audit["SRC"]["attribute"]["evidence_refs"]), 5)
            for handle in HANDLES:
                seed_text = json.dumps([20261002, ev.handles[handle], "attribute"], ensure_ascii=False)
                seed = int(hashlib.sha256(seed_text.encode()).hexdigest(), 16)
                positions = sorted(random.Random(seed).sample(range(8), 5))
                self.assertEqual(audit[handle]["attribute"]["sampling_positions"], positions)
                self.assertEqual(audit[handle]["attribute"]["evidence_refs"],
                                 [f"{handle}.attribute.{i}" for i in positions])
            self.assertEqual(len(preview["random"]["SRC"]["attributes"]), 1)
            separate, separate_audit = expand_sequential_preview(
                preview, ev, FixtureTokenizer(), limit=5, individual_rows=True)
            self.assertEqual(len(separate['random']['SRC']['attributes']), 5)
            self.assertEqual([x['id'] for x in separate['random']['SRC']['attributes']],
                             separate_audit['SRC']['attribute']['evidence_refs'])
            self.assertEqual([x['text'] for x in separate['random']['SRC']['attributes']],
                             [ev.indices['SRC', 'attribute'].rows[i]['raw']
                              for i in separate_audit['SRC']['attribute']['sampling_positions']])
            self.assertFalse(separate_audit['SRC']['attribute']['token_truncated'])
            self.assertEqual(separate_audit['SRC']['attribute']['presentation'],
                             'individual_original_rows')
            row["record"]["attribute"] = ["alias: " + str(i) * 40 for i in range(8)]
            _, limited_audit = expand_sequential_preview(preview, Evidence(row, {}), FixtureTokenizer(), limit=5)
            self.assertTrue(limited_audit["SRC"]["attribute"]["token_truncated"])
            self.assertLess(limited_audit["SRC"]["attribute"]["supplied_rows"], 5)

    def test_generated_reader_page_limit_and_missing_candidate(self):
        from unified_agent.modality_agents_fixed import Evidence

        with tempfile.TemporaryDirectory() as tmp:
            _, source, _ = self.fixture(Path(tmp))
            row = json.loads((source / 'inputs/cohort/0001.json').read_text())
            row['record']['attribute'] = [f'field{i}: value{i}' for i in range(90)]
            row['candidates'][0]['record']['attribute'] = []
            evidence = Evidence(row, {})
            question = {'question_id': 'free1', 'modality': 'attribute',
                        'question': 'Compare field 89',
                        'query': {'kind': 'attribute_predicate_value', 'focus': 'field89'}}
            payload, _ = acquire_joint_question(evidence, {}, question, None)
            self.assertEqual(len(payload['RECORDS']['SRC']), 24)
            self.assertTrue(payload['RETRIEVAL_AUDIT']['SRC']['truncated'])
            self.assertIn('SRC.attribute.89', [r['id'] for r in payload['RECORDS']['SRC']])
            self.assertEqual(payload['RECORDS']['A'], [])
            obs = lambda h: {'status': 'Unknown', 'signature': None, 'evidence_refs': []}
            result = {'question_id': 'free1', 'source_observation': {
                'status': 'Support', 'signature': 'value89', 'evidence_refs': ['SRC.attribute.89']},
                'candidate_observations': {h: obs(h) for h in LABELS}}
            self.assertEqual(normalize_joint_reader(result, question, payload['RECORDS'])
                             ['candidate_observations']['A']['status'], 'Unknown')

    def test_cross_modal_history_and_visual_reader_route(self):
        captured = []

        class Client:
            first_visual = False

            def __init__(self, model, prompts, folder, validator):
                self.calls = []

            def __call__(self, role, payload, images, schema):
                captured.append((role, deepcopy(payload), list(images)))
                self.calls.append({"role": role})
                if role == "sequential_predictor":
                    modality = payload["MODALITY"]
                    later = bool(payload["HISTORY"])
                    strong = (modality == ("visual" if self.first_visual else "attribute") and not later) or (modality == "visual" and later)
                    query = {"kind": {"attribute": "attribute_predicate_value",
                                     "relation": "relation_predicate_direction_neighbor",
                                     "visual": "visual_feature"}[modality],
                             "focus": ("birthYear" if modality == "attribute" else modality) +
                                      str(len(payload["HISTORY"]))}
                    if modality == "relation":
                        query.update(direction="outgoing", neighbor="person")
                    def mock_mn(handle):
                        if strong:
                            if handle == "A":
                                return ("90,5,5" if later else "70,15,15"), ("5,90,5" if later else "15,70,15")
                            return "40,30,30", "40,30,30"
                        neutral = "60,20,20" if handle < "F" else "70,15,15"
                        return neutral, neutral
                    return {"questions": [{"question_id": "new", "modality": modality,
                        "question": "Compare a new target", "priority_candidates": ["A", "B"],
                        "m_n_basis": "The query targets an unresolved difference between high-belief candidates.",
                        "query": query,
                        "observability": "Supplied evidence", "candidate_predictions": {
                            h: {"O": "D", "M": mock_mn(h)[0], "N": mock_mn(h)[1]}
                            for h in LABELS}}]}
                if role.startswith("sequential_reader"):
                    obs = lambda h: {"status": "Support" if h in ("SRC", "A") else "Conflict",
                                     "signature": "Actual " + h,
                                     "evidence_refs": [payload["RECORDS"][h][0]["id"]]}
                    return {"question_id": payload["TASK"]["question_id"],
                            "source_observation": obs("SRC"),
                            "candidate_observations": {h: obs(h) for h in LABELS}}
                return {"uri": "uri:B"}

        with tempfile.TemporaryDirectory() as tmp:
            root, source, task = self.fixture(Path(tmp))
            path = source / "inputs/cohort/0001.json"
            row = json.loads(path.read_text())
            for record in [row["record"], *[c["record"] for c in row["candidates"]]]:
                record["relation"] = ["out friend: person"]
            path.write_text(json.dumps(row))
            image = Path(tmp) / "image.jpg"
            image.write_bytes(b"test image; mock client does not decode")
            index = {uri: str(image) for uri in [row["source"], *row["baseline"]["rank"]]}
            (source / "image_indices/cohort.json").write_text(json.dumps(index))
            with patch("unified_agent.modality_agents_states.RoleClient", Client):
                result = run_case_sequential(root, source, task, SimpleNamespace(tokenizer=FixtureTokenizer()))
                first_captured = list(captured)
                captured.clear()
                Client.first_visual = True
                visual_first_result = run_case_sequential(root, source, task, SimpleNamespace(tokenizer=FixtureTokenizer()))
                visual_first_captured = list(captured)

        self.assertEqual(visual_first_result["rounds"][0]["modality"], "visual")
        next_visual = next((p, images) for role, p, images in visual_first_captured
                           if role == "sequential_predictor" and p["MODALITY"] == "visual" and p["HISTORY"])
        self.assertEqual(len(next_visual[1]), 11)
        captured = first_captured

        self.assertEqual([r["modality"] for r in result["rounds"]], ["attribute", "visual"])
        second = {p["MODALITY"]: (p, images) for role, p, images in captured
                  if role == "sequential_predictor" and p["HISTORY"]}
        self.assertEqual(set(second), {"attribute", "relation", "visual"})
        for payload, _ in second.values():
            receipt = payload["HISTORY"][0]
            self.assertEqual(receipt["modality"], "attribute")
            self.assertEqual(receipt["observation"]["source_observation"]["signature"], "Actual SRC")
            self.assertEqual(set(receipt["observation"]["candidate_observations"]), set(LABELS))
            self.assertGreater(payload["CANDIDATE_BELIEFS"]["A"], .1)
        self.assertEqual(len(second["visual"][1]), 11)
        self.assertIn("SRC", second["visual"][0]["VISIBLE_NAMES"])
        self.assertIn("sequential_reader_visual", [role for role, _, _ in captured])
        final = next(p for role, p, _ in captured if role == "planner_choice")
        self.assertEqual(len(final["RECEIPTS"]), 2)
        self.assertNotIn("birthYear", final["ENTITY_EVIDENCE"])

    def test_predictor_payload_exposes_counterfactual_mn_rule(self):
        captured = []

        class Client:
            def __init__(self, model, prompts, folder, validator):
                self.calls = []

            def __call__(self, role, payload, images, schema):
                captured.append((role, payload))
                if role == 'sequential_predictor':
                    return {'questions': []}
                return {'uri': 'uri:A'}

        with tempfile.TemporaryDirectory() as tmp:
            root, source, task = self.fixture(Path(tmp))
            with patch("unified_agent.modality_agents_states.RoleClient", Client):
                run_case_sequential(root, source, task, SimpleNamespace(tokenizer=FixtureTokenizer()))
        predictor = next(payload for role, payload in captured if role == 'sequential_predictor')
        self.assertIn('H_i', predictor['COUNTERFACTUAL_MN_RULE'])
        self.assertIn('N(Unknown)=0', predictor['COUNTERFACTUAL_MN_RULE'])

    def test_wrong_owner_citation_cannot_be_directional_evidence(self):
        q = {"question_id": "Q001", "target_ref": "SRC.attribute.0"}
        records = {h: [{"id": h + ".attribute.0"}] for h in HANDLES}
        observation = {"status": "Support", "signature": "A fact", "evidence_refs": ["SRC.attribute.0"]}
        output = {"question_id": "Q001", "source_observation": observation,
                  "candidate_observations": {h: {
                      "status": "Support", "signature": "A fact", "evidence_refs": [h + ".attribute.0"]}
                      for h in LABELS}}
        output["candidate_observations"]["A"]["evidence_refs"] = ["B.attribute.0"]
        normalized = normalize_joint_reader(output, q, records)
        self.assertEqual(normalized["candidate_observations"]["A"]["status"], "Unknown")
        self.assertEqual(normalized["candidate_observations"]["B"]["status"], "Support")
        self.assertIn("A", normalized["invalid_handles"])

    def test_visual_focus_uses_original_source_image_as_the_shared_anchor(self):
        q = {"question_id": "Q001", "modality": "visual", "target_ref": "visual:visible_text"}
        records = {h: [{"id": h + ".image.full"}] for h in HANDLES}
        observations = {h: {"status": "Support", "signature": "A visible title",
                            "evidence_refs": [h + ".image.full"]} for h in HANDLES}
        result = normalize_joint_reader({"question_id": "Q001",
            "source_observation": observations["SRC"],
            "candidate_observations": {h: observations[h] for h in LABELS}}, q, records)
        self.assertTrue(result["source_available"])

    def test_visual_joint_reader_payload_routes_visual_records_and_pixels(self):
        fake = SimpleNamespace(
            names={h: [h] for h in HANDLES},
            images={"SRC": "/tmp/src.jpg", "A": "/tmp/a.jpg"},
        )
        q = {"question_id": "Q009", "modality": "visual",
             "target_ref": "SRC.image.preview", "question": "Compare a visible logo."}
        payload, pixels = acquire_joint_question(fake, {}, q, None)
        self.assertEqual(payload["TASK"]["modality"], "visual")
        self.assertEqual(payload["TASK"]["verification_target"]["id"], "SRC.image.full")
        self.assertEqual(payload["RECORDS"]["SRC"], [{"id": "SRC.image.full"}])
        self.assertEqual(payload["RECORDS"]["A"], [{"id": "A.image.full"}])
        self.assertEqual({label for label, _ in pixels}, {"SRC.image.full", "A.image.full"})

    def test_generated_visual_query_has_focus_without_legacy_target_ref(self):
        fake = SimpleNamespace(
            names={h: [h] for h in HANDLES},
            images={"SRC": "/tmp/src.jpg", "A": "/tmp/a.jpg"},
        )
        q = {"question_id": "visual.r1.1", "modality": "visual",
             "question": "Compare visible title.",
             "query": {"kind": "visual_feature", "focus": "visible title"},
             "generated": True}
        payload, _ = acquire_joint_question(fake, {}, q, None)
        self.assertEqual(payload["TASK"]["verification_target"]["focus_ref"],
                         "visible title")


if __name__ == "__main__":
    unittest.main()
