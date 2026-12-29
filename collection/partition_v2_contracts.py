"""Contracts for the revised, modality-grounded partition protocol.

This module deliberately keeps the Predictor and Reader contracts small.  It
does not decide identity and it does not load labels.
"""
from __future__ import annotations

from collections import defaultdict
from math import comb, log2
import json

from hypothesis_partition import LABELS, NO_USABLE_CUE


HANDLES = ("SRC",) + tuple(LABELS)
MODALITY_FIELDS = {
    "attribute": "attributes",
    "relation": "relations",
    "visual": "images",
}
MODALITY_PREFIX = {'attribute': 'attribute', 'relation': 'relation', 'visual': 'image'}


def _field(modality):
    try:
        return MODALITY_FIELDS[modality]
    except KeyError as exc:
        raise ValueError("Unsupported modality: " + str(modality)) from exc


def modality_ref_allowed(handle, ref, modality):
    """Return whether a reference belongs to the requested owner and modality."""
    _field(modality)
    return isinstance(ref, str) and ref.startswith(handle + "." + MODALITY_PREFIX[modality] + ".")


def _scoped_rows(preview, acquired, modality, handle):
    fields = {'attribute': ('id', 'predicate', 'value', 'text', 'truncated'),
              'relation': ('id', 'predicate', 'direction', 'neighbor', 'text', 'truncated'),
              'visual': ('id',)}[modality]
    rows = list(preview.get(handle, {}).get(_field(modality), []))
    for acquisition in acquired or ():
        if acquisition.get('agent') == modality:
            rows.extend(acquisition.get('records', {}).get(handle, []))
    result = {}
    for row in rows:
        if not modality_ref_allowed(handle, row.get('id'), modality):
            raise ValueError('Evidence row has a wrong owner or modality')
        result[row['id']] = {key: row[key] for key in fields if key in row}
    return list(result.values())


def scoped_reference_ids(preview, acquired, modality):
    """Collect only same-modality IDs for a Predictor input/schema."""
    _field(modality)
    return {handle: sorted(row['id'] for row in
                           _scoped_rows(preview, acquired, modality, handle))
            for handle in HANDLES}


def scoped_evidence_text(preview, acquired, modality):
    """Serialize evidence without names, URIs, or other modalities."""
    _field(modality)
    lines = ["EVIDENCE_MODALITY " + modality]
    for handle in HANDLES:
        lines.append("RECORD " + handle)
        for row in _scoped_rows(preview, acquired, modality, handle):
            lines.append("[" + row["id"] + "] " + json.dumps(
                {key: value for key, value in row.items() if key != "id"},
                ensure_ascii=False, separators=(",", ":")))
        lines.append("END RECORD " + handle)
    return "\n".join(lines)


def scoped_images(preview, acquired, modality):
    """Return images only for visual prediction; other modalities receive none."""
    if modality != "visual":
        return []
    images = list(preview.get("images", []))
    for receipt in acquired or ():
        if receipt.get("agent") == "visual":
            images.extend(receipt.get("images", []))
    seen = set()
    return [item for item in images if not (tuple(item) in seen or seen.add(tuple(item)))]


def build_predictor_payload(preview, acquired, questions=(), receipts=(), modality=None):
    """Build a batch payload whose evidence has exactly one modality.

    Batches must contain one modality.  Splitting calls by modality is a
    protocol requirement, because putting all modalities in one context makes
    a prompt-only restriction unenforceable.
    """
    modalities = {question.get("modality") for question in questions}
    if questions and (len(modalities) != 1 or None in modalities):
        raise ValueError("A Predictor batch must contain one known modality")
    if modality is None:
        if not questions:
            raise ValueError("A Predictor call needs a modality")
        modality = next(iter(modalities))
    if modality not in MODALITY_FIELDS:
        raise ValueError("A Predictor call needs one known modality")
    refs = scoped_reference_ids(preview, acquired, modality)
    # Receipts are global sequential context. Keep factual observations and
    # owner refs, while omitting raw records and model-only diagnostics.
    same_modality_receipts = []
    for receipt in receipts:
        receipt_modality = receipt.get('modality', receipt.get('agent'))
        reader_output = receipt.get('reader_output') or receipt
        if not reader_output.get('valid'):
            continue
        observation = reader_output.get('source_observation') or {}
        if any(not isinstance(ref, str) for ref in observation.get('evidence_refs', [])):
            continue
        if receipt_modality not in MODALITY_FIELDS:
            continue
        receipt_refs = scoped_reference_ids(preview, acquired, receipt_modality)
        if any(ref not in receipt_refs.get('SRC', [])
               for ref in observation.get('evidence_refs', [])):
            continue
        item = {
            'question_id': receipt['question_id'],
            'modality': receipt_modality,
            'question': receipt.get('question'),
            'query': receipt.get('query'),
            'source_observation': {key: observation.get(key) for key in
                                   ('status', 'signature', 'evidence_refs')},
        }
        if reader_output.get('candidate_observations'):
            item['candidate_observations'] = reader_output['candidate_observations']
        if receipt.get('belief_after'):
            item['belief_after'] = receipt['belief_after']
        same_modality_receipts.append(item)
    return {
        "MODALITY": modality,
        "EVIDENCE": scoped_evidence_text(preview, acquired, modality),
        "QUESTION_POOL": [{key: question[key] for key in
                           ("question_id", "modality", "target_ref", "question")
                           if key in question}
                          for question in questions],
        "PAST_RECEIPTS": same_modality_receipts,
        "VISIBLE_REFERENCE_IDS": refs,
    }


def grounded_prediction_schema(questions, refs):
    """Dense keys eliminate observable/expected-unknown handle overlap."""
    from partition_model_adapter import obj
    result = {}
    for question in questions:
        modality = question['modality']
        entries = {}
        for handle in HANDLES:
            allowed = [ref for ref in refs[handle]
                       if modality_ref_allowed(handle, ref, modality)]
            entries[handle] = obj({
                'availability': {'type': 'string', 'enum': [
                    'observable', 'unknown', 'predictor_abstain']},
                'signature': {'anyOf': [
                    {'type': 'string', 'minLength': 1, 'maxLength': 100},
                    {'type': 'null'}]} if allowed else {'type': 'null'},
                # Keep semantic validation in the adapter so one bad question
                # can be marked invalid without rejecting the full batch.
                'basis_ref': {'type': 'string', 'maxLength': 160},
            })
        result[question['question_id']] = obj(entries)
    return obj(result)


def decode_grounded_predictions(output, questions, refs):
    """Reject bad questions individually, never treating invalid as evidence."""
    from partition_model_adapter import decode_predictions
    valid, invalid = [], []
    expected = {q['question_id'] for q in questions}
    if not isinstance(output, dict) or set(output) != expected:
        return {'predictions': [], 'invalid_predictions': [
            {'question_id': q['question_id'], 'error': 'missing or extra question keys'}
            for q in questions]}
    for question in questions:
        qid = question['question_id']
        try:
            entries = output[qid]
            if set(entries) != set(HANDLES):
                raise ValueError('Expected exactly SRC and A-J')
            converted = {}
            for handle in HANDLES:
                value = entries[handle]
                ref = value['basis_ref']
                availability = value['availability']
                signature = value['signature']
                if ref and (ref not in refs[handle] or not
                            modality_ref_allowed(handle, ref, question['modality'])):
                    raise ValueError('Wrong owner, modality or unavailable basis_ref')
                if availability == 'observable':
                    if not signature or not ref:
                        raise ValueError('Observable prediction needs signature and basis_ref')
                elif signature is not None or ref:
                    raise ValueError('Unavailable prediction cannot carry signature or basis_ref')
                converted[handle] = {
                    'signature': signature if availability == 'observable' else
                    '__unknown__' if availability == 'unknown' else None,
                    'ref': ref,
                }
            valid.extend(decode_predictions({qid: converted}, [question], refs))
        except (ValueError, TypeError, KeyError) as exc:
            invalid.append({'question_id': qid, 'error': str(exc)})
    return {'predictions': valid, 'invalid_predictions': invalid}


def source_receipt_schema(question, source_ids):
    """Schema for the Reader's minimal source-only receipt."""
    return {
        "type": "object",
        "properties": {
            "question_id": {"type": "string", "enum": [question["question_id"]]},
            "source_observation": {
                "type": "object",
                "properties": {
                    "status": {"enum": ["observable", "unknown", "not_comparable"]},
                    "signature": {"anyOf": [
                        {"type": "string", "minLength": 1, "maxLength": 160},
                        {"type": "null"},
                    ]},
                    "evidence_refs": {
                        "type": "array", "uniqueItems": True, "maxItems": 3,
                        "items": {"type": "string", "enum": list(source_ids)}
                        if source_ids else {"type": "string"},
                    },
                },
                "required": ["status", "signature", "evidence_refs"],
                "additionalProperties": False,
            },
        },
        "required": ["question_id", "source_observation"],
        "additionalProperties": False,
    }


def normalize_source_receipt(result, question, source_ids):
    """Validate a Reader result without allowing one bad receipt to abort a run."""
    try:
        if not isinstance(result, dict):
            raise ValueError("receipt must be an object")
        if result.get("question_id") != question["question_id"]:
            raise ValueError("receipt question_id does not match the selected question")
        observation = result.get("source_observation")
        if not isinstance(observation, dict):
            raise ValueError("source_observation is required")
        status = observation.get("status")
        signature = observation.get("signature")
        refs = observation.get("evidence_refs")
        if status not in {"observable", "unknown", "not_comparable"}:
            raise ValueError("invalid source observation status")
        if (not isinstance(refs, list) or any(not isinstance(ref, str) for ref in refs)
                or len(refs) != len(set(refs)) or len(refs) > 3):
            raise ValueError("evidence_refs must be a unique list")
        if any(ref not in source_ids for ref in refs):
            raise ValueError("source receipt cites an unsupplied record")
        if any(not modality_ref_allowed('SRC', ref, question['modality']) for ref in refs):
            raise ValueError('source receipt cites another owner or modality')
        if status == "observable":
            if not isinstance(signature, str) or not signature.strip():
                raise ValueError("observable receipt needs a signature")
            if ' '.join(signature.casefold().split()) in NO_USABLE_CUE:
                raise ValueError('unusable cue is not an observable signature')
            if not refs:
                raise ValueError("observable receipt needs evidence_refs")
            required = (question["target_ref"] if question["modality"] in
                        {"attribute", "relation"} else None)
            if required is not None and required not in refs:
                raise ValueError("observable receipt must cite the selected source target")
            if (question["modality"] == "visual"
                    and not any(ref.startswith("SRC.image.") for ref in refs)):
                raise ValueError("observable visual receipt must cite a source image")
        elif signature is not None or refs:
            raise ValueError("unavailable receipt must have null signature and empty refs")
        return {
            "question_id": question["question_id"],
            "source_observation": {
                "status": status,
                "signature": " ".join(signature.casefold().split())
                if isinstance(signature, str) else None,
                "evidence_refs": refs,
            },
            "valid": True,
        }
    except (TypeError, ValueError) as exc:
        return {
            "question_id": question.get("question_id"),
            "source_observation": None,
            "valid": False,
            "status": "invalid_receipt",
            "error": str(exc),
        }


def candidate_validation_schema(question, records):
    """Wire schema for the validation-only SRC/A-J observation vector."""
    from partition_model_adapter import obj

    entries = {}
    for handle in HANDLES:
        ids = [row['id'] for row in records.get(handle, [])]
        unavailable = obj({
            'status': {'type': 'string', 'enum':
                       ['unknown', 'not_assessed', 'not_comparable']},
            'signature': {'type': 'null'},
            'evidence_refs': {'type': 'array', 'maxItems': 0,
                              'items': {'type': 'string'}},
        })
        branches = [unavailable]
        if ids:
            branches.insert(0, obj({
                'status': {'type': 'string', 'enum': ['observable']},
                'signature': {'type': 'string', 'minLength': 1, 'maxLength': 160},
                'evidence_refs': {'type': 'array', 'minItems': 1, 'maxItems': 3,
                                  'uniqueItems': True,
                                  'items': {'type': 'string', 'enum': ids}},
            }))
        entries[handle] = {'anyOf': branches}
    return {
        'type': 'object',
        'properties': {
            'question_id': {'type': 'string', 'enum': [question['question_id']]},
            'observations': obj(entries),
        },
        'required': ['question_id', 'observations'],
        'additionalProperties': False,
    }


def normalize_candidate_validation(result, question, records):
    """Validate an independent actual-observation vector for Stage C only."""
    try:
        if not isinstance(result, dict) or result.get('question_id') != question['question_id']:
            raise ValueError('validation receipt question_id does not match the question')
        observations = result.get('observations')
        if not isinstance(observations, dict) or set(observations) != set(HANDLES):
            raise ValueError('validation receipt must cover SRC and every candidate')
        normalized = {}
        for handle in HANDLES:
            value = observations[handle]
            if not isinstance(value, dict):
                raise ValueError('validation observation must be an object')
            status = value.get('status')
            signature = value.get('signature')
            refs = value.get('evidence_refs')
            allowed_ids = {row['id'] for row in records.get(handle, [])}
            if status not in {'observable', 'unknown', 'not_assessed', 'not_comparable'}:
                raise ValueError('invalid validation observation status')
            if (not isinstance(refs, list) or len(refs) > 3
                    or len(refs) != len(set(refs))
                    or any(ref not in allowed_ids for ref in refs)):
                raise ValueError('validation observation cites unavailable evidence')
            if any(not modality_ref_allowed(handle, ref, question['modality'])
                   for ref in refs):
                raise ValueError('validation observation cites another modality or owner')
            if status == 'observable':
                if (not isinstance(signature, str) or len(signature) > 160
                        or not signature.strip() or not refs):
                    raise ValueError('observable validation observation needs signature and refs')
                if ' '.join(signature.casefold().split()) in NO_USABLE_CUE:
                    raise ValueError('unusable cue is not an observable validation signature')
                if handle == 'SRC' and question['modality'] in {'attribute', 'relation'}:
                    if question['target_ref'] not in refs:
                        raise ValueError('SRC validation observation must cite selected target')
                if handle == 'SRC' and question['modality'] == 'visual':
                    if not any(ref.startswith('SRC.image.') for ref in refs):
                        raise ValueError('SRC visual validation observation needs source image ref')
                normalized[handle] = {
                    'availability': 'observable',
                    'signature': ' '.join(signature.casefold().split()),
                    'refs': refs,
                }
            else:
                if signature is not None or refs:
                    raise ValueError('unavailable validation observation must be empty')
                normalized[handle] = {
                    'availability': status, 'signature': None, 'refs': []}
        return {'question_id': question['question_id'], 'valid': True,
                'observations': normalized, 'validation_only': True}
    except (TypeError, ValueError) as exc:
        return {'question_id': question.get('question_id'), 'valid': False,
                'status': 'invalid_candidate_validation', 'error': str(exc),
                'validation_only': True}
def _partition_key(entry):
    availability = entry.get("availability")
    if availability == "observable":
        return ("observable", " ".join(entry.get("signature", "").casefold().split()))
    return (availability,)


def partition_groups(entries, eligible):
    """Construct the full multiway candidate partition, preserving unknowns."""
    groups = defaultdict(list)
    for handle in eligible:
        groups[_partition_key(entries[handle])].append(handle)
    return {key: tuple(values) for key, values in groups.items()}


def partition_entropy(groups):
    counts = [len(values) for values in groups.values()]
    total = sum(counts)
    return (-sum((count / total) * log2(count / total)
                 for count in counts if count)) if total else 0.0


def adjusted_rand_index(left, right, labels):
    """Compute ARI without adding a scientific-python dependency."""
    labels = list(labels)
    if len(labels) < 2:
        return 1.0
    left_groups, right_groups = partition_groups(left, labels), partition_groups(right, labels)
    nij = [len(set(a) & set(b)) for b in right_groups.values()
           for a in left_groups.values()]
    nij_sum = sum(comb(value, 2) for value in nij)
    a_sum = sum(comb(len(value), 2) for value in left_groups.values())
    b_sum = sum(comb(len(value), 2) for value in right_groups.values())
    total = comb(len(labels), 2)
    expected = (a_sum * b_sum / total) if total else 0.0
    denominator = 0.5 * (a_sum + b_sum) - expected
    return (nij_sum - expected) / denominator if denominator else 1.0


def partition_consistency(prediction, actual_vector, eligible):
    predicted = {handle: prediction["candidates"][handle] for handle in eligible}
    actual = {handle: actual_vector[handle] for handle in eligible}
    # Unavailable/unassessed is not a semantic block. Never obtain a high ARI
    # from two collapsed unknown partitions or invent actual data from prose.
    comparable = [handle for handle in eligible if all(
        value[handle].get('availability') == 'observable'
        and value[handle].get('signature')
        and value[handle]['signature'] not in NO_USABLE_CUE
        for value in (predicted, actual))]
    predicted_groups = partition_groups(predicted, comparable)
    actual_groups = partition_groups(actual, comparable)
    informative = (len(predicted_groups) > 1 or len(actual_groups) > 1)
    assessable = len(comparable) >= 2
    return {
        "n": len(eligible),
        "n_comparable": len(comparable),
        "coverage": len(comparable) / len(eligible) if eligible else 0.0,
        "assessable": assessable,
        "informative": informative,
        "reason": None if assessable else 'fewer_than_two_observable_candidate_pairs',
        "predicted_entropy": partition_entropy(predicted_groups) if assessable else None,
        "actual_entropy": partition_entropy(actual_groups) if assessable else None,
        "adjusted_rand_index": adjusted_rand_index(predicted, actual, comparable)
        if assessable else None,
        "predicted_groups": {"|".join(key): list(values)
                             for key, values in predicted_groups.items()},
        "actual_groups": {"|".join(key): list(values)
                           for key, values in actual_groups.items()},
        "observable_exact_matches": sum(
            predicted[handle].get("availability") == "observable"
            and actual[handle].get("availability") == "observable"
            and " ".join(predicted[handle]["signature"].casefold().split()) ==
            " ".join(actual[handle]["signature"].casefold().split())
            for handle in comparable),
    }


def score_multiway_partition(prediction, eligible):
    """Predicted candidate-partition entropy; never Bayesian identity gain.

    Unknown and abstained candidates can join any block. The conservative
    minimum is obtained by assigning every unavailable value to the largest
    observable block. This cannot reward missingness. Receipts do not update
    candidate states here; that belongs to the separate candidate-state
    component. No candidate is eliminated by this function.
    """
    active = list(eligible)
    if not active or len(set(active)) != len(active):
        raise ValueError('Expected distinct nonempty eligible candidates')
    groups = partition_groups(prediction['candidates'], active)
    lower = raw = 0.0
    observed = 0
    sizes = defaultdict(int)
    missing = 0
    for handle in active:
        entry = prediction['candidates'][handle]
        if (entry['availability'] == 'observable' and
                entry['signature'] not in NO_USABLE_CUE):
            sizes[_partition_key(entry)] += 1
            observed += 1
        else:
            missing += 1
    counts = sorted(sizes.values(), reverse=True)
    if counts:
        raw = _entropy_counts(counts)
        counts[0] += missing
        lower = _entropy_counts(counts)
    return {
        'question_id': prediction['question_id'],
        'score_name': 'predicted_partition_entropy_lower_bound_bits',
        'score_bits': lower,
        'observable_partition_entropy_bits': raw,
        'observable_candidates': observed,
        'unavailable_candidates': len(active) - observed,
        'eligible': active,
        'groups': {'|'.join(key): list(handles) for key, handles in groups.items()},
        'history_used_for_candidate_update': False,
        'identity_information_gain': False,
    }


def choose_question_multiway(predictions, eligible):
    """Select by predicted multiway partition entropy, not identity gain."""
    diagnostics = [score_multiway_partition(prediction, eligible)
                   for prediction in predictions]
    positive = [item for item in diagnostics if item['score_bits'] > 0]
    best = max(positive, key=lambda item: (item['score_bits'],
                                           -item['observable_candidates'],
                                           item['question_id'])) if positive else None
    return {
        'selected_question_id': best['question_id'] if best else None,
        'diagnostics': diagnostics,
        'score_name': 'predicted_partition_entropy_lower_bound_bits',
        'identity_information_gain': False,
    }


def _entropy_counts(counts):
    return partition_entropy({str(i): range(count) for i, count in enumerate(counts)})
