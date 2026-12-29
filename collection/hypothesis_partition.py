"""Experimental Top-10 observation contracts and conservative question scores.

The Reader returns an A-J observation vector, not one oracle answer selecting
a hypothesis block. These diagnostics are not Bayesian information gain.
"""

from collections import Counter
from copy import deepcopy
from math import log2


LABELS = tuple('ABCDEFGHIJ')
PREDICTED = {'observable', 'unknown', 'predictor_abstain'}
ACTUAL = {'observable', 'unknown', 'not_assessed', 'not_comparable'}
NO_USABLE_CUE = {'no_identifiable_cue', 'missing_or_unknown', '__unknown__'}


def _entry(value, allowed, *, original_ids=None):
    if not isinstance(value, dict) or value.get('availability') not in allowed:
        raise ValueError('Invalid observation entry or availability')
    availability = value['availability']
    signature = value.get('signature')
    if availability == 'observable':
        if not isinstance(signature, str) or not signature.strip():
            raise ValueError('An observable signature must be nonempty text')
        signature = ' '.join(signature.casefold().split())
    elif signature is not None:
        raise ValueError('Unavailable observations cannot have signatures')
    result = {'availability': availability, 'signature': signature}
    if original_ids is None and 'basis' in value:
        basis = value['basis']
        if not isinstance(basis, str) or not basis.strip():
            raise ValueError('Prediction basis must be nonempty text')
        result['basis'] = basis.strip()
    if original_ids is not None:
        refs = value.get('refs')
        if (not isinstance(refs, list)
                or any(not isinstance(ref, str) for ref in refs)
                or len(refs) != len(set(refs))):
            raise ValueError('Reader signatures need unique reference IDs')
        if any(not isinstance(ref, str) or ref not in original_ids for ref in refs):
            raise ValueError('Reader cited a record not supplied for this entity')
        if availability == 'observable' and not refs:
            raise ValueError('Every observed signature needs an original reference')
        result['refs'] = refs
    return result


def validate_prediction(prediction, labels=LABELS):
    """Validate a pre-acquisition prediction for exactly SRC and A-J."""
    if (not isinstance(prediction, dict)
            or not isinstance(prediction.get('question_id'), str)
            or not prediction['question_id'].strip()):
        raise ValueError('Prediction needs a question_id')
    candidates = prediction.get('candidates')
    if not isinstance(candidates, dict) or set(candidates) != set(labels):
        raise ValueError('Prediction must cover every candidate exactly once')
    return {'question_id': prediction['question_id'],
            'source': _entry(prediction.get('source'), PREDICTED),
            'candidates': {label: _entry(candidates[label], PREDICTED)
                           for label in labels}}


def validate_reader_vector(vector, records, labels=LABELS):
    """Validate actual A-J signatures; detailed narratives may remain capped at 3."""
    handles = ('SRC',) + tuple(labels)
    if not isinstance(vector, dict) or set(vector) != set(handles):
        raise ValueError('Reader vector must cover SRC and every candidate')
    if not isinstance(records, dict) or set(records) != set(handles):
        raise ValueError('Original records must cover SRC and every candidate')
    return {handle: _entry(vector[handle], ACTUAL,
                           original_ids={row['id'] for row in records[handle]})
            for handle in handles}


def _entropy(counts):
    total = sum(counts)
    return (-sum((count / total) * log2(count / total)
                 for count in counts if count)) if total else 0.0


def score_prediction(prediction, eligible, labels=LABELS):
    """Score only currently eligible candidates, with SRC as the fact anchor.

    raw_partition_bits is diagnostic diversity. Selection uses the minimum
    binary fact-split entropy over every assignment of unknown observations.
    Identical facts do not establish identity; unequal facts are not automatic
    contradictions. Cross-language equivalence must be resolved upstream.
    """
    prediction = validate_prediction(prediction, labels)
    active_set = set(eligible)
    active = tuple(label for label in labels if label in active_set)
    if not active or active_set - set(labels):
        raise ValueError('Eligible candidates must be a nonempty label subset')
    source = prediction['source']
    if (source['availability'] != 'observable'
            or source['signature'] in NO_USABLE_CUE):
        return {'question_id': prediction['question_id'], 'scorable': False,
                'reason': 'source_not_predictable', 'eligible': list(active)}
    if any(prediction['candidates'][label]['availability'] == 'predictor_abstain'
           for label in active):
        return {'question_id': prediction['question_id'], 'scorable': False,
                'reason': 'predictor_abstained', 'eligible': list(active)}
    raw = Counter()
    matches = differences = unknown = 0
    for label in active:
        item = prediction['candidates'][label]
        signature = item['signature']
        raw[signature if signature is not None else ('unknown',)] += 1
        if item['availability'] == 'unknown' or signature in NO_USABLE_CUE:
            unknown += 1
        elif signature == source['signature']:
            matches += 1
        else:
            differences += 1
    lower_bound = min(_entropy((matches + k, differences + unknown - k))
                      for k in range(unknown + 1))
    return {'question_id': prediction['question_id'], 'scorable': True,
            'eligible': list(active), 'raw_partition_bits': _entropy(raw.values()),
            'source_split_lower_bound_bits': lower_bound,
            'source_matches': matches, 'different_signatures': differences,
            'unknown_signatures': unknown}


def choose_question(predictions, eligible, labels=LABELS):
    """Experimental selector; return None instead of inventing a positive gain."""
    diagnostics = [score_prediction(p, eligible, labels) for p in predictions]
    ids = [item['question_id'] for item in diagnostics]
    if len(ids) != len(set(ids)):
        raise ValueError('Question IDs must be unique')
    positive = [item for item in diagnostics if item['scorable']
                and item['source_split_lower_bound_bits'] > 0]
    best = min(positive, key=lambda item: (-item['source_split_lower_bound_bits'],
                                           item['question_id'])) if positive else None
    return {'selected_question_id': best['question_id'] if best else None,
            'diagnostics': diagnostics}


def run_trial(questions, predictor, reader, eligible_from_history,
              *, labels=LABELS, budget=2):
    """Run the opt-in protocol with injected model and Reader callbacks.

    predictor(available_questions, history, eligible) returns one prediction
    per available question. reader(question) returns (vector, original_records).
    eligible_from_history(history) is the *separate* candidate-state interface.
    No labels or gold answers are read by this orchestrator.
    """
    if budget < 0 or len(set(labels)) != len(labels):
        raise ValueError('Invalid budget or candidate labels')
    by_id = {q['question_id']: q for q in questions}
    if len(by_id) != len(questions):
        raise ValueError('Question IDs must be unique')
    history = []
    used_modalities = set()
    rounds = []
    stop_reason = 'budget_exhausted'
    for _ in range(budget):
        eligible = tuple(eligible_from_history(deepcopy(history)))
        if not eligible:
            stop_reason = 'no_eligible_candidates'
            break
        available = [q for q in questions
                     if q['question_id'] not in {r['question_id'] for r in history}
                     and q['modality'] not in used_modalities]
        if not available:
            stop_reason = 'no_available_questions'
            break
        predictions = predictor(deepcopy(available), deepcopy(history), eligible)
        if not isinstance(predictions, list) or any(not isinstance(p, dict) for p in predictions) or {
                p.get('question_id') for p in predictions} != {
                q['question_id'] for q in available} or len(predictions) != len(available):
            raise ValueError('Predictor must return one result per available question')
        selection = choose_question(predictions, eligible, labels)
        selected_id = selection['selected_question_id']
        if selected_id is None:
            stop_reason = 'no_positive_source_split'
            break
        question = by_id[selected_id]
        vector, records = reader(deepcopy(question))
        validated = validate_reader_vector(vector, records, labels)
        round_result = {'question_id': selected_id, 'modality': question['modality'],
                        'eligible_before': list(eligible),
                        'prediction_scores': selection['diagnostics'],
                        'actual_observation_vector': validated}
        history.append(round_result)
        rounds.append(round_result)
        used_modalities.add(question['modality'])
    return {'rounds': rounds, 'stop_reason': stop_reason,
            'executed_questions': [r['question_id'] for r in rounds]}
