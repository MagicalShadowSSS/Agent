"""Model-facing contracts for the sequential EVSI pilot."""
from __future__ import annotations

from copy import deepcopy
import re

from hypothesis_partition import LABELS
from evsi import validate_mn


OBSERVATIONS = ("Support", "Conflict", "Unknown")
HANDLES = ("SRC",) + tuple(LABELS)
PROBABILITY_TRIPLES = tuple(
    f"{support},{conflict},{100 - support - conflict}"
    for support in range(0, 101, 5)
    for conflict in range(0, 101 - support, 5)
)

MAX_GENERATED_QUESTIONS_PER_MODALITY = 3
MODALITIES = ("attribute", "relation", "visual")
COMPARABILITY_CODES = {
    "D": "direct_comparable",
    "N": "no_comparable_evidence",
    "A": "ambiguous_or_low_quality",
    "S": "shared_or_nonunique_cue",
}
QUERY_KINDS = {
    "attribute": "attribute_predicate_value",
    "relation": "relation_predicate_direction_neighbor",
    "visual": "visual_feature",
}


def generated_query_key(modality, query):
    def normalized(value):
        return ' '.join(str(value or '').casefold().split())

    parts = [modality, normalized(query.get('kind')), normalized(query.get('focus'))]
    if modality == 'relation':
        parts.extend((normalized(query.get('direction')), normalized(query.get('neighbor'))))
    return tuple(parts)


def mn_predictor_schema(questions):
    """Every question has M/N distributions for the ten candidate handles."""
    candidate = {
        "type": "object",
        "properties": {
            # A categorical wire encoding guarantees normalization without
            # asking the model to generate prose for every candidate.
            "O": {"type": "string", "enum": list(COMPARABILITY_CODES)},
            "M": {"type": "string", "enum": list(PROBABILITY_TRIPLES)},
            "N": {"type": "string", "enum": list(PROBABILITY_TRIPLES)},
        },
        "required": ["O", "M", "N"], "additionalProperties": False,
    }
    return {"type": "object", "properties": {
        q["question_id"]: {"type": "object", "properties": {
            "observability": {"type": "string", "maxLength": 200},
            "candidate_predictions": {"type": "object", "properties": {
                h: candidate for h in LABELS},
                "required": list(LABELS), "additionalProperties": False},
        }, "required": ["observability", "candidate_predictions"], "additionalProperties": False}
        for q in questions}, "required": [q["question_id"] for q in questions],
        "additionalProperties": False}


def validate_question_limit(value):
    if type(value) is not int or value < 1:
        raise ValueError('Questions per modality must be a positive integer')
    return value


def mn_question_generation_schema(modality, max_questions=MAX_GENERATED_QUESTIONS_PER_MODALITY):
    """Schema for one modality-scoped question-generation/Predictor call.

    The model proposes up to the configured number of executable questions from the current
    modality evidence.  There is deliberately no question-ID or target-ref
    enum: questions are generated from the preview and query focus, then the
    Reader retrieves matching original records.
    """
    validate_question_limit(max_questions)
    if modality not in MODALITIES:
        raise ValueError("Question generation requires one known modality")
    query_properties = {
        "kind": {"type": "string", "enum": [QUERY_KINDS[modality]]},
        "focus": {"type": "string", "minLength": 1, "maxLength": 160},
    }
    query_required = ["kind", "focus"]
    if modality == "relation":
        query_properties.update({
            "direction": {"type": "string", "enum": ["incoming", "outgoing", "any"]},
            "neighbor": {"type": "string", "maxLength": 120},
        })
        query_required.extend(["direction", "neighbor"])
    item = {
        "type": "object",
        "properties": {
            # Keep the constrained-decoder schema regex-free; interegular does
            # not support anchors. The decoder applies the same lexical check
            # after generation.
            "question_id": {"type": "string", "minLength": 2, "maxLength": 64},
            "modality": {"type": "string", "enum": [modality]},
            "question": {"type": "string", "minLength": 1, "maxLength": 240},
            "priority_candidates": {"type": "array", "items": {"type": "string", "enum": list(LABELS)},
                                    "minItems": 1, "maxItems": 4, "uniqueItems": True},
            "m_n_basis": {"type": "string", "minLength": 1, "maxLength": 120},
            "query": {"type": "object", "properties": query_properties,
                      "required": query_required, "additionalProperties": False},
            "observability": {"type": "string", "maxLength": 120},
            "candidate_predictions": {"type": "object", "properties": {
                h: {"type": "object", "properties": {
                    "O": {"type": "string", "enum": list(COMPARABILITY_CODES)},
                    "M": {"type": "string", "enum": list(PROBABILITY_TRIPLES)},
                    "N": {"type": "string", "enum": list(PROBABILITY_TRIPLES)},
                }, "required": ["O", "M", "N"], "additionalProperties": False}
                for h in LABELS}, "required": list(LABELS),
                "additionalProperties": False},
        },
        "required": ["question_id", "modality", "question", "priority_candidates",
                     "m_n_basis", "query", "observability", "candidate_predictions"],
        "additionalProperties": False,
    }
    return {"type": "object", "properties": {
        "questions": {"type": "array", "minItems": 0,
        "maxItems": max_questions,
                      "items": item},
    }, "required": ["questions"], "additionalProperties": False}


def decode_mn_question_generation(output, modality,
                                  max_questions=MAX_GENERATED_QUESTIONS_PER_MODALITY,
                                  id_prefix=None, used_ids=(), compact_rows=False,
                                  likelihood_pairs=False):
    """Decode generated questions without changing the M/N validation rules.

    IDs are model-generated labels only; the runner namespaces accepted IDs by
    round so they are unique even when a model repeats a local label. Invalid
    items are returned as diagnostics and cannot enter EVSI.
    """
    validate_question_limit(max_questions)
    if not isinstance(output, dict) or set(output) != {"questions"}:
        raise ValueError("Question generator must return exactly a questions array")
    if not isinstance(output["questions"], list):
        raise ValueError("Generated questions must be a list")
    valid, invalid, duplicates = [], [], []
    seen = set()
    seen_query_keys = set()
    for index, item in enumerate(output["questions"]):
        qid = item.get("question_id") if isinstance(item, dict) else None
        if not isinstance(item, dict):
            invalid.append({"question_id": f"<item:{index}>", "reason": "item_not_object"})
            continue
        if qid in seen:
            duplicates.append(qid)
            invalid.append({"question_id": qid or f"<item:{index}>",
                            "reason": "duplicate_question_id"})
            continue
        if not isinstance(qid, str) or not qid.strip():
            invalid.append({"question_id": f"<item:{index}>",
                            "reason": "missing_question_id"})
            continue
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.:-]{1,63}", qid):
            invalid.append({"question_id": qid, "reason": "invalid_question_id"})
            continue
        seen.add(qid)
        if item.get("modality") != modality:
            invalid.append({"question_id": qid, "reason": "modality_mismatch"})
            continue
        query = item.get("query")
        if (not isinstance(query, dict) or query.get("kind") != QUERY_KINDS[modality]
                or not isinstance(query.get("focus"), str)
                or not query["focus"].strip()):
            invalid.append({"question_id": qid, "reason": "invalid_structured_query"})
            continue
        if modality == "relation" and query.get("direction") not in {"incoming", "outgoing", "any"}:
            invalid.append({"question_id": qid, "reason": "invalid_relation_direction"})
            continue
        query_key = generated_query_key(modality, query)
        if query_key in seen_query_keys:
            invalid.append({"question_id": qid, "reason": "duplicate_query_focus"})
            continue
        seen_query_keys.add(query_key)
        try:
            priority_candidates = item.get("priority_candidates")
            if (not isinstance(priority_candidates, list) or (not priority_candidates and not compact_rows)
                    or len(priority_candidates) > 4
                    or len(set(priority_candidates)) != len(priority_candidates)
                    or not set(priority_candidates) <= set(LABELS)):
                raise ValueError("invalid_priority_candidates")
            m_n_basis = item.get("m_n_basis")
            if not isinstance(m_n_basis, str) or not m_n_basis.strip():
                raise ValueError("missing_m_n_basis")
            runtime_id = qid
            if id_prefix:
                runtime_id = f"{id_prefix}.{len(valid) + 1}"
            if runtime_id in used_ids:
                invalid.append({"question_id": qid, "reason": "duplicate_runtime_question_id"})
                continue
            row = {"question_id": runtime_id,
                   "candidate_predictions": item["candidate_predictions"],
                   "observability": item["observability"],
                   "priority_candidates": list(priority_candidates),
                   "m_n_basis": m_n_basis,
                   "modality": modality,
                   "generated_question": item["question"],
                   "generated_query": query,
                   "generated_question_id": qid}
            for handle in LABELS:
                evidence = row["candidate_predictions"].get(handle, {})
                if likelihood_pairs and set(evidence) == {"M", "N"}:
                    continue
                if set(evidence) != {"O", "M", "N"} or evidence["O"] not in COMPARABILITY_CODES:
                    raise ValueError(f"{handle}: expected compact O/M/N fields")
            # Reuse the original validator exactly; M/N semantics and the
            # factorized EVSI input remain unchanged.
            converted = deepcopy(row)
            for prediction in converted["candidate_predictions"].values():
                for branch in ("M", "N"):
                    encoded = prediction[branch]
                    if encoded not in PROBABILITY_TRIPLES:
                        raise ValueError("invalid_probability_triple")
                    prediction[branch] = [int(v) / 100 for v in encoded.split(",")]
            if not likelihood_pairs:
                _validate_n_unknown_floor(converted["candidate_predictions"])
            validate_mn(converted, LABELS)
            valid.append({"question": {
                                        "question_id": runtime_id,
                                        "generated_question_id": qid,
                                        "modality": modality,
                                        "question": item["question"],
                                        "priority_candidates": list(priority_candidates),
                                        "m_n_basis": m_n_basis,
                                        "query": deepcopy(query),
                                        "generated": True},
                          "prediction": converted})
        except (ValueError, KeyError, TypeError) as exc:
            invalid.append({"question_id": qid, "reason": str(exc)})
    if len(output["questions"]) > max_questions:
        invalid.append({"question_id": "<batch>", "reason": "too_many_questions"})
        valid = valid[:max_questions]
    return {"valid": valid, "invalid": invalid, "duplicates": duplicates,
            "requested": len(output["questions"]), "valid_count": len(valid)}


def decode_questions_without_mn(output, modality, max_questions=MAX_GENERATED_QUESTIONS_PER_MODALITY,
                               id_prefix=None, used_ids=()):
    """Validate free executable questions without inventing any likelihoods."""
    validate_question_limit(max_questions)
    if not isinstance(output, dict) or set(output) != {'questions'}:
        raise ValueError('Expected exactly questions')
    items = output['questions']
    if not isinstance(items, list) or len(items) > max_questions:
        raise ValueError('Question quota exceeded')
    valid, invalid, seen = [], [], set()
    for index, item in enumerate(items):
        qid = f'{id_prefix}.{index + 1}'
        query = item.get('query', {}) if isinstance(item, dict) else {}
        if (not isinstance(item, dict) or not isinstance(item.get('question'), str)
                or not item['question'].strip() or not isinstance(query, dict)
                or not isinstance(query.get('focus'), str) or not query['focus'].strip()
                or (modality == 'relation' and query.get('direction') not in
                    {'incoming', 'outgoing', 'any'})):
            invalid.append({'question_id': qid, 'reason': 'invalid_structured_question'})
            continue
        query = {'kind': QUERY_KINDS[modality], **query}
        key = generated_query_key(modality, query)
        if key in seen or qid in used_ids:
            invalid.append({'question_id': qid, 'reason': 'duplicate_query_focus'})
            continue
        seen.add(key)
        question = {'question_id': qid, 'modality': modality,
                    'question': item['question'], 'query': query, 'generated': True,
                    'observability': item.get('observability', '')}
        # Metadata only, never a fabricated uniform or model M/N distribution.
        valid.append({'question': question,
                      'prediction': {'question_id': qid, 'modality': modality}})
    return {'valid': valid, 'invalid': invalid, 'duplicates': [],
            'requested': len(items), 'valid_count': len(valid)}


def decode_mn_predictions(output, questions):
    if not isinstance(output, dict):
        raise ValueError("M/N predictor output must be an object")
    expected = {q["question_id"] for q in questions}
    if set(output) != expected:
        raise ValueError("M/N predictor must cover exactly the question batch")
    decoded = []
    for question in questions:
        row = deepcopy(output[question["question_id"]])
        row["question_id"] = question["question_id"]
        for item in row["candidate_predictions"].values():
            for branch in ("M", "N"):
                encoded = item[branch]
                if isinstance(encoded, str):
                    if encoded not in PROBABILITY_TRIPLES:
                        raise ValueError("Invalid categorical probability triple")
                    item[branch] = [int(value) / 100 for value in encoded.split(",")]
        for handle in LABELS:
            evidence = row["candidate_predictions"][handle]
            if set(evidence) != {"O", "M", "N"} or evidence["O"] not in COMPARABILITY_CODES:
                raise ValueError(f"{handle}: expected compact O/M/N fields")
        _validate_n_unknown_floor(row["candidate_predictions"])
        validate_mn(row, LABELS)
        row["modality"] = question["modality"]
        decoded.append(row)
    return decoded


def _validate_n_unknown_floor(candidate_predictions):
    """Keep the existing Unknown safeguard with a compact observability code."""
    for handle, evidence in candidate_predictions.items():
        n_values = evidence["N"]
        comparability = COMPARABILITY_CODES[evidence["O"]]
        if (comparability in {"no_comparable_evidence", "ambiguous_or_low_quality"}
                and n_values[2] == 0 and max(n_values) >= .95):
            raise ValueError(f"{handle}: non-comparable evidence has zero N Unknown")


def joint_reader_schema(question, records=None):
    def entry(handle):
        allowed = [row["id"] for owner in (("SRC", handle) if handle != "SRC" else ("SRC",))
                   for row in (records or {}).get(owner, [])]
        if handle == "SRC" and question.get("modality") != "visual":
            target_ref = question.get("target_ref")
            if target_ref in allowed:
                allowed = [target_ref]
        return {
            "type": "object",
            "properties": {
                "status": {"type": "string", "enum": list(OBSERVATIONS)},
                "signature": {"type": ["string", "null"], "maxLength": 240},
                "evidence_refs": {"type": "array", "items":
                                  {"type": "string", "enum": allowed} if allowed else {"type": "string"},
                                  "uniqueItems": True, "maxItems": 3 if allowed or records is None else 0},
            },
            "required": ["status", "signature", "evidence_refs"],
            "additionalProperties": False,
        }
    return {"type": "object", "properties": {
        "question_id": {"type": "string", "enum": [question["question_id"]]},
        "source_observation": entry("SRC"),
        "candidate_observations": {"type": "object", "properties": {
            h: entry(h) for h in LABELS}, "required": list(LABELS),
            "additionalProperties": False},
    }, "required": ["question_id", "source_observation", "candidate_observations"],
        "additionalProperties": False}


def compact_joint_reader_schema(question, records=None):
    """Short wire names; the existing owner-specific evidence schema is reused."""
    original = joint_reader_schema(question, records)

    def short_entry(entry):
        props = entry['properties']
        refs = deepcopy(props['evidence_refs'])
        # Repeated citations carry no additional evidence. The compact wire
        # accepts them and the deterministic expansion removes duplicates
        # before the unchanged owner validator runs.
        refs.pop('uniqueItems', None)
        return {'type': 'object', 'properties': {
            's': props['status'], 'v': props['signature'], 'r': refs},
            'required': ['s', 'v', 'r'], 'additionalProperties': False}

    return {'type': 'object', 'properties': {
        'q': original['properties']['question_id'],
        'o': {'type': 'object', 'properties': {
            'SRC': short_entry(original['properties']['source_observation']),
            **{h: short_entry(original['properties']['candidate_observations']['properties'][h])
               for h in LABELS}},
              'required': list(HANDLES), 'additionalProperties': False}},
        'required': ['q', 'o'], 'additionalProperties': False}


def reference_set_reader_schema(question, records):
    """Verbose wire unchanged; duplicate references have set semantics.

    Native generation already ignores uniqueItems. Validate membership/shape
    here, canonicalize exact duplicates, then run the unchanged strict owner,
    target, status and signature validation in normalize_joint_reader.
    """
    schema = joint_reader_schema(question, records)
    entries = [schema['properties']['source_observation']]
    entries += list(schema['properties']['candidate_observations']['properties'].values())
    for entry in entries:
        entry['properties']['evidence_refs'].pop('uniqueItems', None)
    return schema


def fact_first_reader_schema(schema):
    """Serialize each cited fact before its classification, without new fields.

    The conditional observation labels, allowed references and downstream
    normalization remain exactly those of the supplied verbose schema.
    """
    schema = deepcopy(schema)
    entries = [schema['properties']['source_observation']]
    entries += list(schema['properties']['candidate_observations']['properties'].values())
    for entry in entries:
        props = entry['properties']
        entry['properties'] = {key: props[key] for key in (
            'signature', 'evidence_refs', 'status')}
        entry['required'] = ['signature', 'evidence_refs', 'status']
    return schema


def missing_modality_reader_schema(schema, records):
    """A candidate with no supplied modality record can only abstain.

    This enforces the existing missing-evidence contract before generation;
    it never reclassifies a factual observation or fabricates a citation.
    """
    schema = deepcopy(schema)
    root = schema['properties']
    if 'candidate_observations' in root:
        entries = root['candidate_observations']['properties']
        status,signature,refs = 'status','signature','evidence_refs'
    else:
        entries = root['o']['properties']
        status,signature,refs = 's','v','r'
    for h in LABELS:
        if records.get(h):
            continue
        props = entries[h]['properties']
        props[status] = {'type':'string','enum':['Unknown']}
        props[signature] = {'type':'null'}
        props[refs] = {'type':'array','items':{'type':'string'},'minItems':0,'maxItems':0}
    return schema


def cited_original_records(output, records):
    """Return only already-acquired originals cited by valid observations.

    This never looks up hidden records or turns an invalid/Unknown observation
    into new evidence. The row content lets downstream LLMs check a Reader's
    interpretation rather than relying on its signature alone.
    """
    if not (output.get('valid') and output.get('source_available')):
        return {}
    observations = {'SRC': output.get('source_observation', {}),
                    **output.get('candidate_observations', {})}
    invalid = set(output.get('invalid_handles', []))
    cited = {}
    for owner in HANDLES:
        observation = observations.get(owner, {})
        if owner in invalid or observation.get('status') not in {'Support', 'Conflict'}:
            continue
        allowed = set(observation.get('evidence_refs', []))
        rows = [deepcopy(row) for row in records.get(owner, [])
                if row['id'] in allowed and row['id'].startswith(owner + '.')]
        if rows:
            cited[owner] = rows
    return cited


def canonicalize_joint_reader_refs(result):
    """Remove identical refs only; never add facts, refs, statuses or owners."""
    result = deepcopy(result)
    entries = [('SRC', result['source_observation'])]
    entries += list(result['candidate_observations'].items())
    audit = []
    for owner, entry in entries:
        refs = entry.get('evidence_refs')
        if not isinstance(refs, list) or not all(isinstance(ref, str) for ref in refs):
            raise ValueError('Reference normalization requires a list of strings')
        unique = list(dict.fromkeys(refs))
        if unique != refs:
            audit.append({'handle': owner, 'original_refs': refs, 'unique_refs': unique})
            entry['evidence_refs'] = unique
    return result, audit


def expand_compact_joint_reader(result):
    """Convert only wire keys; leave status, signatures and refs untouched."""
    if not isinstance(result, dict) or set(result) != {'q', 'o'}:
        raise ValueError('Compact Reader must return q and o')
    observations = result['o']
    if not isinstance(observations, dict) or set(observations) != set(HANDLES):
        raise ValueError('Compact Reader must cover SRC and all A-J')

    def expand(item):
        if not isinstance(item, dict) or set(item) != {'s', 'v', 'r'}:
            raise ValueError('Compact Reader entry must contain s/v/r')
        refs = list(dict.fromkeys(item['r']))
        return {'status': item['s'], 'signature': item['v'],
                'evidence_refs': refs}

    return {'question_id': result['q'],
            'source_observation': expand(observations['SRC']),
            'candidate_observations': {h: expand(observations[h]) for h in LABELS}}


def normalize_joint_reader(result, question, records):
    if result.get("question_id") != question["question_id"]:
        raise ValueError("joint Reader question_id mismatch")
    source = result.get("source_observation")
    candidates = result.get("candidate_observations")
    if not isinstance(source, dict) or not isinstance(candidates, dict) \
            or set(candidates) != set(LABELS):
        raise ValueError("joint Reader must cover source and every candidate")
    normalized, invalid_handles = {}, []
    for handle, observation in [("SRC", source), *[(h, candidates[h]) for h in LABELS]]:
        own = {row["id"] for row in records.get(handle, [])}
        supplied = own | {row["id"] for row in records.get("SRC", [])}
        status = observation.get("status")
        signature = observation.get("signature")
        refs = observation.get("evidence_refs")
        refs_valid = (isinstance(refs, list) and all(isinstance(ref, str) for ref in refs)
                      and len(refs) == len(set(refs)) and bool(own.intersection(refs))
                      and all(ref in supplied for ref in refs))
        if status not in OBSERVATIONS:
            raise ValueError("invalid joint observation status")
        if status != "Unknown" and (not refs_valid or not isinstance(signature, str) or not signature.strip()):
            invalid_handles.append(handle)
        # A hallucinated or unavailable evidence ID means the model had no
        # observable basis for this handle; preserve the rest of the receipt.
        if status == "Unknown" or not refs_valid or not isinstance(signature, str) or not signature.strip():
            status = "Unknown"
            signature = None
            refs = []
        normalized[handle] = {
            "status": status, "signature": signature,
            "evidence_refs": refs,
        }
    source_refs = normalized["SRC"]["evidence_refs"]
    if question.get("modality") == "visual":
        source_target = "SRC.image.full"
        source_available = (normalized["SRC"]["status"] == "Support"
                            and source_target in source_refs)
    elif question.get("target_ref"):
        source_available = (normalized["SRC"]["status"] == "Support"
                            and question["target_ref"] in source_refs)
    else:
        # Freely generated attribute/relation queries have no pre-existing
        # target_ref. Any owner-correct SRC citation is an executable source
        # observation; the query focus is recorded in the receipt.
        source_available = (normalized["SRC"]["status"] == "Support"
                            and bool(source_refs))
    if not source_available:
        normalized = {h: {"status": "Unknown", "signature": None, "evidence_refs": []}
                      for h in HANDLES}
    return {"question_id": question["question_id"], "valid": True,
            "source_available": source_available,
            "invalid_handles": invalid_handles,
            "source_observation": normalized["SRC"],
            "candidate_observations": {h: normalized[h] for h in LABELS}}


def observations_to_categories(result):
    """Map Reader categories to 0/1/2 for the M/N update."""
    mapping = {"Support": 0, "Conflict": 1, "Unknown": 2}
    return {h: mapping[result["candidate_observations"][h]["status"]]
            for h in LABELS}

