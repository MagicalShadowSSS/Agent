"""Schema and evidence adapters for an opt-in local-model partition pilot."""
from copy import deepcopy
import json

from hypothesis_partition import LABELS, validate_prediction, validate_reader_vector
from partition_v2_contracts import (
    candidate_validation_schema, modality_ref_allowed,
    normalize_candidate_validation, normalize_source_receipt,
    source_receipt_schema,
)

HANDLES = ('SRC',) + LABELS
UNKNOWN = '__unknown__'
# One Reader page is deliberately bounded per entity. Retrieval still searches
# the complete original index, while the audit records whether this context
# page was truncated.
GENERATED_RETRIEVAL_MAX_ROWS = 24


def _source_relation_matches_query(row, query):
    """Require a generated relation's SRC anchor to match its whole query.

    Lexical retrieval ranks rows by partial overlap. A matching predicate alone
    must not turn a query about a different neighbor into an observed SRC fact.
    The neighbor is the SRC-side original literal; cross-language comparison
    against candidates is left to the Reader.
    """
    from unified_agent.modality_agents import tokens

    direction = {'incoming': 'in', 'outgoing': 'out'}.get(query.get('direction'))
    if direction and row.get('direction') != direction:
        return False
    structural = {'in', 'out', 'incoming', 'outgoing', 'any', 'relation',
                  'predicate', 'neighbor', 'src', 'entity', 'record'}
    predicate_terms = set(tokens(query.get('focus') or '')) - structural
    if not predicate_terms or not predicate_terms.intersection(
            tokens(row.get('predicate') or '')):
        return False
    neighbor = str(query.get('neighbor') or '').strip()
    generic_neighbor = {'', 'any', 'none', 'unknown', 'unspecified',
                        'person', 'entity', 'object', 'location', 'place',
                        'city', 'country', 'region', 'state', 'organisation',
                        'organization', 'group'}
    if (neighbor.casefold() in generic_neighbor
            or set(tokens(neighbor)) == predicate_terms):
        return True
    neighbor_terms = set(tokens(neighbor))
    return bool(neighbor_terms) and neighbor_terms.issubset(
        set(tokens(row.get('neighbor') or '')))


def obj(fields):
    return {'type': 'object', 'properties': fields, 'required': list(fields),
            'additionalProperties': False}


def visible_ids(preview, acquired=()):
    ids = {h: {h + '.name', h + '.record'} for h in HANDLES}
    for h in HANDLES:
        for field in ('attributes', 'relations', 'images'):
            ids[h].update(row['id'] for row in preview[h].get(field, []))
        for acquisition in acquired:
            ids[h].update(row['id'] for row in acquisition['records'].get(h, []))
    return {h: sorted(values) for h, values in ids.items()}


def predictor_schema(questions, refs):
    """Fixed question and entity keys prevent duplicate/missing predictions."""
    entries = {}
    for h in HANDLES:
        # Avoid three overlapping object parsers per entity. Semantic
        # availability/ref consistency is still checked after decoding.
        entries[h] = obj({
            'signature': {'anyOf': [
                {'type': 'string', 'minLength': 1, 'maxLength': 100},
                {'type': 'null'}]},
            'ref': {'type': 'string', 'enum': [''] + refs[h]},
        })
    return obj({q['question_id']: obj(entries) for q in questions})


def decode_predictions(output, questions, refs):
    expected = {q['question_id'] for q in questions}
    if not isinstance(output, dict) or set(output) != expected:
        raise ValueError('Predictor must cover exactly the supplied questions')
    results = []
    for q in questions:
        row = output[q['question_id']]
        if set(row) != set(HANDLES):
            raise ValueError('Predictor must cover SRC and all A-J')
        converted = {}
        for h in HANDLES:
            signature, ref = row[h]['signature'], row[h]['ref']
            if ref and ref not in refs[h]:
                raise ValueError('Prediction cites future or other-owner evidence')
            if ref and q.get('modality') and not modality_ref_allowed(
                    h, ref, q['modality']):
                raise ValueError('Prediction cites a cross-modal evidence basis')
            if signature is None:
                availability = 'predictor_abstain'
                if ref:
                    raise ValueError('Abstention must not claim a factual reference')
            elif signature == UNKNOWN:
                availability, signature = 'unknown', None
                if ref:
                    raise ValueError('Expected unavailable observation needs empty ref')
            else:
                availability = 'observable'
                if not ref:
                    raise ValueError('Observable prediction needs visible evidence')
            converted[h] = {'availability': availability, 'signature': signature}
            if ref:
                converted[h]['basis'] = ref
        normalized = validate_prediction({
            'question_id': q['question_id'], 'source': converted['SRC'],
            'candidates': {h: converted[h] for h in LABELS}})
        if q.get('modality'):
            normalized['modality'] = q['modality']
        results.append(normalized)
    return results


def sparse_predictor_schema(questions, refs):
    """Equivalent wire encoding: absent entity entries explicitly mean abstain."""
    def observation(handle):
        return obj({
            'signature': {'type': 'string', 'minLength': 1, 'maxLength': 100},
            'ref': {'type': 'string', 'enum': refs[handle]},
        })
    item = obj({
        'observations': {
            'type': 'object', 'properties': {h: observation(h) for h in HANDLES},
            'required': [], 'additionalProperties': False},
        'expected_unknown': {'type': 'array', 'maxItems': len(HANDLES),
                             'uniqueItems': True,
                             'items': {'type': 'string', 'enum': list(HANDLES)}},
    })
    return obj({q['question_id']: item for q in questions})


def decode_sparse_predictions(output, questions, refs):
    if not isinstance(output, dict) or set(output) != {q['question_id'] for q in questions}:
        raise ValueError('Predictor must cover exactly the supplied questions')
    expanded = {}
    for q in questions:
        qid = q['question_id']
        entries = {h: {'signature': None, 'ref': ''} for h in HANDLES}
        seen = set()
        values = output[qid]['observations']
        # Retain support for reading the previous pilot's list encoding.
        observations = ([dict(value, handle=h) for h, value in values.items()]
                        if isinstance(values, dict) else values)
        for observation in observations:
            h = observation['handle']
            if h not in HANDLES or h in seen or observation['signature'] == UNKNOWN:
                raise ValueError('Duplicate/invalid observable prediction')
            seen.add(h)
            entries[h] = {k: observation[k] for k in ('signature', 'ref')}
        for h in output[qid]['expected_unknown']:
            if h not in HANDLES or h in seen:
                raise ValueError('Overlapping/duplicate unknown prediction')
            seen.add(h)
            entries[h] = {'signature': UNKNOWN, 'ref': ''}
        expanded[qid] = entries
    return decode_predictions(expanded, questions, refs)


def prediction_batches(questions, tokenizer, output_budget=8192):
    """Evaluate all questions; only split calls to bound generated JSON size."""
    batch, estimate = [], 0
    for question in questions:
        sample = {question['question_id']: {
            h: {'signature': 'normalised observable fact ' * 3,
                'ref': h + '.attribute.preview'} for h in HANDLES}}
        cost = len(tokenizer.encode(json.dumps(sample), add_special_tokens=False))
        if batch and estimate + cost > int(output_budget * .7):
            yield batch
            batch, estimate = [], 0
        batch.append(question)
        estimate += cost
    if batch:
        yield batch


def signature_reader_schema(base, records):
    schema = deepcopy(base)
    vector = {}
    for h in HANDLES:
        ids = [r['id'] for r in records[h]]
        branches = [obj({
            'availability': {'type': 'string',
                             'enum': ['unknown', 'not_assessed', 'not_comparable']},
            'signature': {'type': 'null'},
            'refs': {'type': 'array', 'maxItems': 0, 'items': {'type': 'string'}},
        })]
        if ids:
            branches.insert(0, obj({
                'availability': {'type': 'string', 'enum': ['observable']},
                'signature': {'type': 'string', 'minLength': 1, 'maxLength': 100},
                'refs': {'type': 'array', 'minItems': 1, 'maxItems': 3,
                         'uniqueItems': True,
                         'items': {'type': 'string', 'enum': ids}},
            }))
        vector[h] = {'anyOf': branches}
    schema['properties']['observation_vector'] = obj(vector)
    schema['required'].append('observation_vector')
    return schema


def acquire_question(ev, preview, question, tokenizer):
    """Reuse the source24/tok512 record policy, preserving the selected target."""
    from bounded_originals import bound_rows
    from run_agent import explicit_relations
    role = question['modality']
    records, images = {}, []
    target = {'id': question['target_ref']}
    if role == 'visual':
        for h in HANDLES:
            records[h] = [{'id': h + '.image.full'}] if h in ev.images else []
            if h in ev.images:
                images.append((h + '.image.full', ev.images[h]))
    else:
        original = next(r for r in ev.indices['SRC', role].rows
                        if r['id'] == question['target_ref'])
        target.update({k: original[k] for k in ('predicate', 'direction')
                       if k in original})
        query = ' '.join(ev.names['SRC']) + ' ' + json.dumps(
            preview['SRC'], ensure_ascii=False)
        field = 'value' if role == 'attribute' else 'neighbor'
        for h in HANDLES:
            ranked, _ = ev.indices[h, role].search(query, len(ev.indices[h, role].rows))
            rows = [ev.public(r) for r in ranked if str(r.get(field, '')).strip()][:24]
            if h == 'SRC':
                rows = [ev.public(original)] + [
                    r for r in rows if r['id'] != question['target_ref']]
            if role == 'relation':
                explicit_relations(rows, h)
            records[h], _ = bound_rows(rows, tokenizer, 512, role, h)
        if not any(r['id'] == question['target_ref'] for r in records['SRC']):
            raise ValueError('Selected target cannot fit the actual Reader input')
    return {'TASK': {
        'verification_question': question['question'], 'verification_target': target,
        'source': {'handle': 'SRC', 'name': ev.names['SRC'], 'type': 'Entity'},
        'candidates': [{'handle': h, 'name': ev.names[h], 'type': 'Entity'} for h in LABELS],
        'instruction': ('Answer the selected question. Also return observation_vector '
                        'for SRC and A-J with factual signatures and owner-specific refs. '
                        'Do not fill gaps from names or world knowledge.')},
        'RECORDS': records}, images


def acquire_source_question(ev, question, tokenizer):
    """Build the minimal Reader input: only the selected source evidence."""
    from bounded_originals import bound_rows
    from run_agent import explicit_relations

    role = question['modality']
    records = {handle: [] for handle in HANDLES}
    images = []
    target = {'id': question['target_ref']}
    if role == 'visual':
        if 'SRC' in ev.images:
            records['SRC'] = [{'id': 'SRC.image.full'}]
            images = [('SRC.image.full', ev.images['SRC'])]
    else:
        original = next(row for row in ev.indices['SRC', role].rows
                        if row['id'] == question['target_ref'])
        target.update({key: original[key] for key in ('predicate', 'direction')
                       if key in original})
        rows = [ev.public(original)]
        if role == 'relation':
            explicit_relations(rows, 'SRC')
        records['SRC'], _ = bound_rows(rows, tokenizer, 512, role, 'SRC')
    return {
        'TASK': {
            'question_id': question['question_id'],
            'verification_question': question['question'],
            'verification_target': target,
            'source': {'handle': 'SRC', 'type': 'Entity'},
            'instruction': (
                'Return only question_id and source_observation. '
                'source_observation must contain status, signature, and '
                'evidence_refs. Do not assess candidates or identity.')},
        'RECORDS': records,
    }, images


def acquire_candidate_validation_question(ev, preview, question, tokenizer):
    """Build an independent same-modality SRC/A-J observation input.

    This path is used only by the offline Stage-C validator. Its payload is
    deliberately separate from policy-time source receipts and contains no
    entity names or candidate-state instructions.
    """
    payload, images = acquire_question(ev, preview, question, tokenizer)
    role = question['modality']
    target = payload['TASK']['verification_target']
    payload['TASK'] = {
        'question_id': question['question_id'],
        'modality': role,
        'verification_question': question['question'],
        'verification_target': target,
        'instruction': (
            'Inspect only the supplied original same-modality records/images. '
            'Return one factual observation for SRC and every candidate. Do not '
            'judge identity, support, conflict, association, or candidate state. '
            'An observable entry must cite its own supplied evidence ID; use '
            'unknown, not_assessed, or not_comparable with null signature and '
            'empty evidence_refs when no usable comparable observation is available.'),
    }
    return payload, images


def acquire_joint_question(ev, preview, question, tokenizer, row_token_limit=None):
    """Build policy-time SRC+A-J evidence for fixed or generated queries.

    Generated attribute/relation questions carry a structured query focus, not
    a pre-existing SRC row ID. Retrieval ranks the complete original index for
    that focus and supplies the resulting owner-scoped rows to the Reader.
    """
    from unified_agent.modality_agents import tokens
    from bounded_originals import bound_rows
    from run_agent import explicit_relations

    role = question['modality']
    records, images, audit = {}, [], {}
    target = {'id': question.get('target_ref', 'generated.query'),
              'query': question.get('query', {})}
    if role == 'visual':
        target = {'id': 'SRC.image.full',
                  'focus_ref': question.get('target_ref') or
                               (question.get('query') or {}).get('focus')}
    original = None
    generated = not question.get('target_ref')
    if role != 'visual' and not generated:
        original = next(row for row in ev.indices['SRC', role].rows
                        if row['id'] == question['target_ref'])
        target.update(ev.public(original))
        predicate = tuple(tokens(original['predicate']))
    query = question.get('query') or {}
    if 'candidate_focus' in query and (not isinstance(query['candidate_focus'], str)
                                      or not query['candidate_focus'].strip()):
        raise ValueError('candidate_focus must be a nonempty schema/role query')
    focus = query.get('focus', question.get('question', ''))
    retrieval_query = focus
    if generated and role == 'relation':
        # Execute the structured relation query, not just its predicate.
        # Ignoring neighbor/direction makes repeated region/club queries read
        # the same first SRC neighbor regardless of the generated target.
        direction = {'incoming':'in', 'outgoing':'out'}.get(query.get('direction'),'')
        neighbor = str(query.get('neighbor') or '').strip()
        if neighbor.lower() in {'any', 'none', 'unknown'}:
            neighbor = ''
        retrieval_query = ' '.join(part for part in (focus, direction, neighbor) if part)
    for handle in HANDLES:
        if role == 'visual':
            records[handle] = [{'id': handle + '.image.full'}] if handle in ev.images else []
            if handle in ev.images:
                images.append((handle + '.image.full', ev.images[handle]))
            continue
        all_rows = ev.indices[handle, role].rows
        owner_query = retrieval_query
        if generated and handle != 'SRC' and query.get('candidate_focus'):
            # SRC and target KGs need not use the same predicate language.
            # Only after selection, use the actually retrieved SRC fact to
            # find counterpart candidate rows. Never substitute a predicted
            # value or retrieve only a subset of candidates.
            source_rows = records.get('SRC', [])
            field = 'value' if role == 'attribute' else 'neighbor'
            source_value = str(source_rows[0].get(field, '')) if source_rows else ''
            # Direction belongs to SRC's representation; target schemas may
            # store the equivalent inverse edge. Preserve actual target edge
            # directions for Reader rather than imposing SRC storage syntax.
            owner_query = ' '.join(part for part in (query['candidate_focus'], source_value) if part)
        if generated:
            ranked, retrieval = ev.indices[handle, role].search(
                owner_query, len(all_rows) or 1)
            field = 'value' if role == 'attribute' else 'neighbor'
            selected = [row for row in ranked if str(row.get(field, '')).strip()]
            if handle == 'SRC' and role == 'relation':
                anchors = [row for row in selected
                           if _source_relation_matches_query(row, query)]
                # Keep other original rows as context, but only a verified SRC
                # anchor may become the authoritative target.
                selected = anchors[:1] + [row for row in selected
                                           if row not in anchors[:1]] if anchors else []
            # Keep the complete original index available to retrieval, while
            # bounding one multimodal context for high-degree relations.
            selected = selected[:GENERATED_RETRIEVAL_MAX_ROWS]
            retrieval['hits'] = retrieval['hits'][:GENERATED_RETRIEVAL_MAX_ROWS]
            scope = 'generated_query_full_index'
        else:
            matching = [row for row in all_rows if tuple(tokens(row['predicate'])) == predicate]
            # When schemas differ, let the Reader find the counterpart among
            # the complete same-modality originals instead of truncating to preview.
            selected = matching or all_rows
            if handle == 'SRC':
                selected = [original] + [row for row in selected if row['id'] != original['id']]
            scope = 'same_predicate' if matching else 'all_same_modality'
        records[handle] = [ev.public(row) for row in selected]
        if role == 'relation':
            explicit_relations(records[handle], handle)
        if row_token_limit:
            # Preserve retrieval order (SRC anchor is first) while bounding
            # each owner-scoped Reader page. The full index remains searchable.
            records[handle], _ = bound_rows(
                records[handle], tokenizer, row_token_limit, role, handle)
        audit[handle] = {'total_original_rows': len(all_rows),
                         'supplied_rows': len(selected),
                         'scope': scope,
                         'query_focus': focus if generated else None,
                         'structured_retrieval_query': owner_query if generated else None,
                         'retrieval_limit': GENERATED_RETRIEVAL_MAX_ROWS if generated else None,
                         'evidence_refs': [row['id'] for row in records[handle]],
                         'truncated': len(selected) < len(all_rows),
                         'retrieval': retrieval if generated else None}
        if query.get('candidate_focus') and handle != 'SRC':
            audit[handle]['candidate_query_focus'] = query['candidate_focus']
    if generated and role != 'visual' and records.get('SRC'):
        # A free query has no old target_ref, but its full-index retrieval does
        # produce an actual SRC row. Make that row the Reader's authoritative
        # target. Otherwise any unrelated SRC citation can validate a wrong
        # fact (for example an office-end date mistaken for a death date).
        target.update(records['SRC'][0])
        anchor = records['SRC'][0]
        target['source_scope_refs'] = [row['id'] for row in records['SRC']
            if row.get('predicate') == anchor.get('predicate')
            and (role != 'relation' or row.get('direction') == anchor.get('direction'))]
    return {'TASK': {
        'question_id': question['question_id'], 'modality': role,
        'verification_question': question['question'], 'verification_target': target,
        'source': {'handle': 'SRC', 'name': ev.names['SRC']},
        'candidates': [{'handle': h, 'name': ev.names[h]} for h in LABELS],
        'instruction': (
            'Extract the actual SRC fact at verification_target first. Compare each '
            'candidate with that SRC fact in the same role and scope. Support means '
            'compatible factual values, Conflict means explicit incompatible values, '
            'Unknown means no comparable fact. Merely sharing a predicate or entity '
            'type is not Support. Missing information is not Conflict. For SRC use '
            'Support when the target is readable, otherwise Unknown. Write concise '
            'actual values in signatures, not IDs. Cite source evidence separately '
            'and each candidate\'s own evidence for every non-Unknown observation. '
            'Do not choose an entity or output probabilities.')},
        'RECORDS': records, 'RETRIEVAL_AUDIT': audit}, images


def generated_source_query_available(ev, question):
    """Check that a generated query has a lexical SRC retrieval basis.

    A syntactically valid free query can still name a predicate/value absent
    from SRC. Letting unrelated fallback rows reach EVSI creates an all-
    Unknown receipt that cannot answer the question. This check is limited to
    source-side retrievability; it does not infer candidate identity or alter
    any M/N distribution.
    """
    role = question.get('modality')
    if role == 'visual':
        return 'SRC' in ev.images
    if role not in ('attribute', 'relation'):
        return False
    query = question.get('query') or {}
    focus = str(query.get('focus') or '').strip()
    rows = ev.indices['SRC', role].rows
    if not focus or not rows:
        return False
    from unified_agent.modality_agents import tokens
    # Structural direction words occur in nearly every relation row. They
    # cannot prove that a generated country/date/etc. target is retrievable.
    structural = {'in', 'out', 'incoming', 'outgoing', 'any', 'src', 'candidate',
                  'candidates', 'entity', 'entities', 'relation', 'relations',
                  'attribute', 'attributes', 'predicate', 'neighbor', 'subject',
                  'object', 'record', 'records', 'value', 'values', 'm',
                  'http', 'https', 'www', 'org', 'com', 'rdf', 'resource'}
    terms = [term for term in tokens(focus) if term not in structural]
    if not terms:
        return False
    ranked, retrieval = ev.indices['SRC', role].search(' '.join(terms), len(rows))
    field = 'value' if role == 'attribute' else 'neighbor'
    usable = [row for row in ranked if str(row.get(field, '')).strip()]
    if role == 'relation':
        return bool(retrieval.get('lexical_hit')) and any(
            _source_relation_matches_query(row, query) for row in usable)
    return bool(usable) and bool(retrieval.get('lexical_hit'))


def check_source_receipt(result, records, question):
    """Normalize a Reader receipt; invalid output is data, not a crash."""
    return normalize_source_receipt(
        result, question, [row['id'] for row in records.get('SRC', [])])


def check_candidate_validation(result, records, question):
    """Normalize the validation-only actual observation vector."""
    return normalize_candidate_validation(result, question, records)


def check_reader(result, records, question):
    from run_agent import validate_question_check
    visual = ({r['id'] for rows in records.values() for r in rows}
              if question['modality'] == 'visual' else None)
    required = None if visual is not None else question['target_ref']
    validate_question_check(result['question_check'], records, required, visual)
    vector = validate_reader_vector(result['observation_vector'], records)
    if (required is not None
            and result['question_check']['status'] in {'answered', 'partially_answered'}):
        if vector['SRC']['availability'] != 'observable':
            raise ValueError('Answered source fact requires an observable SRC signature')
        if required not in vector['SRC']['refs']:
            raise ValueError('SRC signature must cite the selected original source target')
    return vector
