"""Evidence stopping and compact context; no identity/probability updates here."""
from copy import deepcopy
import re

from hypothesis_partition import LABELS
from partition_v2_contracts import build_predictor_payload
from sequential_contracts import PROBABILITY_TRIPLES, MODALITIES, QUERY_KINDS


DEFAULT_STOPPING = {'posterior_threshold': .95, 'margin_threshold': .5,
                    'evsi_threshold': .005, 'minimum_conflicting_alternatives': 1}


def fixed_question_quota_schema(schema, quota):
    """Permit abstention or the declared fixed quota, never a variable 1-2."""
    if quota not in (1, 2):
        raise ValueError('Question quota must be one or two')
    full = deepcopy(schema)
    full['properties']['questions'].update(minItems=quota, maxItems=quota)
    # LMFE's empty-array branch may consume an item despite maxItems=0.
    # Disjoint null/array wire alternatives avoid that parser ambiguity.
    # Null means abstention and is decoded to an empty list, never a prediction.
    full['properties']['questions'] = {'anyOf':[{'type':'null'},
                                               full['properties']['questions']]}
    return full


def fixed_question_quota_items(items, requested, quota):
    if requested == 0 and not items:
        return [], None
    if requested != quota or len(items) != quota:
        return [], 'fixed_question_quota_not_fully_executable'
    return items, None


FACT_FIRST_READER_INSTRUCTION = """For each owner, first identify the recorded fact,
then cite it, and only then classify its comparison with the actual SRC fact.
Write signature, evidence_refs, status in that order. A non-Unknown signature
must state the actual property/role and value or directed triple, not merely
repeat the question's proposed answer. Finish SRC before comparing A-J.
verification_target and explicit original triples override mistaken wording in
the question. 'in p: X' means X --p--> owner; 'out p: X' means owner --p--> X.
Never reverse those roles or transfer a neighbor's identity to the record owner.

Compare semantic scope, units and subject roles before comparing values.
Identical predicate spelling does not establish identical meaning in two KGs:
an automobile's front-wheel drive is not its number of transmission gears;
a band's member is not a group's founder; a person connected to a work is not
necessarily its author. If the supplied records cannot establish the requested
equivalent role, use Unknown rather than force Support or Conflict.
Matching multi-valued associations alone are weak compatibility; different
neighbors alone do not establish an exclusive contradiction. A common place,
type, war or related product does not prove the requested identifying relation.
Two candidates with the same comparable recorded facts must receive the same
local comparison status, irrespective of their names or apparent plausibility.
Do not favor a candidate because its label is earlier. For visual questions,
describe pixels; names and background knowledge do not become visual facts.
If no usable comparison exists, use null signature, empty refs and Unknown.
Do not output identity probabilities or select an entity."""


def decision_query_prompt(question_quota=1, no_mn=False):
    """One coherent question task; No-M/N removes only likelihood prediction."""
    if question_quota not in (1, 2):
        raise ValueError('Question quota must be fixed at one or two')
    prompt = f"""Generate exactly {question_quota} new executable verification question(s) for MODALITY.
Return an empty questions array only if no useful grounded verification is possible.
The program, not you, chooses a question; a separate LLM chooses the final entity.

Find an unresolved identifying distinction using SRC and ALL A-J Preview, names,
and real cross-modal HISTORY. Beliefs guide which unresolved distinctions matter;
ties have equal priority. A question may address a leading ambiguity but must compare
SRC with every A-J by the same standard. Never ask which candidate is correct or
compare only a chosen pair. Do not repeat executed query scopes or already resolved
facts. Shared genre, country, type, ordinary appearance or property existence rarely
resolve identity: prefer a specific subject role, date, place, creator, structural
relationship or visible cue relevant to the actual ambiguity, when grounded.

The five-row Preview is not the complete record. VISIBLE_SOURCE_QUERY_HINTS are
examples of visible executable anchors, not an exhaustive menu. You can seek a
plausible identifying field absent from Preview; Reader will retrieve its actual
value from the complete original index. Never claim an unseen value was recorded.
Knowledge/names can suggest what to verify, not supply the observation. Phrase an
unseen-value question as agreement with SRC's actual original value. When a selected
predicate/neighbor is visible, copy the SRC's native literal into query.focus and
query.neighbor. Preserve its actual role/direction: 'in p: X' means X --p--> SRC,
'out p: X' means SRC --p--> X. Do not confuse chart order with artist, or a person
with their child. For attribute/relation queries, query.candidate_focus names equivalent
target-schema/language property/role terms for the SAME query on every A-J, even
with inverse KG encoding.
Visual questions require supplied pixels; names/history only guide attention.
No image or no verifiable visual distinction permits an empty array.

Write one concise question-level observability statement naming the actual SRC
anchor and what relevant counterpart evidence is visible or still needs retrieval.
Do not output a placeholder such as 'O' or ten repeated explanations. Receipts contain
real facts; use their scope, values and citations to seek complementary evidence.
Missing evidence is not contradiction; sharing an associated entity is not the same
as sharing the requested relation. Never invent a hidden fact or a source value.
"""
    if no_mn:
        return prompt + ('\nReturn only questions, each with question, query and observability. '
                         'Do not predict probabilities, compute EVSI, choose a question or choose an entity.\n')
    return prompt + """
For each question, independently predict each candidate's FUTURE Reader observation:
M_i=P(Y_i | candidate i truly matches, question, Preview, real history);
N_i=P(Y_i | candidate i does not match, question, Preview, real history).
Y_i is Support, Conflict, Unknown. Neither branch is an identity probability.
Belief must not be used as factual evidence or directly increase Support likelihood.

Predict the comparison AFTER retrieval, not whether you already know its value.
For an unread but retrievable identifying field, true/false identity hypotheses can
give different distributions over its future value and comparison. Marginalize over
values and availability; uncertainty about the value is not itself Reader Unknown.
Unknown concerns absent/noncomparable records, bounded-page misses, ambiguous scope
or unreadable images. Preview omission does not prove original-record absence.
If candidate_modality_available is false, that modality is unavailable in originals
under both hypotheses. Never call missingness Conflict or lower Unknown to gain value.

Visible facts do not change when an identity hypothesis changes. A false candidate
may share the exact queried fact and produce Support; an explicit incompatible fact
may produce Conflict even under the true-match hypothesis because records are noisy.
For already-known or nonunique comparisons M and N may be close or identical. Do not
force separation, zeros, extremity, or ten identical rows. Derive each candidate's
two distributions from its own scope, evidence and uncertainty, not example numbers.

Return candidate_predictions keyed EXACTLY A-J, each [O,M,N]. O: D=directly comparable
visible evidence, S=shared/nonunique, A=unread/ambiguous/low quality, N=no usable
comparable evidence. M and N are Support,Conflict,Unknown percentage strings on the
existing five-point grid summing to100. No per-candidate prose, scores or final URI.
"""


def belief_frontier(beliefs):
    """Group equal beliefs together; never break a uniform tie by candidate ID."""
    result = []
    for handle in sorted(LABELS, key=beliefs.get, reverse=True):
        if result and abs(result[-1]['belief']-beliefs[handle]) < 1e-12:
            result[-1]['handles'].append(handle)
        else:
            result.append({'belief': beliefs[handle], 'handles': [handle]})
    return result


def history_decision_context(receipts, beliefs, no_belief=False):
    """Describe what the last real Receipt did not distinguish, without labels."""
    if not receipts:
        return None
    latest = receipts[-1]
    observed = latest.get('reader_output') or {}
    statuses = {h: (observed.get('candidate_observations') or {}).get(h, {}).get('status', 'Unknown')
                for h in LABELS}
    groups = {status: [h for h in LABELS if statuses[h] == status]
              for status in ('Support', 'Conflict', 'Unknown')}
    valid = bool(observed.get('valid') and observed.get('source_available'))
    result = {'previous_question_id': latest.get('question_id'),
              'previous_modality': latest.get('modality'),
              'source_readable': valid,
              'candidate_status_groups': groups,
              'all_candidates_unknown': valid and len(groups['Unknown']) == len(LABELS),
              'shared_support_unresolved': valid and len(groups['Support']) > 1}
    if not no_belief:
        leading = belief_frontier(beliefs)[0]['handles']
        result['leading_handles'] = leading
        result['leading_observation_statuses'] = {h: statuses[h] for h in leading}
    return result


def observation_context(output):
    """Keep all observed facts, exclude parser tracebacks and wire diagnostics."""
    return {key: deepcopy(output[key]) for key in (
        'question_id', 'valid', 'source_available', 'invalid_handles',
        'source_observation', 'candidate_observations', 'status') if key in output}


def compact_predictor_context(preview, names, modality, beliefs, receipts,
                              executed_ids, executed_queries, counts,
                              no_belief=False, no_receipts=False, question_limit=2,
                              preview_only_metadata=False):
    # Actual facts are transmitted exactly once, through cross-modal HISTORY.
    # Acquired raw rows must not bypass no-receipts or duplicate the receipts.
    payload = build_predictor_payload(preview, [], modality=modality)
    payload.pop('PAST_RECEIPTS', None)
    payload.pop('QUESTION_POOL', None)
    payload['VISIBLE_NAMES'] = deepcopy(names)
    payload['HISTORY'] = [] if no_receipts else [
        {k: deepcopy(r.get(k)) for k in ('question_id', 'modality', 'question',
                                         'query', 'reader_output') +
            (('cited_records',) if 'cited_records' in r else ())}
        for r in receipts]
    if preview_only_metadata:
        for receipt in payload['HISTORY']:
            receipt['reader_output'] = observation_context(receipt['reader_output'] or {})
    if receipts and not no_receipts:
        payload['HISTORY_DECISION_CONTEXT'] = history_decision_context(
            receipts, beliefs, no_belief=no_belief)
        payload['HISTORY_GENERATION_RULE'] = (
            'Use the last real Receipt to identify still-ambiguous candidates and avoid '
            'rechecking the same evidence. An all-Unknown result is about that query, not '
            'another modality. Shared Support leaves those candidates unresolved; seek '
            'an independent same-standard SRC/A-J comparison. For a NEW question, do not '
            'copy old statuses into M/N unless the same factual scope genuinely applies.')
    if not no_belief:
        payload['CANDIDATE_BELIEFS'] = dict(beliefs)
        payload['BELIEF_GROUPS'] = belief_frontier(beliefs)
    payload['OBSERVATION_ORDER'] = ['Support', 'Conflict', 'Unknown']
    if question_limit not in (1, 2):
        raise ValueError('Question limit must be fixed at one or two')
    payload['QUESTION_GENERATION_LIMIT'] = question_limit
    payload['QUESTION_GENERATION_CONTEXT'] = {
        'mode': 'free_generation', 'modality': modality,
        'previous_question_ids': sorted(executed_ids),
        # These are query descriptions for deduplication, never old answers.
        'previous_query_focuses': sorted(executed_queries),
        'all_candidates_required': True,
        'candidate_modality_counts': dict(counts),
    }
    if preview_only_metadata:
        # Presence is already observable from the nonempty Preview. Exact
        # hidden original-row counts would be an extra initial-info channel.
        context = payload['QUESTION_GENERATION_CONTEXT']
        context.pop('candidate_modality_counts')
        context['candidate_modality_available'] = {h: bool(counts.get(h, 0)) for h in LABELS}
    if modality == 'visual':
        payload['VISUAL_GROUNDING'] = {'images_required': True,
            'names_allowed_for_context': True, 'names_are_visual_evidence': False,
            'other_modalities_are_visual_evidence': False}
    return payload


def row_generation_schema(modality, encoding='rows', max_questions=2,
                          source_hints=None, separate_candidate_query=False,
                          known_unavailable=None):
    """A-J keyed rows [O, M, N]; retain complete 5-point probability triples.

    The existing constrained decoder supports homogeneous arrays. Position
    semantics are therefore also checked strictly by expand_row_generation.
    No numerical probability is filled in, rounded or repaired by this adapter.
    """
    if modality not in MODALITIES:
        raise ValueError('Unknown Predictor modality')
    if max_questions not in (1, 2):
        raise ValueError('Question limit must be fixed at one or two')
    query_props = {'focus': {'type': 'string', 'minLength': 1, 'maxLength': 160}}
    if modality == 'relation':
        query_props.update(direction={'type': 'string', 'enum': ['incoming', 'outgoing', 'any']},
                           neighbor={'type': 'string', 'maxLength': 120})
    if separate_candidate_query and modality in {'attribute', 'relation'}:
        query_props['candidate_focus'] = {'type':'string', 'minLength':1, 'maxLength':160}
    if source_hints is not None and modality in {'attribute', 'relation'}:
        # A generated question remains free-form, but its machine query must
        # use a literal SRC predicate visible in Preview=5. This prevents a
        # translated predicate from silently retrieving an unrelated SRC row.
        predicates = sorted({str(hint.get('predicate', '')).strip()
                             for hint in source_hints
                             if 0 < len(str(hint.get('predicate', '')).strip()) <= 160})
        if predicates:
            query_props['focus']['enum'] = predicates
        if modality == 'relation':
            directions = sorted({{'in': 'incoming', 'out': 'outgoing'}.get(hint.get('direction'))
                                 for hint in source_hints
                                 if hint.get('direction') in {'in', 'out'}})
            if directions:
                query_props['direction']['enum'] = directions
            neighbors = sorted({str(hint.get('source_neighbor', '')).strip()
                                for hint in source_hints
                                if 0 < len(str(hint.get('source_neighbor', '')).strip()) <= 120})
            query_props['neighbor']['enum'] = [''] + neighbors
    item = {'type': 'object', 'properties': {
        'question': {'type': 'string', 'minLength': 1, 'maxLength': 240},
        'query': {'type': 'object', 'properties': query_props,
                  'required': list(query_props), 'additionalProperties': False},
        'observability': {'type': 'string', 'minLength': 1, 'maxLength': 120},
        'candidate_predictions': {'type': 'object', 'properties': {
            h: {'type': 'array', 'minItems': 3, 'maxItems': 3,
                'items': {'type': 'string', 'enum': ['D', 'N', 'A', 'S']+list(PROBABILITY_TRIPLES)}}
            for h in LABELS}, 'required': list(LABELS), 'additionalProperties': False}},
        'required': ['question', 'query', 'observability', 'candidate_predictions'],
        'additionalProperties': False}
    if encoding == 'object':
        item['properties']['candidate_predictions']['properties'] = {
            h: {'type': 'object', 'properties': {
                'O': {'type': 'string', 'enum': ['D', 'N', 'A', 'S']},
                'M': {'type': 'string', 'enum': list(PROBABILITY_TRIPLES)},
                'N': {'type': 'string', 'enum': list(PROBABILITY_TRIPLES)}},
                'required': ['O', 'M', 'N'], 'additionalProperties': False}
            for h in LABELS}
    elif encoding in {'pairs', 'questions_only'}:
        if encoding == 'pairs':
            item['properties']['candidate_predictions']['properties'] = {
                h: {'type': 'array', 'minItems': 2, 'maxItems': 2,
                    'items': {'type': 'string', 'enum': list(PROBABILITY_TRIPLES)}}
                for h in LABELS}
        else:
            del item['properties']['candidate_predictions']
            item['required'].remove('candidate_predictions')
    elif encoding != 'rows':
        raise ValueError('Unknown Predictor encoding')
    unavailable = set(known_unavailable or ())
    if unavailable.difference(LABELS):
        raise ValueError('Unavailable handles must be A-J')
    if encoding != 'questions_only':
        for h in unavailable:
            # Known absent original modality => Reader cannot observe S/C
            # under either identity hypothesis. Have the MODEL explicitly
            # emit this distribution; never repair/replace a predicted number.
            if encoding == 'pairs':
                item['properties']['candidate_predictions']['properties'][h]['items']['enum'] = ['0,0,100']
            else:
                # Native constrained generation does not support tuple or
                # array-valued enums. Use supported O/M/N object fields only
                # for schema-fixed handles, preserving rows for other owners.
                item['properties']['candidate_predictions']['properties'][h] = {
                    'type':'object','properties':{
                        'O':{'type':'string','enum':['N']},
                        'M':{'type':'string','enum':['0,0,100']},
                        'N':{'type':'string','enum':['0,0,100']}},
                    'required':['O','M','N'],'additionalProperties':False}
    return {'type': 'object', 'properties': {'questions': {
        'type': 'array', 'minItems': 0, 'maxItems': max_questions, 'items': item}},
        'required': ['questions'], 'additionalProperties': False}


def expand_row_generation(output, modality, encoding='rows', known_unavailable=None):
    if set(output) != {'questions'} or not isinstance(output['questions'], list):
        raise ValueError('Expected questions list')
    result = []
    unavailable = set(known_unavailable or ())
    if unavailable.difference(LABELS):
        raise ValueError('Unavailable handles must be A-J')
    for number, item in enumerate(output['questions'], 1):
        predictions = item['candidate_predictions']
        if set(predictions) != set(LABELS):
            raise ValueError('Rows must cover A-J exactly')
        expanded = {}
        for h, row in predictions.items():
            if h in unavailable:
                required = (['0,0,100','0,0,100'] if encoding == 'pairs' else
                            {'O':'N','M':'0,0,100','N':'0,0,100'})
                if row != required:
                    raise ValueError(h+': absent original modality requires deterministic Unknown in both branches')
                # Convert wire keys only. Every numerical value came from
                # the raw model output and is kept exactly as emitted.
                if encoding == 'rows':
                    row = [row['O'],row['M'],row['N']]
            if encoding == 'pairs':
                if (not isinstance(row, list) or len(row) != 2
                        or any(v not in PROBABILITY_TRIPLES for v in row)):
                    raise ValueError('Each likelihood pair must be exactly [M,N]')
                expanded[h] = dict(zip(('M', 'N'), row))
                continue
            if encoding == 'object':
                if not isinstance(row, dict) or set(row) != {'O', 'M', 'N'}:
                    raise ValueError('Expected O/M/N object')
                row = [row['O'], row['M'], row['N']]
            if (not isinstance(row, list) or len(row) != 3
                    or row[0] not in {'D', 'N', 'A', 'S'}
                    or row[1] not in PROBABILITY_TRIPLES or row[2] not in PROBABILITY_TRIPLES):
                raise ValueError('Each row must be exactly [observability, M, N]')
            expanded[h] = dict(zip(('O', 'M', 'N'), row))
        result.append({**item, 'question_id': 'new'+str(number), 'modality': modality,
                       'query': {'kind': QUERY_KINDS[modality], **item['query']},
                       # Compatibility-only fields for the unchanged M/N decoder.
                       'priority_candidates': [],
                       'm_n_basis': item['observability'], 'candidate_predictions': expanded})
    return {'questions': result}


def known_unavailable_handles(payload):
    available = payload['QUESTION_GENERATION_CONTEXT'].get('candidate_modality_available')
    if (not isinstance(available,dict) or set(available) != set(LABELS)
            or any(not isinstance(value,bool) for value in available.values())):
        raise ValueError('Known-absence constraint requires complete boolean modality availability')
    return {h for h in LABELS if not available[h]}


def weak_attribute_question_reason(question):
    """Reject existence/format checks that cannot compare an SRC fact to A-J.

    This is a query-executability check before EVSI, not a probability score.
    It does not inspect candidate answers, labels or hidden original records.
    A specific value or an explicit SRC-value comparison remains permissible.
    """
    if question.get('modality') != 'attribute':
        return None
    wording = str(question.get('question') or '').lower()
    if re.search(r'\bformat\b', wording):
        return 'format_only_attribute_question'
    if re.search(r'\b(?:have|has|is there)\b', wording) and re.search(
            r'\b(?:recorded|present|available|value|date|attribute)\b', wording):
        compares = re.search(
            r'\b(?:same|equal|equals|matching|matches|identical|consistent)\b',
            wording)
        concrete = re.search(
            r'\b(?:value|as|named|includes|starting with|listed as|labeled as)\b'
            r'(?:\s+(?:of|the|exact|a))?\s+[\x22\x27\d_-]', wording) or re.search(
            r'\b(?:of|is)\s+\d+\b|\b(?:includes|contains|containing|starting with)\b'
            r'.{0,60}[\x22\x27]',
            wording)
        if not compares and not concrete:
            return 'presence_only_attribute_question'
    return None


def evidence_separation(receipts, labels=LABELS):
    """Find observed unique Support + explicit competing Conflict, not Unknown.

    All facts must be valid owner-cited, SRC readable. Any valid conflict for
    the proposed owner across history prevents a confident-stop certificate.
    This is a stopping guard, never a new candidate score or belief update.
    """
    conflict_owners, certificates = set(), []
    for receipt in receipts:
        output = receipt.get('reader_output') or {}
        if not (output.get('valid') and output.get('source_available')):
            continue
        source = output.get('source_observation') or {}
        if (source.get('status') != 'Support' or not source.get('signature')
                or not source.get('evidence_refs')
                or any(not r.startswith('SRC.') for r in source['evidence_refs'])):
            continue
        invalid = set(output.get('invalid_handles', []))
        observed = {}
        for h, finding in output.get('candidate_observations', {}).items():
            refs = finding.get('evidence_refs', [])
            if (h not in labels or h in invalid or not finding.get('signature')
                    or not refs or any(not r.startswith(h+'.') for r in refs)):
                continue
            if finding.get('status') in {'Support', 'Conflict'}:
                observed[h] = finding
        supported = [h for h in labels if observed.get(h, {}).get('status') == 'Support']
        conflicts = [h for h in labels if observed.get(h, {}).get('status') == 'Conflict']
        conflict_owners.update(conflicts)
        if len(supported) == 1 and conflicts:
            certificates.append({'handle': supported[0], 'question_id': receipt['question_id'],
                                  'conflicting_alternatives': conflicts,
                                  'evidence_refs': observed[supported[0]]['evidence_refs']})
    return [c for c in certificates if c['handle'] not in conflict_owners]


def before_generation_stop(beliefs, receipts, available_modalities, config=None):
    config = {**DEFAULT_STOPPING, **(config or {})}
    if not available_modalities:
        return {'stop': True, 'reason': 'no_available_comparable_modality'}
    ranked = sorted(beliefs, key=beliefs.get, reverse=True)
    top, runner = ranked[:2]
    certificates = evidence_separation(receipts)
    certificate = next((c for c in certificates if c['handle'] == top
                        and len(c['conflicting_alternatives']) >= config['minimum_conflicting_alternatives']), None)
    if (certificate and beliefs[top] >= config['posterior_threshold']
            and beliefs[top]-beliefs[runner] >= config['margin_threshold']):
        return {'stop': True, 'reason': 'posterior_and_grounded_evidence',
                'top_belief': beliefs[top], 'margin': beliefs[top]-beliefs[runner],
                'certificate': certificate}
    return {'stop': False, 'reason': 'not_sufficiently_resolved',
            'top_belief': beliefs[top], 'margin': beliefs[top]-beliefs[runner],
            'certificates': certificates}


def evsi_stopping(selection, threshold):
    maximum = max((d['evsi'] for d in selection.get('diagnostics', [])), default=None)
    return {'stop': maximum is None or maximum <= threshold,
            'reason': 'no_executable_generated_questions' if maximum is None else 'evsi_below_threshold',
            'maximum_evsi': maximum, 'threshold': threshold}


def choice_evidence_stop(receipts, chosen_handle, planner_continue=None,
                         require_planner_stop=True, minimum_conflicting_alternatives=1):
    certificate = next((c for c in evidence_separation(receipts)
                        if c['handle'] == chosen_handle and
                        len(c['conflicting_alternatives']) >= minimum_conflicting_alternatives), None)
    accepted = certificate is not None and (
        not require_planner_stop or planner_continue is False)
    return {'stop': accepted, 'certificate': certificate,
            'planner_requested_stop': planner_continue is False,
            'require_planner_stop': require_planner_stop,
            'reason': ('planner_and_grounded_evidence' if require_planner_stop
                       else 'grounded_evidence_and_choice_agreement')}


ROW_PREDICTOR_PROMPT = """Generate up to two NEW executable questions for this MODALITY from SRC
and all A-J previews. Each question uses the same comparison standard for all ten candidates.
Ask a SRC-anchored verification that can be answered for each candidate individually. Do NOT
ask "which candidate", rank candidates by a property, ask for a largest/smallest value, or use
one candidate's value as if it were an observed SRC fact. State the comparable SRC fact or cue,
then check each candidate in the same scope. Prefer specific identifying differences rather
than generic shared type, country or ordinary scenery. Query focus must name the concrete
attribute/relation retrieval terms or the actual visible feature, not an identity-selection task.
For attributes, compare the candidate's actual value to the SRC value in the same scope;
the SRC value may be extracted by Reader if not visible now. Asking merely whether a field
exists, is recorded, has any value, uses a datatype/unit, or has a date format is NOT a
disambiguating question: different values would all count as Support. Do not generate one.
VISIBLE_SOURCE_QUERY_HINTS only restates predicates/directions and any source_neighbor
literal already visible in the sampled SRC preview; it does not expose hidden originals.
Use these as executable anchors when helpful; do not substitute a candidate's predicate for a
missing SRC fact. You may propose other targets, but they must be retrievable from SRC records.
You may use names and model knowledge to propose a verifiable target, but actual facts must
come from supplied evidence or real HISTORY. Reader searches complete original records.
Do not invent hidden records. An attribute query names a predicate/value target. A relation
query states predicate focus, direction (incoming/outgoing/any) and neighbor/structural focus.
For a relation with a concrete neighbor, query.neighbor must reproduce the
SRC-side neighbor literal from its visible preview (or a genuinely retrievable
SRC original), even when the question uses a translated name for clarity.
Do not put only a candidate-side translation in query.neighbor: SRC retrieval
is lexical and cannot treat a different source neighbor as the requested fact.
Visual questions must come from supplied pixels: names and history can guide attention but
are never visual observations. Missing/unclear SRC images or no useful cue permit zero questions.

Use CANDIDATE_BELIEFS and BELIEF_GROUPS, when present, to find current unresolved ambiguity.
Tied candidates have equal priority, including all ten under a uniform belief. Questions may
focus on a leading ambiguity but must apply to every A-J. Use full cross-modal HISTORY to
propose complementary, not repeated evidence. Previous query IDs/foci are a do-not-repeat log.

For EACH candidate separately predict M=P(Reader observation | candidate true, query, visible
evidence/history) and N=P(Reader observation | candidate false, query, evidence/history).
Neither is the probability the candidate is correct. Belief is only question-focus context;
never change likelihoods merely because belief is high. Predict what Reader will actually see,
including Support for wrong candidates that share a fact, and Unknown for missing comparable
records. N is not automatically Conflict; M is not automatically Support. Missing preview fields
do not prove absence from full records. Do not fabricate M/N separation to increase EVSI.
If candidate_modality_counts is exactly zero for a candidate, that modality has no original
evidence at all: Reader must return Unknown under both hypotheses, not Conflict. Nonzero counts
do not establish that this particular query is observable; look for comparable scope and facts.
Avoid unwarranted zero mass. Low quality, missingness and ambiguous scope allow high Unknown
under BOTH hypotheses. Shared cues may have M close to N. Identical candidate likelihood
pairs are allowed if genuinely justified; they need not have zero EVSI. Never compute EVSI
or choose an entity. Re-estimate every candidate and question under current real observations.

Wire format: candidate_predictions maps EXACTLY A-J to [O,M,N]. O is D=direct comparable,
N=no comparable evidence, A=ambiguous/low quality, S=shared/nonunique. M and N are strings of
Support,Conflict,Unknown percentages on a five-point grid, each summing to 100. For O=N/A,
do not give near-deterministic N with zero Unknown. No per-candidate prose. Give one concise
question-level observability statement. Return JSON only:
{"questions":[{"question":"...","query":{"focus":"..."},"observability":"...",
"candidate_predictions":{"A":["D","80,10,10","15,65,20"],...all B-J...}}]}.
Relation query additionally requires direction and neighbor. Local IDs, modality and query kind
are assigned by the program, not generated. Never drop candidates or alter probabilities."""

OBJECT_PREDICTOR_PROMPT = ROW_PREDICTOR_PROMPT.replace(
    'maps EXACTLY A-J to [O,M,N]', 'maps EXACTLY A-J to objects with O,M,N fields').replace(
    '"A":["D","80,10,10","15,65,20"]',
    '"A":{"O":"D","M":"80,10,10","N":"15,65,20"}')


LITERAL_QUERY_INSTRUCTION = """Machine query fields are executable literals, not English paraphrases.
When the chosen predicate or neighbor already appears in the visible SRC preview/hints, copy
its exact original-language token into query.focus/query.neighbor; translate the question text
freely. Copy direction from the SAME source relation, not another row. 'out p: neighbor' means
SRC --p--> neighbor; 'in p: neighbor' means neighbor --p--> SRC. The natural-language comparison
must preserve that role. Do not confuse a person's children with their own mother, or a chart
predecessor with an artist. Visible hints do not exhaust the original index: you may propose a
different genuinely verifiable source field if needed, but never invent its recorded value.
This execution rule does not change M/N semantics, candidate coverage, or question quota.
"""


CANDIDATE_QUERY_INSTRUCTION = """For attribute/relation queries, query.focus identifies the SRC
field using its original schema/language. Also output query.candidate_focus: the corresponding
property or role terms in the CANDIDATES' schema/language, shared as a retrieval hint for ALL A-J.
For example SRC '人口' can correspond to candidate 'population'. Do not use a candidate's value
as an invented SRC fact. The executor first retrieves the actual SRC fact with query.focus, then
searches each candidate's complete original index using candidate_focus and that actual fact.
Keep relation direction/neighbor grounded in SRC and compare equivalent semantic roles even
when schemas encode inverse edges. This is retrieval, not entity selection or a probability rule.
"""


PREDICTIVE_UNKNOWN_INSTRUCTION = """Predict a FUTURE Reader observation, not your present knowledge.
Unknown means the Reader will have no usable comparison AFTER actual full-index retrieval
and its bounded evidence page (or inspection of the real image). It does not mean that you,
the Predictor, have not yet seen a hidden value. A field absent from five-row Preview may be
retrieved later. Marginalize over possible field availability and values under each identity
hypothesis rather than converting all uncertainty about a future value into Unknown.
When a not-yet-read identifying field is plausibly retrievable, a true identity can make
matching values more likely, while a wrong identity can still share a nonunique value.
Neither availability nor conflict is guaranteed: allow Unknown for absent/unretrieved fields,
unreadable pixels, ambiguous scope and incompatible schemas. Modality availability alone
does not prove this particular field is present. Do not lower Unknown just to create value.
Conversely, already-visible comparable facts stay fixed under BOTH hypotheses: do not invent
different facts when assuming H_i or not-H_i. A query that merely repeats a known comparison
can have M close to N and no new value. Shared type/country/neighbor cues can support wrong
candidates too. Use beliefs only to prioritize unresolved questions, never as observation
evidence. Derive each candidate's two distributions from its query, Preview and real history;
do not copy example triples, force separation, calculate EVSI, or choose the final entity.
"""


BALANCED_MN_EXAMPLE_PROMPT = """Return only JSON matching the schema; each A-J candidate row is [O,M,N].
The following are distinct ILLUSTRATIVE situations, not defaults or assignments:
- A clearly comparable identifying fact can make Support more likely when true than false, while keeping Unknown possible: M=70,10,20; N=20,45,35.
- A nonunique shared fact can support either identity hypothesis: M=55,10,35; N=45,15,40.
- If the queried fact is hard to observe in the candidate records, both branches can be mostly Unknown: M=15,10,75; N=15,10,75.
- An explicit, comparable incompatible fact can yield Conflict even when the candidate is the true match because source records may be noisy: M=15,65,20; N=10,70,20.
These examples illustrate how observability changes conditional outcomes. Derive each actual distribution from the question, the candidate's evidence and true cross-modal history. Do not copy a pattern merely because a candidate has high or low belief. A false identity does not itself create an observed Conflict. All ten candidates remain required. Never choose an entity.
"""


GROUNDED_SHORT_PREDICTOR_PROMPT = """Generate exactly {QUOTA} new executable questions for MODALITY;
return zero only if no useful SRC-grounded question is possible. Compare SRC to ALL A-J by the
same factual standard. You generate questions and conditional Reader-observation likelihoods;
the program computes EVSI, updates belief, and makes a separate LLM entity choice.

Choose targets: use the current belief to focus on unresolved plausible alternatives, keeping
ties equal. HISTORY contains actual cross-modal observations; use it to identify what remains
unresolved and propose complementary evidence. Query IDs/foci alone are only a deduplication
log. A new question must concern a different factual scope from the executed queries.
Prefer complete, specific facts that distinguish plausible entities. Shared categories, partial
names, incomplete quoted literals, image dimensions and predicate existence seldom identify
an entity. A repeated common value should remain plausible for WRONG candidates too.
Use names and knowledge to recognize cross-language roles and propose hypotheses, but never
invent a recorded value. Query.focus names a retrievable predicate/target; for relations include
direction and the SRC-side original neighbor, not only its translation. Reader searches full
originals beyond Preview=5. Verify the SRC fact first; do not borrow a candidate-only literal.
Visual questions use actual pixels. Names/history guide attention, not visual observations.

Predict Reader behavior separately for EVERY candidate and question:
M = P(Support,Conflict,Unknown | this candidate is the true match, question, visible evidence/history).
N = P(Support,Conflict,Unknown | this candidate is NOT the true match, question, visible evidence/history).
These are observation probabilities, never identity confidence. Belief must not directly set them.
Ask: does the record contain a usable fact in the SAME role/scope/time? Only then compare values.
Missing facts give Unknown under either hypothesis, not Conflict. Correct entities can lack the
fact; wrong entities can share it. Clear already-visible matching facts favor Support in BOTH
branches; clear incompatible facts can favor Conflict in BOTH. Do not manufacture separation.
Nonzero modality counts do not ensure this query is readable. Zero original count means Unknown
under both. For unseen records or ambiguous role, retain substantial Unknown in BOTH branches;
do not assign zero probability to an unverified outcome. Extreme probabilities require actual
decisive visible evidence, not an identity assumption. If all you know is a shared partial
literal, N(Support) may be substantial and M/N may be close. Re-estimate after real observations.

Return JSON with questions, each containing question, query, a short factual observability
statement, and candidate_predictions mapping A-J to [M,N]. Each M/N is a string of three
percentages in Support,Conflict,Unknown order, multiples of 5 summing to 100. No O code, no
per-candidate explanation, no chosen entity or EVSI. Never copy a numeric default across A-J.
For relation query also include direction (incoming/outgoing/any) and neighbor.
"""


QUESTION_ONLY_PROMPT = """Generate exactly {QUOTA} NEW executable questions for MODALITY,
or zero only when no useful SRC-grounded comparison is available. Each question compares the
actual SRC fact to ALL A-J under the same role, scope and time. Use visible names, same-modality
Preview=5, current beliefs and real cross-modal HISTORY to target unresolved alternatives.
Tied beliefs have equal priority. Use executed query IDs/foci for deduplication. Do not repeat
resolved evidence. Knowledge can propose a verifiable target but cannot invent recorded facts.
For attribute use an SRC predicate/target; relation requires its predicate, direction and the
original SRC-side neighbor. Reader searches the full original index. Visual facts require real
pixels; names/history are not visual facts. Prefer distinguishing facts over common types or
partial names. Missing records are Unknown, not Conflict.
Return only questions with question, query and a concise observability statement. Do NOT
generate M/N, any probabilities, candidate rankings, EVSI, or the final entity choice.
"""
