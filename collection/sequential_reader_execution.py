"""Optional source-first execution of the same joint modality Reader contract.

No new agent, observation class, identity choice, or probability update lives here.
Only the already retrieved page is used; each candidate comparison sees SRC and
that owner's page, never the other candidates' names, observations or records.
"""
from copy import deepcopy

from sequential_contracts import normalize_joint_reader, canonicalize_joint_reader_refs

LABELS = tuple('ABCDEFGHIJ')
UNKNOWN = {'status': 'Unknown', 'signature': None, 'evidence_refs': []}

ISOLATED_READER_PROMPT = """You are the selected modality's evidence Reader.
Execute TASK.execution_phase using only the supplied records/images.

source_fact: Extract the actual SRC fact answering the verification query. Return
question_id and source_observation only. A readable actual fact is Support with
its concise factual signature and SRC evidence_refs. Cite the selected SRC target
for attribute/relation, or SRC.image.full for visual. If no requested fact is
available, return Unknown, null signature, empty references. The question may
contain a mistaken value: actual records override that value. Never invent it.

candidate_comparison: TASK.source_observation is the actual source fact from the
same Reader. Compare ONLY the requested owner with that fact in the same semantic
role, scope and units. Return question_id and that candidate's observation only.
Support means compatible comparable evidence; Conflict requires explicit
incompatible comparable evidence; absence, unclear scope and unavailable pixels
mean Unknown. A shared place/type/neighbor is not evidence of a different requested
role, nor proof of identity. Different multivalued neighbors alone do not establish
Conflict. Names identify handles and guide comprehension, never substitute for
recorded or visible facts. Identical local evidence must receive the same comparison
standard regardless of handle order or other candidates. Cite only this candidate's
supplied owner records. Non-Unknown requires its actual fact in signature and owner
references. Unknown requires null signature and empty references.

For relations preserve roles: 'in p: X' means X --p--> owner; 'out p: X' means
owner --p--> X. Equivalent roles can use inverse encodings in different graphs.
For visual, observations must come from actual pixels; names and other modalities
are not visual facts. Never select an entity, output probabilities or assume a
missing value is a contradiction. Follow the supplied schema exactly."""


def obj(properties):
    return {'type': 'object', 'properties': properties, 'required': list(properties),
            'additionalProperties': False}


def local_payload(payload, phase, handle=None, source_observation=None):
    task = deepcopy(payload['TASK'])
    task['execution_phase'] = phase
    owners = ['SRC'] if handle is None else ['SRC', handle]
    task['candidates'] = [deepcopy(c) for c in task['candidates']
                          if c['handle'] == handle]
    if source_observation is not None:
        task['source_observation'] = deepcopy(source_observation)
    result = {'TASK': task,
              'RECORDS': {h: deepcopy(payload['RECORDS'][h]) for h in owners},
              'READER_ROUTE': payload['READER_ROUTE']}
    if 'RETRIEVAL_AUDIT' in payload:
        result['RETRIEVAL_AUDIT'] = {h: deepcopy(payload['RETRIEVAL_AUDIT'][h])
                                    for h in owners if h in payload['RETRIEVAL_AUDIT']}
    if 'FORMAT_CORRECTION' in payload:
        result['FORMAT_CORRECTION'] = payload['FORMAT_CORRECTION']
    return result


def local_images(images, owners):
    return [(label, path) for label, path in images
            if label.split('.', 1)[0] in owners]


def execute_isolated_reader(client, role, payload, images, schema, question, batch_size=2,
                            canonicalize_refs=False):
    if batch_size < 1 or batch_size > 2:
        raise ValueError('Isolated Reader batches are bounded to one or two owners')
    props = schema['properties']
    if 'source_observation' not in props or 'candidate_observations' not in props:
        raise ValueError('Source-first execution requires the verbose joint Reader schema')
    source_schema = obj({k: deepcopy(props[k]) for k in ('question_id', 'source_observation')})
    source_result = client(role, local_payload(payload, 'source_fact'),
                           local_images(images, {'SRC'}), source_schema)
    if source_result.get('question_id') != question['question_id']:
        raise ValueError('Source Reader question_id mismatch')
    result = {'question_id': question['question_id'],
              'source_observation': source_result['source_observation'],
              'candidate_observations': {h: deepcopy(UNKNOWN) for h in LABELS}}
    # Reuse the original SRC target/owner/reference checks before any comparison.
    checked = canonicalize_joint_reader_refs(result)[0] if canonicalize_refs else result
    normalized = normalize_joint_reader(checked, question, payload['RECORDS'])
    if not normalized.get('valid') or not normalized.get('source_available'):
        return result, []
    result['candidate_observations'] = {}
    requests, handles, invalid = [], [], []
    for h in LABELS:
        if not payload['RECORDS'][h]:
            # There is no record/image to inspect; this is the existing absence
            # contract, not an invented negative observation.
            result['candidate_observations'][h] = deepcopy(UNKNOWN)
            continue
        candidate_schema = obj({
            'question_id': deepcopy(props['question_id']),
            'candidate_observations': obj({h: deepcopy(
                props['candidate_observations']['properties'][h])})})
        requests.append((role, local_payload(payload, 'candidate_comparison', h,
                                             normalized['source_observation']),
                         local_images(images, {'SRC', h}), candidate_schema))
        handles.append(h)
    for start in range(0, len(requests), batch_size):
        chunk = requests[start:start+batch_size]
        outputs = client.batch(chunk) if len(chunk) > 1 else [client(*chunk[0])]
        if len(outputs) != len(chunk):
            raise ValueError('Reader batch omitted an owner response')
        for h, output in zip(handles[start:start+batch_size], outputs):
            if isinstance(output, Exception):
                invalid.append(h)
                result['candidate_observations'][h] = deepcopy(UNKNOWN)
                continue
            if output.get('question_id') != question['question_id']:
                invalid.append(h)
                result['candidate_observations'][h] = deepcopy(UNKNOWN)
                continue
            observations = output.get('candidate_observations', {})
            if set(observations) == {h}:
                result['candidate_observations'][h] = observations[h]
            else:
                invalid.append(h)
                result['candidate_observations'][h] = deepcopy(UNKNOWN)
    # Invalid handles are returned separately, so the caller excludes them
    # from the unchanged likelihood update instead of treating parser failure
    # as a genuine Unknown observation.
    return result, invalid
