"""Opt-in, frozen-cohort Qwen3-VL test of the partition-selector prototype."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

from hypothesis_partition import LABELS
from partition_model_adapter import (
    HANDLES, acquire_source_question, acquire_joint_question, check_source_receipt,
    generated_source_query_available, prediction_batches,
)
from partition_v2_contracts import (
    build_predictor_payload, choose_question_multiway,
    decode_grounded_predictions, grounded_prediction_schema,
    source_receipt_schema,
)
from evsi import select_mn_question, update_beliefs
from sequential_reader_execution import execute_isolated_reader, ISOLATED_READER_PROMPT
from candidate_conditioned_predictor import forecast_questions, FORECAST_TASK_PROMPT
from sequential_contracts import (
    COMPARABILITY_CODES, MAX_GENERATED_QUESTIONS_PER_MODALITY, MODALITIES,
    decode_mn_question_generation, decode_questions_without_mn, generated_query_key, joint_reader_schema,
    compact_joint_reader_schema, expand_compact_joint_reader,
    reference_set_reader_schema, canonicalize_joint_reader_refs, fact_first_reader_schema,
    cited_original_records,
    missing_modality_reader_schema,
    mn_question_generation_schema,
    normalize_joint_reader, observations_to_categories,
)
from sequential_policy import (
    DEFAULT_STOPPING, ROW_PREDICTOR_PROMPT, OBJECT_PREDICTOR_PROMPT,
    GROUNDED_SHORT_PREDICTOR_PROMPT, QUESTION_ONLY_PROMPT,
    LITERAL_QUERY_INSTRUCTION,
    CANDIDATE_QUERY_INSTRUCTION,
    PREDICTIVE_UNKNOWN_INSTRUCTION,
    FACT_FIRST_READER_INSTRUCTION,
    decision_query_prompt,
    fixed_question_quota_schema, fixed_question_quota_items,
    known_unavailable_handles,
    BALANCED_MN_EXAMPLE_PROMPT, before_generation_stop,
    compact_predictor_context, evidence_separation, evsi_stopping, choice_evidence_stop,
    observation_context,
    expand_row_generation, row_generation_schema, weak_attribute_question_reason,
)

AGENT = Path(__file__).resolve().parent
DEFAULT_SOURCE = Path('output/qwen_clip_h10_agent_1000_each_20261215/agent_source').resolve()
PYTHON39 = Path(sys.executable)
METHOD = 'dynamic_question_pool_tok512_scope_grounded_notes3_full_budget2_allpixels_receipts'
PREDICTOR_BUDGET = 8192
# Compact O/M/N output has a bounded upper size; keep headroom for two
# questions while preventing the old prose-heavy format from running to 4K.
SEQUENTIAL_PREDICTOR_BUDGET = 3072
SEQUENTIAL_READER_BUDGET = 2048
SOURCE_ONLY_READER_PROMPT = (
    'You are a source evidence reader. Inspect only the supplied SRC evidence '
    'and answer the selected verification question. Do not assess candidate '
    'entities, identity, support, conflict, association, or candidate states. '
    'Return only question_id and source_observation. source_observation has '
    'status observable, unknown, or not_comparable; signature is a short '
    'canonical fact only when status is observable; evidence_refs contains '
    'only supplied SRC record/image IDs. Do not assess A-J, identity, support, '
    'conflict, or association. For an observable attribute/relation answer, '
    'cite the selected source target. For visual, cite SRC.image.full. '
    'Use unknown when the supplied source has no usable observation; use '
    'not_comparable when it was inspected but cannot be compared with the '
    'question target. Both unavailable statuses require a null signature and '
    'empty evidence_refs.'
)


def read(path):
    return json.loads(Path(path).read_text())


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


@lru_cache(maxsize=None)
def sha(path):
    path = Path(path)
    # The V38 source contains thousands of large image files on GPFS.  A
    # metadata fingerprint avoids a second full image scan during preparation
    # and worker preflight while still detecting replacement or truncation.
    if os.environ.get('V38_FAST_PREPARE') == '1' and path.stat().st_size > 1_000_000:
        stat = path.stat()
        return f'stat:{stat.st_size}:{stat.st_mtime_ns}'
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize_mn_quality(predictions, beliefs, labels=LABELS):
    """Log model-facing M/N diagnostics without altering EVSI inputs."""
    rows = []
    for prediction in predictions:
        candidate = prediction['candidate_predictions']
        m_vectors = [tuple(candidate[h]['M']) for h in labels]
        n_vectors = [tuple(candidate[h]['N']) for h in labels]
        comparability = [COMPARABILITY_CODES.get(candidate[h].get('O'), 'not_emitted') for h in labels]
        m_unknown = [candidate[h]['M'][2] for h in labels]
        n_unknown = [candidate[h]['N'][2] for h in labels]
        separations = [sum(abs(candidate[h]['M'][i] - candidate[h]['N'][i])
                           for i in range(3)) for h in labels]
        priority = prediction.get('priority_candidates', [])
        ranked = [h for h, _ in sorted(beliefs.items(), key=lambda item: (-item[1], item[0]))]
        rows.append({
            'question_id': prediction['question_id'],
            'modality': prediction.get('modality'),
            'priority_candidates': priority,
            'priority_in_top4': bool(priority and set(priority) <= set(ranked[:4])),
            'm_unique': len(set(m_vectors)),
            'n_unique': len(set(n_vectors)),
            'mean_m_unknown': sum(m_unknown) / len(m_unknown),
            'mean_n_unknown': sum(n_unknown) / len(n_unknown),
            'mean_m_n_l1': sum(separations) / len(separations),
            'max_m_n_l1': max(separations),
            'candidate_specific': len(set(m_vectors)) > 1 or len(set(n_vectors)) > 1,
            'extreme_branch_count': sum(
                int(max(candidate[h][branch]) >= .95)
                for h in labels for branch in ('M', 'N')),
            'comparability_counts': {value: comparability.count(value)
                                     for value in sorted(set(comparability))},
            'n_zero_unknown_count': sum(candidate[h]['N'][2] == 0 for h in labels),
        })
    return {
        'questions': rows,
        'count': len(rows),
        'candidate_specific_count': sum(row['candidate_specific'] for row in rows),
        'shared_mn_count': sum(not row['candidate_specific'] for row in rows),
        'priority_top4_count': sum(row['priority_in_top4'] for row in rows),
        'mean_m_unknown': (sum(row['mean_m_unknown'] for row in rows) / len(rows)
                           if rows else 0.0),
        'mean_n_unknown': (sum(row['mean_n_unknown'] for row in rows) / len(rows)
                           if rows else 0.0),
        'mean_m_n_l1': (sum(row['mean_m_n_l1'] for row in rows) / len(rows)
                        if rows else 0.0),
        'extreme_branch_count': sum(row['extreme_branch_count'] for row in rows),
        'comparability_counts': {
            value: sum(row['comparability_counts'].get(value, 0) for row in rows)
            for value in sorted({value for row in rows for value in row['comparability_counts']})},
        'n_zero_unknown_count': sum(row['n_zero_unknown_count'] for row in rows),
    }


def choose_question_for_strategy(selection, predictions, strategy, case, round_id,
                                 fixed_order_cursor=0, random_seed=0):
    """Choose among the same generated candidates without changing EVSI math."""
    if strategy in {'adaptive_evsi', 'llm_selection', 'llm_selection_no_mn'}:
        return selection.get('selected_question_id'), fixed_order_cursor
    if not predictions:
        return None, fixed_order_cursor
    if strategy == 'fixed_order':
        order = ('attribute', 'relation', 'visual')
        for offset in range(len(order)):
            index = (fixed_order_cursor + offset) % len(order)
            modality = order[index]
            candidate = next((item for item in predictions
                              if item.get('modality') == modality), None)
            if candidate is not None:
                return candidate['question_id'], (index + 1) % len(order)
        return None, fixed_order_cursor
    if strategy == 'random':
        # Seed zero preserves the historical draw; extra seeds are declared
        # before evaluation rather than selected using accuracy.
        seed_suffix = '' if random_seed == 0 else ':seed:' + str(random_seed)
        digest = hashlib.sha256(
            (f'{case}:round:{round_id}:adaptive-control-random-v1' + seed_suffix).encode()).digest()
        index = int.from_bytes(digest[:8], 'big') % len(predictions)
        return predictions[index]['question_id'], fixed_order_cursor
    raise ValueError('Unknown selection strategy: ' + str(strategy))


def original_choice_records(evidence, preview):
    """Full-record one-shot control; no retrieval, row cap, or fabricated facts.

    Keep owner IDs, names and exactly the same preview image channel as the
    other arms. This deliberately larger text-information budget is audited
    separately from the matched-budget acquisition comparisons.
    """
    records, audit = deepcopy(preview), {}
    for handle in HANDLES:
        records[handle]['name'] = list(evidence.names[handle])
        audit[handle] = {}
        for modality, field in (('attribute', 'attributes'), ('relation', 'relations')):
            rows = evidence.indices[handle, modality].rows
            # Match the retained Preview=5 presentation exactly, only remove
            # its row cap. Keep the complete original string once instead of
            # expanding repetitive JSON predicate/direction/value keys. This
            # avoids a long-context baseline failing due to serialization
            # overhead while preserving every original fact and owner ID.
            records[handle][field] = [{'id': row['id'], 'text': row['raw']} for row in rows]
            audit[handle][modality] = {
                'total_original_rows': len(rows), 'supplied_rows': len(rows),
                'evidence_refs': [row['id'] for row in rows], 'truncated': False,
                'presentation': 'complete_original_text_with_owner_id'}
    return records, audit


def original_choice_blocks(records, subjects):
    """Show every owner-scoped original once without JSON-inside-JSON rows."""
    lines = []
    for handle in LABELS + ('SRC',):
        record = records[handle]
        lines.extend(['RECORD ' + handle,
                      '[' + handle + '.record] ' + json.dumps(subjects[handle], ensure_ascii=False),
                      '[' + handle + '.name] ' + '; '.join(record['name'])])
        for field in ('attributes', 'relations'):
            lines.extend('[' + row['id'] + '] ' + row['text'] for row in record[field])
        lines.extend('[' + image['id'] + '] image available' for image in record['images'])
        lines.append('END RECORD ' + handle)
    return '\n'.join(lines)


def expand_sequential_preview(preview, evidence, tokenizer, limit=5, token_limit=160,
                              individual_rows=False, sync_images=False):
    """Apply the frozen random-preview sampling rule with a larger cap.

    The source preview files are historical artifacts and may still contain
    the old cap.  Sequential runs expand them in memory from the same indexed
    records and retain the original image references.
    """
    expanded = deepcopy(preview)
    audit = {}
    import random
    for handle in HANDLES:
        visible = expanded.setdefault('random', {}).setdefault(handle, {})
        visible['name'] = list(evidence.names[handle])
        audit[handle] = {}
        for modality, key in (('attribute', 'attributes'), ('relation', 'relations')):
            all_rows = evidence.indices[handle, modality].rows
            seed_text = json.dumps([20261002, evidence.handles[handle], modality], ensure_ascii=False)
            seed = int(hashlib.sha256(seed_text.encode()).hexdigest(), 16)
            positions = sorted(random.Random(seed).sample(range(len(all_rows)), min(limit, len(all_rows))))
            selected = [all_rows[position] for position in positions]
            raw = [row['raw'] for row in selected]
            joined = '; '.join(raw)
            encoded = tokenizer.encode(joined, add_special_tokens=False)
            text = tokenizer.decode(encoded[:token_limit], skip_special_tokens=True)
            if individual_rows:
                # Keep the same sampled five rows and order, but make record
                # boundaries explicit. Some original literals are incomplete;
                # joining them with semicolons makes the next predicate look
                # like part of the preceding value.
                visible[key] = [{'id': row['id'], 'text': row['raw']}
                                for row in selected]
                visible_refs = [row['id'] for row in selected]
            else:
                visible[key] = [{'id': handle + '.' + modality + '.preview', 'text': text}] if text else []
                visible_refs = []
                for i, row in enumerate(selected):
                    prefix = '; '.join(raw[:i]) + ('; ' if i else '')
                    if len(tokenizer.encode(prefix, add_special_tokens=False)) >= token_limit:
                        break
                    visible_refs.append(row['id'])
            audit[handle][modality] = {
                'total_original_rows': len(all_rows),
                'sampled_rows': len(selected),
                'supplied_rows': len(visible_refs),
                'evidence_refs': visible_refs,
                'sampled_evidence_refs': [row['id'] for row in selected],
                'truncated': len(all_rows) > len(selected),
                'limit': limit,
                'token_limit': token_limit,
                'token_truncated': not individual_rows and len(encoded) > token_limit,
                'presentation': 'individual_original_rows' if individual_rows else 'aggregated_text',
                'sampling_positions': positions,
                'sampling_seed_sha256': hashlib.sha256(seed_text.encode()).hexdigest(),
            }
        current_images = [{'id': handle + '.image.preview'}] if handle in evidence.images else []
        if sync_images:
            visible['images'] = current_images
        else:
            visible.setdefault('images', current_images)
    audit['limit'] = limit
    audit['individual_rows'] = individual_rows
    audit['image_handles'] = sorted(evidence.images)
    expanded['PREVIEW_AUDIT'] = audit
    return expanded, audit


def frozen_tasks(source, n, dataset=None, keys=None):
    """Select only from an explicitly frozen diagnostic cohort."""
    manifest = source / 'frozen_cohort.json'
    if not manifest.exists():
        manifest = source / 'dynamic_question_pool_report_frozen248.json'
    frozen = read(manifest) if manifest.exists() else {}
    excluded = {(x['dataset'], x['key']) for x in frozen.get('excluded', [])}
    groups = {}
    for task in read(source / 'tasks.json'):
        if dataset and task.get('dataset') != dataset:
            continue
        if keys and task.get('key') not in keys:
            continue
        if (task['dataset'], task['key']) in excluded:
            continue
        groups.setdefault(task['dataset'], []).append(task)
    tasks = []
    while len(tasks) < n and any(groups.values()):
        for group in groups.values():
            if group and len(tasks) < n:
                tasks.append(group.pop(0))
    if not tasks:
        raise ValueError('No frozen tasks')
    return tasks


def historical_decision_path(source, case):
    preferred = source / 'runs' / case / METHOD / 'decision.json'
    if preferred.exists():
        return preferred
    folder = source / 'runs' / case
    for candidate in sorted(folder.glob('*/decision.json')):
        if candidate.parent.name == 'no_acquisition':
            continue
        value = read(candidate)
        if 'global_question_pool' in value:
            return candidate
    raise FileNotFoundError('No historical question-pool decision for ' + case)


def prepare(args):
    if getattr(args,'candidate_conditioned_predictor',False) and not (
            args.policy_mode=='sequential_evsi'
            and
            getattr(args,'matched_initial_information',False)
            and getattr(args,'known_absence_constraint',False)
            and args.sequential_context=='compact_clean'):
        raise ValueError('Candidate-conditioned execution requires matched compact information and known absence contract')
    if getattr(args,'known_absence_constraint',False) and not (
            getattr(args,'matched_initial_information',False) and args.sequential_context=='compact_clean'):
        raise ValueError('Known-absence constraint requires matched compact initial information')
    import math
    question_limit = getattr(args, 'questions_per_modality', 2)
    if getattr(args, 'matched_initial_information', False):
        if args.sequential_context != 'compact_clean':
            raise ValueError('Matched initial information requires compact_clean context')
        args.choice_images = 'individual'
    if question_limit not in (1, 2):
        raise ValueError('Questions per modality must be exactly one or two')
    if getattr(args, 'early_stop', 'none') != 'none':
        args.checkpoint_choice = True
        if args.early_stop == 'evidence':
            args.planner_stop_advice = True
    for option, default in [('stop_posterior', .95), ('stop_margin', .5), ('stop_evsi', .005)]:
        value = getattr(args, option, default)
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError('Stopping thresholds must be finite probabilities: '+option)
    if args.budget < 0:
        raise ValueError('Reader budget must be nonnegative')
    if getattr(args, 'choice_records', 'preview5') == 'all_original' and args.budget != 0:
        raise ValueError('Full-record one-shot is a zero-acquisition-budget control')
    devices_per_worker = getattr(args, 'gpus_per_worker', 2)
    if args.n <= 0 or not 1 <= args.workers <= 8 // devices_per_worker:
        raise ValueError('Worker count must fit the eight available GPUs')
    if args.gpu_offset < 0 or args.gpu_offset + devices_per_worker * min(args.workers, args.n) > 8:
        raise ValueError('Requested workers must fit devices 0 through 7')
    if args.root.exists():
        raise FileExistsError('Use a fresh pilot directory: ' + str(args.root))
    keys = {key for key in (args.keys or '').split(',') if key}
    if getattr(args, 'task_manifest', None):
        manifest = read(args.task_manifest)
        if Path(manifest['source']).resolve() != args.source.resolve():
            raise ValueError('Task manifest points to a different frozen source')
        group = getattr(args, 'task_group', None)
        if group not in manifest['groups']:
            raise ValueError('Task group is missing from frozen manifest')
        selected = manifest['groups'][group]
        tasks = [item['task'] for item in selected]
        if len(tasks) != args.n or len({(t['cohort'], t['key']) for t in tasks}) != len(tasks):
            raise ValueError('Task manifest count or uniqueness mismatch')
        source_tasks = {(t['cohort'], t['key']): t for t in read(args.source / 'tasks.json')}
        for item in selected:
            task = item['task']
            case = (task['cohort'], task['key'])
            if source_tasks.get(case) != task:
                raise ValueError('Task manifest item differs from frozen source: ' + str(case))
            path = args.source / 'inputs' / task['cohort'] / (task['key'] + '.json')
            if item.get('input_sha256') != sha(path):
                raise ValueError('Frozen manifest input hash changed: ' + str(case))
    else:
        tasks = frozen_tasks(args.source, args.n, args.dataset, keys or None)
    args.root.mkdir(parents=True)
    snapshot = args.root / 'code_snapshot'
    shutil.copytree(AGENT, snapshot, ignore=shutil.ignore_patterns('__pycache__'))
    prompts = args.root / 'prompts'
    shutil.copytree(args.source / 'prompts', prompts)
    shutil.copy2(AGENT / 'prompts/partition_predictor.system.txt',
                 prompts / 'partition_predictor.system.txt')
    for modality in ('attribute', 'relation', 'visual'):
        (prompts / (modality + '_scope_grounded.system.txt')).write_text(
            SOURCE_ONLY_READER_PROMPT + '\n')
    if args.policy_mode == 'sequential_evsi':
        for role, text in (('sequential_predictor', SEQUENTIAL_PREDICTOR_PROMPT),
                           ('sequential_reader', SEQUENTIAL_READER_PROMPT)):
            (prompts / (role + '.system.txt')).write_text(text + '\n')
        (prompts / 'question_selector.system.txt').write_text(
            QUESTION_SELECTOR_PROMPT + '\n')
        for modality in MODALITIES:
            (prompts / ('sequential_reader_' + modality + '.system.txt')).write_text(
                (ISOLATED_READER_PROMPT if getattr(args, 'isolated_reader', False)
                 else SEQUENTIAL_READER_PROMPT) +
                ('\n' + FACT_FIRST_READER_INSTRUCTION if getattr(args, 'fact_first_reader', False) else '') +
                (COMPACT_READER_WIRE_RULE if getattr(args, 'compact_reader_wire', False) else '') + '\n')
            (prompts / ('sequential_reader_' + modality + '_verbose_fallback.system.txt')).write_text(
                SEQUENTIAL_READER_PROMPT + '\n')
        choice_prompt = (SEQUENTIAL_CHOICE_PROMPT if args.choice_reference == 'frozen'
                         else SEQUENTIAL_CHOICE_PROMPT_NO_REFERENCE)
        if getattr(args, 'receipt_original_evidence', False):
            choice_prompt += ('\nWhen a Receipt includes cited_records, these are the actual '
                'already-acquired originals behind its references. Check the signature and '
                'comparison against those records. A generated question can contain a wrong '
                'literal or role; the original fact is authoritative. Matching predicate '
                'spellings with different semantic scopes/units are inconclusive. Do not '
                'treat a Reader status as stronger evidence than its cited factual content.\n')
        if getattr(args, 'predictor_encoding', 'object') in {'rows', 'pairs'}:
            predictor_prompt = ROW_PREDICTOR_PROMPT
            if question_limit == 1:
                predictor_prompt = predictor_prompt.replace(
                    'Generate up to two NEW executable questions for this MODALITY from SRC\nand all A-J previews.',
                    'Generate exactly one NEW executable question for this MODALITY from SRC and all A-J previews when a useful, grounded question exists; otherwise return an empty questions array.')
            if getattr(args, 'balanced_mn_examples', False):
                predictor_prompt = (predictor_prompt.split('Return JSON only:', 1)[0]
                                    + BALANCED_MN_EXAMPLE_PROMPT)
            if (getattr(args, 'ground_query_schema', False)
                    or getattr(args, 'strict_source_token_prompt', False)):
                predictor_prompt += ('\nFor attribute and relation machine queries, copy query.focus '
                    'as one exact SRC predicate token from VISIBLE_SOURCE_QUERY_HINTS. '
                    'For a concrete relation neighbor, copy source_neighbor in its original '
                    'SRC language without translation and use the matching direction. '
                    'The natural-language question may explain the fact in another language. '
                    'Do not assert a particular SRC value unless it is visible; otherwise '
                    'ask whether the candidate agrees with the actual SRC original value. '
                    'An earlier all-Unknown receipt is query-specific: a new same-modality '
                    'question needs its own comparable evidence, otherwise predict substantial Unknown.\n')
            if getattr(args, 'discriminative_one_prompt', False):
                predictor_prompt += ('\nWhen the fixed quota is one, silently compare at least two '
                    'different SRC-anchored targets before emitting the one question. Favor a '
                    'query whose visible candidate facts could separate still-plausible A-J '
                    'hypotheses in the SAME role and scope. A widely shared war, country, '
                    'type or other common relation is weak even if many candidates can answer. '
                    'A candidate-only value is not an observed SRC value: never claim a '
                    'quoted literal is the SRC value unless it appears in the visible SRC '
                    'preview. If the value is not visible, ask for agreement with the actual '
                    'SRC original value, which Reader will retrieve. Do not manufacture '
                    'M/N separation to make a weak question appear valuable.\n')
            if getattr(args, 'predictor_encoding', 'object') == 'pairs':
                predictor_prompt = predictor_prompt.replace(
                    'maps EXACTLY A-J to [O,M,N]. O is D=direct comparable,\nN=no comparable evidence, A=ambiguous/low quality, S=shared/nonunique.',
                    'maps EXACTLY A-J to [M,N]; do not emit O codes.').replace(
                    'each A-J candidate row is [O,M,N]', 'each A-J candidate row is [M,N]').replace(
                    '"A":["D","80,10,10","15,65,20"]', '"A":["80,10,10","15,65,20"]')
            if getattr(args, 'predictor_prompt_version', 'legacy') == 'grounded_short':
                predictor_prompt = GROUNDED_SHORT_PREDICTOR_PROMPT.replace('{QUOTA}', str(question_limit))
                if getattr(args, 'predictor_encoding', 'object') != 'pairs':
                    raise ValueError('grounded_short requires pairs encoding')
            if getattr(args, 'selection_strategy', 'adaptive_evsi') == 'llm_selection_no_mn':
                predictor_prompt = QUESTION_ONLY_PROMPT.replace('{QUOTA}', str(question_limit))
            if getattr(args, 'copy_visible_query_literals', False):
                predictor_prompt += '\n' + LITERAL_QUERY_INSTRUCTION
            if getattr(args, 'separate_candidate_query', False):
                predictor_prompt += '\n' + CANDIDATE_QUERY_INSTRUCTION
            if (getattr(args, 'predictive_unknown_semantics', False) and
                    getattr(args, 'selection_strategy', 'adaptive_evsi') != 'llm_selection_no_mn'):
                predictor_prompt += '\n' + PREDICTIVE_UNKNOWN_INSTRUCTION
            if getattr(args, 'matched_initial_information', False):
                predictor_prompt = predictor_prompt.replace(
                    'candidate_modality_counts is exactly zero',
                    'candidate_modality_available is false')
            if getattr(args, 'predictor_prompt_version', 'legacy') == 'decision_query':
                if getattr(args, 'predictor_encoding', 'object') != 'rows':
                    raise ValueError('decision_query requires rows encoding')
                if not (getattr(args, 'sequential_context', '') == 'compact_clean' and
                        getattr(args, 'matched_initial_information', False) and
                        getattr(args, 'separate_candidate_query', False)):
                    raise ValueError('decision_query requires matched compact context and candidate query terms')
                predictor_prompt = decision_query_prompt(question_limit,
                    no_mn=getattr(args, 'selection_strategy', 'adaptive_evsi') == 'llm_selection_no_mn')
            if getattr(args, 'candidate_conditioned_predictor', False):
                predictor_prompt = (QUESTION_ONLY_PROMPT.replace('{QUOTA}',str(question_limit))+
                    '\n'+LITERAL_QUERY_INSTRUCTION+'\n'+CANDIDATE_QUERY_INSTRUCTION)
                (prompts/'sequential_predictor_mn.system.txt').write_text(
                    'You perform the conditional-observation task of the same Predictor. '+
                    FORECAST_TASK_PROMPT.split('For mn_forecast,',1)[1]+'\n')
            if getattr(args, 'strict_question_quota', False):
                predictor_prompt += (f'\nFor the question-generation task only, fixed quota wire contract: questions must be an array '
                    f'of exactly {question_limit} distinct executable questions. If that many '
                    'useful grounded questions cannot be proposed, return {"questions":null}. '
                    'Null means abstention; do not emit a partly filled array, redundant '
                    'queries, invented evidence or artificial M/N separation to fill the quota.\n')
            (prompts / 'sequential_predictor.system.txt').write_text(predictor_prompt + '\n')
        elif getattr(args, 'sequential_context', 'legacy') == 'compact_clean':
            (prompts / 'sequential_predictor.system.txt').write_text(OBJECT_PREDICTOR_PROMPT + '\n')
        if getattr(args, 'planner_stop_advice', False):
            choice_prompt += ('\nAlso return continue_acquisition (boolean). Decide whether another '
                'evidence acquisition is useful from current real evidence. Request continuation '
                'for unresolved alternatives, inconsistent facts, mostly Unknown observations or '
                'unsupported beliefs. Stop only when current evidence and initial preview resolve '
                'the identity sufficiently. Do not trust a concentrated belief alone. The program '
                'requires owner-grounded evidence before accepting your stop request. This is '
                'a stopping recommendation; URI remains your entity choice. Another round costs '
                'three Predictor calls plus a Reader. If the chosen entity has a readable SRC '
                'comparison with owner-valid Support, a competing entity has an explicit Conflict, '
                'no other candidate is supported on that query, and the initial evidence agrees, '
                'return continue_acquisition=false. Unknown low-plausibility alternatives alone '
                'do not require another round. Continue when a supported competitor or concrete '
                'contradictory evidence leaves the identity unresolved.\n')
        (prompts / 'planner_choice.system.txt').write_text(choice_prompt + '\n')
        compact_output = getattr(args, 'compact_output_prompt', 'none')
        if compact_output != 'none':
            roles = ['sequential_predictor']
            if compact_output == 'all':
                roles += ['sequential_reader_' + m for m in MODALITIES]
            for role in roles:
                path = prompts / (role + '.system.txt')
                path.write_text(path.read_text() + '\nSerialize the complete answer as compact JSON '
                    'on ONE line: no indentation, line breaks, or whitespace outside quoted '
                    'strings. Preserve normal spaces inside question and factual strings. '
                    'Keep every required candidate, probability, observation and citation. '
                    'This is a formatting instruction only.\n')
    inputs = {}
    for task in tasks:
        case = task['cohort'] + '/' + task['key']
        for folder in ('inputs', 'previews', 'priors'):
            path = args.source / folder / (case + '.json')
            inputs[str(path)] = sha(path)
        if args.policy_mode != 'sequential_evsi':
            historical = historical_decision_path(args.source, case)
            inputs[str(historical)] = sha(historical)
        if args.policy_mode != 'sequential_evsi' or args.choice_reference == 'frozen':
            baseline = args.source / 'runs' / case / 'no_acquisition' / 'decision.json'
            inputs[str(baseline)] = sha(baseline)
        index = args.source / 'image_indices' / (task['cohort'] + '.json')
        inputs[str(index)] = sha(index)
        raw = read(args.source / 'inputs' / (case + '.json'))
        image_index = read(index)
        paths = [image_index[uri] for uri in
                 [raw['source']] + raw['baseline']['rank'][:10]
                 if uri in image_index and Path(image_index[uri]).is_file()]
        paths += [path for _, path in read(
            args.source / 'previews' / (case + '.json'))['images']]
        for path in paths:
            inputs[str(path)] = sha(path)
    dump(args.root / 'tasks.json', tasks)
    sequential = getattr(args, 'policy_mode', 'partition') == 'sequential_evsi'
    selection_strategy = getattr(args, 'selection_strategy', 'adaptive_evsi')
    no_mn = sequential and selection_strategy == 'llm_selection_no_mn'
    choice_reference = getattr(args, 'choice_reference', 'frozen')
    if selection_strategy not in {'adaptive_evsi', 'fixed_order', 'random',
                                  'llm_selection', 'llm_selection_no_mn'}:
        raise ValueError('Unknown selection strategy: ' + selection_strategy)
    dump(args.root / 'protocol.json', {
        'source': str(args.source), 'n': len(tasks), 'dataset': args.dataset,
        'task_manifest': str(args.task_manifest) if getattr(args, 'task_manifest', None) else None,
        'task_manifest_sha256': sha(args.task_manifest) if getattr(args, 'task_manifest', None) else None,
        'task_group': getattr(args, 'task_group', None),
        'policy_mode': getattr(args, 'policy_mode', 'partition'),
        'workers': min(args.workers, len(tasks)), 'budget': args.budget,
        'gpus_per_worker': devices_per_worker,
        'gpu_offset': args.gpu_offset,
        'model': read(args.source / 'runtime_model.json'),
        'question_pool': ('Fresh generated questions each round; no historical pool.' if sequential
                          else 'Same frozen IDs/text, all currently available questions.'),
        'prediction_inputs': ('Generation sees all SRC/A-J Preview, names, belief and cross-modal observations; '
                              'every candidate then receives a fixed-question conditional forecast from SRC/own Preview '
                              'and real history, without any belief or derived-priority input.'
                              if getattr(args,'candidate_conditioned_predictor',False) else
                              'One modality-scoped free question-generation call sees names, five-row same-modality preview, '
                              'current beliefs and complete cross-modal receipts; visual also receives real image previews '
                              'and cannot treat names or other modalities as visual facts.'
                              if sequential else
                              'One modality-scoped preview/past-receipt context per Predictor batch; no names or other modalities.'),
        'prediction_batching': ('One question-generation call per available modality; full method additionally forecasts '
                                'all ten candidates per generated question in batches of4. No-M/N makes no forecast calls.'
                                if getattr(args,'candidate_conditioned_predictor',False) else
                                f'Exactly one call per modality with a fixed quota of {question_limit} generated question(s); unavailable modalities are skipped.'
                                if sequential else
                                'Output-budget batching within each modality; no question sampling or modality quotas.'),
        'prediction_encoding': ('No likelihood prediction: question-only generation.' if no_mn else
                               'Candidate-conditioned M/N categorical likelihoods in Support, Conflict, Unknown order; '
                                'normalized percent triples on a five-point grid, decoded to probability arrays; '
                                + ('compact M/N pairs without O codes.' if getattr(args, 'predictor_encoding', 'object') == 'pairs'
                                   else 'compact O/M/N candidate rows omit per-candidate prose.')
                                if sequential else
                                'Dense per-handle observable/unknown/predictor_abstain status with modality-scoped basis_ref.'),
        'question_generation': (f'belief-aware per-modality free query generation; fixed quota {question_limit} per modality per '
                                'round (zero only if no useful executable question); '
                                + ('no M/N output; ' if no_mn else 'all A-J retain M/N output; ')
                                + 'no frozen question IDs or target refs; no cross-round modality disable.'
                                if sequential else None),
        'questions_per_modality': question_limit if sequential else None,
        'strict_question_quota': bool(getattr(args, 'strict_question_quota', False)),
        'candidate_conditioned_predictor': bool(getattr(args, 'candidate_conditioned_predictor', False)),
        'ground_query_schema': bool(getattr(args, 'ground_query_schema', False)) if sequential else None,
        'copy_visible_query_literals': bool(getattr(args, 'copy_visible_query_literals', False)),
        'separate_candidate_query': bool(getattr(args, 'separate_candidate_query', False)),
        'predictive_unknown_semantics': bool(getattr(args, 'predictive_unknown_semantics', False)),
        'fact_first_reader': bool(getattr(args, 'fact_first_reader', False)),
        'isolated_reader': bool(getattr(args, 'isolated_reader', False)),
        'receipt_original_evidence': bool(getattr(args, 'receipt_original_evidence', False)),
        'known_absence_constraint': bool(getattr(args, 'known_absence_constraint', False)),
        'individual_preview_rows': bool(getattr(args, 'individual_preview_rows', False)) if sequential else None,
        'strict_source_token_prompt': bool(getattr(args, 'strict_source_token_prompt', False)) if sequential else None,
        'compact_predictor_json': bool(getattr(args, 'compact_predictor_json', False)) if sequential else None,
        'compact_prediction_rows_json': bool(getattr(args, 'compact_prediction_rows_json', False)) if sequential else None,
        'compact_second_round_rows_json': bool(getattr(args, 'compact_second_round_rows_json', False)) if sequential else None,
        'compact_reader_wire': bool(getattr(args, 'compact_reader_wire', False)) if sequential else None,
        'canonicalize_reader_refs': bool(getattr(args, 'canonicalize_reader_refs', False)),
        'matched_initial_information': bool(getattr(args, 'matched_initial_information', False)),
        'shared_image_max_pixels': 256 * 32 * 32 if getattr(args, 'matched_initial_information', False) else None,
        'long_context_cache': getattr(args, 'long_context_cache', 'default'),
        'cache_offload_threshold': getattr(args, 'cache_offload_threshold', 16384),
        'reader_row_token_limit': getattr(args, 'reader_row_token_limit', None) if sequential else None,
        'force_eos_on_json_complete': bool(getattr(args, 'force_eos_on_json_complete', False)) if sequential else None,
        'compact_reader_fallback_support_threshold': getattr(args, 'compact_reader_fallback_support_threshold', None) if sequential else None,
        'fast_boundary_cache': bool(getattr(args, 'fast_boundary_cache', False)) if sequential else None,
        'balanced_mn_examples': bool(getattr(args, 'balanced_mn_examples', False)) if sequential else None,
        'discriminative_one_prompt': bool(getattr(args, 'discriminative_one_prompt', False)) if sequential else None,
        'selection_strategy': selection_strategy if sequential else None,
        'random_seed': getattr(args, 'random_seed', 0),
        'choice_reference': choice_reference if sequential else None,
        'sequential_context': getattr(args, 'sequential_context', 'legacy'),
        'predictor_encoding': getattr(args, 'predictor_encoding', 'object'),
        'predictor_prompt_version': getattr(args, 'predictor_prompt_version', 'legacy'),
        'compact_output_prompt': getattr(args, 'compact_output_prompt', 'none'),
        'predictor_batching': getattr(args, 'predictor_batching', 'serial'),
        'weak_question_filter': getattr(args, 'weak_question_filter', False),
        'early_stop': getattr(args, 'early_stop', 'none'),
        'checkpoint_choice': getattr(args, 'checkpoint_choice', False),
        'planner_stop_advice': getattr(args, 'planner_stop_advice', False),
        'choice_images': getattr(args, 'choice_images', 'initial_preview'),
        'choice_records': getattr(args, 'choice_records', 'preview5'),
        'neutral_policy_context': bool(getattr(args, 'neutral_policy_context', False)),
        'stopping_config': {
            **DEFAULT_STOPPING,
            'posterior_threshold': getattr(args, 'stop_posterior', .95),
            'margin_threshold': getattr(args, 'stop_margin', .5),
            'evsi_threshold': getattr(args, 'stop_evsi', .005),
        },
        'fixed_order': ['attribute', 'relation', 'visual'] if sequential and selection_strategy == 'fixed_order' else None,
        'random_seed_rule': 'sha256(cohort/key, round, policy-version, declared seed; seed zero preserves old draw)' if sequential and selection_strategy == 'random' else None,
        'selection': ('LLM selects a generated query; no M/N or EVSI is computed.' if no_mn else
                      'LLM selects a generated query; M/N EVSI is diagnostic only.' if selection_strategy == 'llm_selection' else
                      'Exact factorized M/N EVSI over all 3^10 observation vectors.'
                      if sequential else
                      'Predicted multiway partition entropy over candidate signatures; diagnostic, not Bayesian information gain.'),
        'reader': ('Joint receipt for SRC and A-J with per-handle Support, Conflict, Unknown status and evidence refs.'
                   if sequential else
                   'Source-only receipt: question_id plus source_observation; candidate state updates are separate.'),
        'collect_all_proposals': bool(getattr(args, 'collect_all_proposals', False)),
        'collect_all_proposals_rounds': int(getattr(args, 'collect_all_proposals_rounds', 1)),
        'candidate_update': ('Uniform 0.1 belief retained; no likelihood update.' if no_mn else
                             'Likelihood-weighted belief transition; all Top-10 candidates remain active.'
                             if sequential else
                             'Keep all Top-10; no unvalidated irreversible elimination.'),
        'no_selection_fallback': ('LLM Choice over the current evidence and beliefs.' if sequential else
                                  'Frozen same-input no-acquisition decision; reported separately from a new model choice.'),
        'probe_on_no_selection': (False if sequential else
                                 'One deterministic Reader-only probe; excluded from policy/Choice.'),
        'final_choice': ('LLM Choice; no posterior-argmax or dataset-specific overrides.' if sequential else
                         'Frozen fallback if no inspection succeeds; otherwise LLM Choice.'),
        **({'role_output_token_budgets': {
            'sequential_predictor': SEQUENTIAL_PREDICTOR_BUDGET,
            'sequential_reader': SEQUENTIAL_READER_BUDGET,
            'question_selector': 512,
            'planner_choice': 1024,
        }} if sequential else {}),
        'format_retry': 1,
        'ablation_flags': {
            'no_belief': os.environ.get('SEQUENTIAL_ABLATION_NO_BELIEF') == '1',
            'no_receipts': os.environ.get('SEQUENTIAL_ABLATION_NO_RECEIPTS') == '1',
        },
        'labels_in_inference': False, 'training': False, 'created_at': time.time(),
    })
    dump(args.root / 'code_sha256.json', {
        str(p.relative_to(snapshot)): sha(p) for p in snapshot.rglob('*.py')})
    dump(args.root / 'input_sha256.json', inputs)
    dump(args.root / 'prompt_sha256.json', {
        p.name: sha(p) for p in prompts.glob('*.txt')})
    print(json.dumps({'prepared': str(args.root), 'n': len(tasks)}), flush=True)


def load_model(config):
    dependency = Path('output/unified_agent_dependencies_py39').resolve()
    import torch
    from transformers import Qwen3VLForConditionalGeneration
    from unified_agent.model_backends import ComparisonVLM
    original = Qwen3VLForConditionalGeneration.from_pretrained

    def load(*args, **kwargs):
        kwargs['device_map'] = {'': 'cuda:0'} if config.get('gpus_per_worker', 2) == 1 else {
            'model.visual': 'cuda:0', 'model.language_model.embed_tokens': 'cuda:0',
            'model.language_model.rotary_emb': 'cuda:0',
            'model.language_model.norm': 'cuda:1', 'lm_head': 'cuda:1',
            **{f'model.language_model.layers.{i}': f'cuda:{int(i >= 18)}' for i in range(36)}}
        return original(*args, **kwargs)

    Qwen3VLForConditionalGeneration.from_pretrained = load
    torch.manual_seed(0)
    try:
        model = ComparisonVLM('qwen3', config['model']['path'], dependency)
    finally:
        Qwen3VLForConditionalGeneration.from_pretrained = original
    from bounded_token_outputs import mlp, norm
    for module in model.model.modules():
        if module.__class__.__name__ == 'Qwen3VLTextMLP':
            forward = module.forward
            module.forward = lambda x, f=forward: mlp(x, f, 2048)
        elif module.__class__.__name__ == 'Qwen3VLTextRMSNorm':
            forward = module.forward
            module.forward = lambda x, f=forward: norm(x, f, 2048)
    from transformers.models.qwen3_vl import modeling_qwen3_vl
    from bounded_rotary import install
    install(modeling_qwen3_vl, 2048)
    model.role_max_new_tokens = {
        'partition_predictor': PREDICTOR_BUDGET,
        'sequential_predictor': SEQUENTIAL_PREDICTOR_BUDGET,
        'sequential_reader': SEQUENTIAL_READER_BUDGET,
        **{'sequential_reader_' + m: SEQUENTIAL_READER_BUDGET
           for m in ('attribute', 'relation', 'visual')},
        'candidate_partition_validation': 4096,
        **{m + '_scope_grounded': 4096 for m in ('attribute', 'relation', 'visual')}}
    model.role_progress_interval = 256
    model.reject_duplicate_json_keys = True
    model.compact_predictor_json = bool(config.get('compact_predictor_json', False))
    model.compact_prediction_rows_json = bool(config.get('compact_prediction_rows_json', False))
    model.fast_boundary_cache = bool(config.get('fast_boundary_cache', False))
    model.force_eos_on_json_complete = bool(config.get('force_eos_on_json_complete', False))
    return model


def run_case(root, source, task, model):
    import jsonschema
    from unified_agent.modality_agents_fixed import Evidence
    from unified_agent.modality_agents_states import RoleClient
    from decision_heads import blocks
    from run_agent import extend_planning_images, final_choice_payload
    case = task['cohort'] + '/' + task['key']
    folder = root / 'runs' / case
    row = read(source / 'inputs' / (case + '.json'))
    preview = read(source / 'previews' / (case + '.json'))
    ev = Evidence(row, read(source / 'image_indices' / (task['cohort'] + '.json')))
    old = read(source / 'runs' / case / METHOD / 'decision.json')
    # Explicit allowlist: frozen answers, refs, choices and receipts cannot leak.
    pool = [{
        **{k: q[k] for k in ('question_id', 'modality', 'target_ref', 'question')},
        'status': 'pending', 'attempt_count': 0, 'last_result': None,
        'evidence_refs': [], 'coverage': None, 'shared_fraction': None,
        'discrimination_score': None,
    } for q in old['global_question_pool']]
    prompts = {p.name.split('.system.txt')[0]: p.read_text()
               for p in (root / 'prompts').glob('*.system.txt')}
    for modality in ('attribute', 'relation', 'visual'):
        prompts[modality + '_scope_grounded'] = SOURCE_ONLY_READER_PROMPT
    client = RoleClient(model, prompts, folder / 'calls', jsonschema.validate)
    priors = read(source / 'priors' / (case + '.json'))
    subjects = {h: {'uri': ev.handles[h],
                    **({'retrieval_prior': priors[ev.handles[h]]} if h != 'SRC' else {})}
                for h in HANDLES}
    receipts, acquired, rounds, attempts = [], [], [], []
    state = {h: [] for h in LABELS}
    images = list(preview['images'])
    used = set()
    stop_reason = 'budget_exhausted'

    def actual_read(question):
        payload, pixels = acquire_source_question(ev, question, model.tokenizer)
        source_ids = [row['id'] for row in payload['RECORDS']['SRC']]
        schema = source_receipt_schema(question, source_ids)
        for attempt in range(2):
            try:
                result = client(question['modality'] + '_scope_grounded', payload, pixels, schema)
                break
            except (ValueError, jsonschema.ValidationError) as error:
                if attempt:
                    return {
                        'question_id': question['question_id'],
                        'source_observation': None,
                        'valid': False,
                        'status': 'invalid_receipt',
                        'error': str(error),
                    }, payload['RECORDS'], pixels
                payload['FORMAT_CORRECTION'] = str(error)
        receipt = check_source_receipt(result, payload['RECORDS'], question)
        return receipt, payload['RECORDS'], pixels

    # The legacy partition path keeps its fixed two-round policy.  Sequential
    # pilots read their frozen budget in the separate path below.
    round_budget = 2
    for round_id in range(round_budget):
        available = [q for q in pool if q['status'] == 'pending'
                     and q['modality'] not in used]
        if not available:
            stop_reason = 'no_available_questions'
            break
        predictions = []
        invalid_predictions = []
        batch_failures = []
        batch_id = 0
        # Keep each Predictor context modality-pure. Output-budget batching is
        # still allowed within a modality, but mixed evidence is not.
        for modality in ('attribute', 'relation', 'visual'):
            modality_questions = [q for q in available if q['modality'] == modality]
            for batch in prediction_batches(modality_questions, model.tokenizer):
                batch_id += 1
                payload = build_predictor_payload(
                    preview['random'], acquired, batch, receipts)
                refs = payload['VISIBLE_REFERENCE_IDS']
                print(json.dumps({'event': 'predict', 'case': case,
                                  'round': round_id + 1, 'batch': batch_id,
                                  'modality': modality, 'questions': len(batch)}),
                      flush=True)
                decoded = []
                batch_invalid = []
                failed_batch = False
                for attempt in range(2):
                    try:
                        response = client(
                            'partition_predictor', payload,
                            images if modality == 'visual' else [],
                            grounded_prediction_schema(batch, refs))
                        decoded_result = decode_grounded_predictions(response, batch, refs)
                        decoded = decoded_result['predictions']
                        batch_invalid.extend({**item, 'failure_scope': 'question'}
                                             for item in decoded_result['invalid_predictions'])
                        break
                    except (ValueError, jsonschema.ValidationError) as error:
                        if attempt:
                            batch_failures.append({
                                'batch_id': batch_id,
                                'modality': modality,
                                'question_ids': [question['question_id'] for question in batch],
                                'error': str(error),
                            })
                            batch_invalid.extend({
                                'question_id': question['question_id'],
                                'error': 'batch inference/format failure',
                                'failure_scope': 'batch',
                            } for question in batch)
                            failed_batch = True
                            break
                        payload['FORMAT_CORRECTION'] = str(error)
                invalid_predictions.extend(batch_invalid)
                if failed_batch:
                    continue
                predictions.extend(decoded)
        selection = choose_question_multiway(predictions, LABELS)
        diagnosed = {item['question_id'] for item in selection['diagnostics']}
        invalid_by_id = {}
        for item in invalid_predictions:
            invalid_by_id.setdefault(item['question_id'], []).append(item)
        for question in available:
            if question['question_id'] in diagnosed:
                continue
            failures_for_question = invalid_by_id.get(question['question_id'], [])
            selection['diagnostics'].append({
                'question_id': question['question_id'],
                'score_name': selection['score_name'],
                'score_bits': 0.0,
                'observable_partition_entropy_bits': 0.0,
                'observable_candidates': 0,
                'unavailable_candidates': len(LABELS),
                'eligible': list(LABELS),
                'groups': {},
                'history_used_for_candidate_update': False,
                'identity_information_gain': False,
                'scorable': False,
                'reason': ('predictor_batch_failure' if any(
                    item.get('failure_scope') == 'batch' for item in failures_for_question)
                    else 'invalid_or_missing_prediction'),
            })
        selection['diagnostics'].sort(key=lambda item: item['question_id'])
        attempt = {'round_id': round_id + 1, 'questions_evaluated': len(available),
                   'selection': selection, 'predictions': predictions,
                   'invalid_predictions': invalid_predictions,
                   'batch_failures': batch_failures}
        attempts.append(attempt)
        dump(folder / 'selection_attempts.json', attempts)
        qid = selection['selected_question_id']
        # Only the sequential runner collects branches of generated questions.
        if qid is None:
            stop_reason = 'no_positive_candidate_partition'
            break
        question = next(q for q in available if q['question_id'] == qid)
        print(json.dumps({'event': 'read', 'case': case, 'question_id': qid}), flush=True)
        result, records, pixels = actual_read(question)
        source_observation = result.get('source_observation') or {}
        question.update(status=(source_observation.get('status', 'unknown')
                                if result.get('valid') else 'invalid_receipt'),
                        attempt_count=1)
        used.add(question['modality'])
        receipts.append({'agent': question['modality'], 'question_id': qid,
                         'question': question['question'], 'result': result,
                         'valid': result.get('valid', False),
                         'source_observation': source_observation,
                         'prediction': next(p for p in predictions if p['question_id'] == qid)})
        if result.get('valid'):
            acquired.append({'agent': question['modality'], 'question_id': qid,
                             'records': records})
            images = extend_planning_images(images, pixels, set(), include_all=True)
        rounds.append({'question_id': qid, 'modality': question['modality'],
                       'prediction': next(p for p in predictions if p['question_id'] == qid),
                       'reader_output': result})
        dump(folder / 'partial.json', {'rounds': rounds, 'calls': client.calls})

    # Terminal choice sees all actual policy receipts, including the last read.
    if not rounds and stop_reason == 'no_positive_candidate_partition':
        baseline = read(source / 'runs' / case / 'no_acquisition' / 'decision.json')
        result = {'task': task, 'choice': next(
                   h for h in LABELS if ev.handles[h] == baseline['uri']),
                   'uri': baseline['uri'], 'rounds': [], 'inspections': 0,
                   'stop_reason': stop_reason, 'selection_attempts': attempts,
                   'policy_calls': deepcopy(client.calls), 'labels_loaded': False,
                   'fallback': 'frozen_same_input_no_acquisition_choice',
                   'fallback_calls': baseline.get('calls', [])}
        dump(folder / 'decision.json', result)
        # A Reader probe remains diagnostic only and never changes this fallback.
        if pool:
            probe = min(pool, key=lambda q: hashlib.sha256(
                (case + ':' + q['question_id']).encode()).hexdigest())
            try:
                probe_result, _, _ = actual_read(probe)
                dump(folder / 'reader_probe.json', {
                    'diagnostic_only': True, 'excluded_from_policy_and_choice': True,
                    'question_id': probe['question_id'], 'modality': probe['modality'],
                    'result': probe_result, 'calls': client.calls[len(result['policy_calls']):]})
            except Exception:
                dump(folder / 'reader_probe_failed.json', {'error': traceback.format_exc()})
        return result

    # Terminal choice sees all actual policy receipts, including the last read.
    valid_receipts = [receipt for receipt in receipts if receipt.get('valid')]
    payload = final_choice_payload(
        blocks(preview['random'], subjects, acquired, handles=list(LABELS) + ['SRC']),
        valid_receipts, state, pool)
    choice = client('planner_choice', payload, images, {
        'type': 'object', 'properties': {'uri': {'type': 'string',
        'enum': [ev.handles[h] for h in LABELS]}}, 'required': ['uri'],
        'additionalProperties': False})
    policy_call_count = len(client.calls)
    result = {'task': task, 'choice': next(h for h in LABELS if ev.handles[h] == choice['uri']),
              'uri': choice['uri'], 'rounds': rounds, 'inspections': len(rounds),
              'stop_reason': stop_reason, 'selection_attempts': attempts,
              'policy_calls': deepcopy(client.calls), 'labels_loaded': False}
    dump(folder / 'decision.json', result)

    if not rounds and pool:
        # Diagnose Reader wiring without pretending this was the selector's action.
        probe = min(pool, key=lambda q: hashlib.sha256(
            (case + ':' + q['question_id']).encode()).hexdigest())
        try:
            probe_result, _, _ = actual_read(probe)
            dump(folder / 'reader_probe.json', {
                'diagnostic_only': True, 'excluded_from_policy_and_choice': True,
                'question_id': probe['question_id'], 'modality': probe['modality'],
                'result': probe_result, 'calls': client.calls[policy_call_count:]})
        except Exception:
            dump(folder / 'reader_probe_failed.json', {'error': traceback.format_exc()})
    return result


SEQUENTIAL_PREDICTOR_PROMPT = """You are the modality-scoped question generator and Candidate-conditioned Predictor.
This call has one MODALITY and the current SRC/A-J preview, names, beliefs, and the complete
global history of real Reader receipts. Generate zero, one, or at most two NEW questions from
the evidence. Do not select an old question ID, copy an old target_ref, or assume that a frozen
question pool exists. Each question needs a new local question_id, a concrete verification
question, and an executable structured query focus. The Reader will use that focus to search the
complete original records or the actual images, so do not cite a record ID that you have not
observed as the query target.

First identify the current ambiguity frontier from the supplied beliefs: the candidates with the
largest current beliefs and the unresolved differences between them. This only prioritizes what
the question should discriminate. Every generated question still applies to SRC and every A-J
candidate, and every A-J candidate must receive its own M/N pair. Do not filter the candidate set.

M is P(observation | this candidate is the true match, this question and evidence/history); N is
P(observation | this candidate is not the true match, this question and evidence/history). Neither
is a probability that the candidate is correct or wrong. Belief guides question focus only; never
change M/N because a candidate's belief is high or low. Both are Support, Conflict, Unknown
percentages in steps of 5 summing to 100. Return O/M/N for every A-J candidate. Do not choose an
entity or output a URI; do not copy old distributions.

Estimate each candidate separately from that candidate's visible evidence and the question. Do
not mechanically reuse one distribution for A-J. A high M/N separation is justified only when
the question and evidence support it; do not widen M/N to manufacture EVSI. Avoid 0 or 100 unless
the supplied evidence makes that outcome nearly certain. Unknown must remain high when the
question cannot be observed or compared reliably: low image quality, absent records, ambiguous
scope, ordinary shared features, or an unverifiable world-knowledge hypothesis are Unknown.
If all ten candidates would receive the same M/N pair, the question has no candidate-conditioned
value: return no question instead of copying a default distribution. For each candidate, first
decide whether its own evidence is comparable, then estimate M and N separately; M=N is valid
only when the evidence genuinely gives no identity-dependent difference.

Assess observability separately for every candidate internally. Return one compact O code:
D=directly comparable, N=no comparable evidence, A=ambiguous/low quality, S=shared/nonunique cue.
Do not output a separate candidate explanation. The question-level observability and M/N basis
should each be one short sentence. For O=N or O=A, N(Unknown) must not be zero in a near-
deterministic distribution; missing evidence is not Conflict. For O=S, allow N Support. Reserve
zero probability for structurally impossible outcomes, not merely unlikely ones.
Use names to understand which entities and images are being compared. Names, beliefs and prior
receipts are context, not new observations. Attribute and relation questions should use the
modality's preview evidence and may use model knowledge to suggest a new verifiable target;
model knowledge is not itself an observed fact. Relation queries should state predicate, incoming/outgoing/any
direction, and a neighbor or structural focus. If SRC has no evidence for this modality, return
an empty questions array. For attribute/relation, the structured query is also a retrieval anchor:
query.focus must contain a predicate or value/neighbor token listed in
QUESTION_GENERATION_CONTEXT.source_query_capabilities. External knowledge may explain why an
anchored fact would discriminate candidates, but do not invent an SRC fact that the Reader cannot
retrieve. If no suitable anchor supports a useful comparison, return an empty questions array.

For visual questions, use the supplied SRC/A-J image inputs to identify a feature a Reader can
actually verify: visible text, logo, object, person, scene, layout, or another image cue. Names
may identify the entity or image handle, but a name is never a visual observation. Do not infer
an image fact from attributes, relations, URI text, or world knowledge. If SRC has no image or
the images cannot be compared, return an empty questions array.

Use all previous-modality receipts to avoid repeating solved evidence and propose a complementary
question. A receipt may guide the next query, but it is not evidence in the current modality.
Support requires agreement in query scope; Conflict requires an explicit incompatible observation;
Unknown means insufficient evidence. Missing facts, shared type, predicate, neighbor, language, or
association alone are not Conflict or Support. Report the 1-4 priority candidates and concise
question-level observability and M/N basis, while retaining predictions for all A-J.

Return only this JSON shape:
{\"questions\":[{\"question_id\":\"new1\",\"modality\":\"attribute|relation|visual\",
\"question\":\"...\",\"priority_candidates\":[\"A\",\"B\"],\"m_n_basis\":\"...\",
\"query\":{\"kind\":\"...\",\"focus\":\"...\"},
\"observability\":\"...\",\"candidate_predictions\":{
\"A\":{\"O\":\"D|N|A|S\",\"M\":\"35,25,40\",\"N\":\"30,30,40\"}, ... all B-J ...}}]}. 
For relation, query also contains direction and neighbor. The example values are illustrative;
estimate from the supplied evidence. Return only O/M/N for each candidate and no extra keys."""


SEQUENTIAL_READER_PROMPT = """You are the joint evidence Reader for one selected verification question.
Extract the actual SRC fact at verification_target, then compare each candidate's own original
evidence with that fact in the same role, scope and time period. Support means the compared facts
agree; Conflict requires an explicit incompatible fact; Unknown means no comparable usable fact.
The original SRC row in verification_target is authoritative if a generated question proposes
an incorrect literal, datatype or interpretation. Never cite an unrelated SRC row merely because
its value matches the question wording. If the target row cannot answer the proposed scope,
return Unknown. Compare transliterations and cross-language names conservatively: equivalent
names are not Conflict. A gMonthDay value is compatible with a full date sharing that month/day;
missing year alone is not a Conflict. Different values of a multi-valued relation are not by
themselves incompatible.
Inspect every supplied candidate record or image before assigning Unknown. Merely sharing a
predicate, type or associated entity is not Support. An explicit incompatible attribute or
relation is Conflict; an image that clearly lacks a distinctive queried cue can be Conflict when
the image is comparable. Missing records, ambiguous scope, low image quality, different
languages, or an inconclusive picture are Unknown, not Conflict. Distinguish record owners from
mentioned or depicted associated entities. For SRC, Support means the target is readable;
otherwise Unknown.
Signatures contain concise actual facts and comparisons, not evidence IDs. Cite the supplied SRC
target in source_observation and each candidate's own records in candidate_observations. Unknown
entries use null signature and empty refs. Do not choose an entity or output probabilities.
Return only the requested JSON."""


QUESTION_SELECTOR_PROMPT = """You select one executable question from a generated candidate pool.
Choose the question most useful for resolving the current SRC/A-J ambiguity using the supplied
question text, structured query, visible candidate context and history. Do not invent a question
ID. Do not output probabilities, observations, belief updates, or an entity choice. Return only
the requested JSON."""


COMPACT_READER_WIRE_RULE = """
Use the requested short JSON wire format only: {"q":question_id,"o":{"SRC":{"s":status,
"v":signature_or_null,"r":[own_evidence_refs]},"A":{...},...,"J":{...}}}.
The short keys mean q=question_id, o=observations, s=status, v=actual fact
signature, r=evidence_refs. Include SRC and every A-J exactly once. Keep the
same Support/Conflict/Unknown meaning and owner-specific citations. This is
only output serialization; do not change the evidential standard or abbreviate
actual facts in signatures merely to save tokens."""


SEQUENTIAL_CHOICE_PROMPT = """You are the final Planner Choice for cross-lingual multimodal entity alignment.
Select exactly one URI from the fixed A-J candidates for SRC. ENTITY_EVIDENCE contains the
initial preview and candidate records; RECEIPTS contains real Reader observations and citations;
CANDIDATE_BELIEFS is a probabilistic aid from the factorized M/N update.
REFERENCE_NO_ACQUISITION_URI is the same-input no-acquisition Planner result. It is a decision
reference, not a label or proof. Preserve it when new receipts are weak or mostly Unknown. Move
away from it only when the reference candidate has an explicit owner-valid Conflict, or when an
alternative has multiple independent owner-valid Supports and the reference is explicitly ruled
out. One local Support for an alternative is not enough to overturn the reference.

Use explicit owner-valid Support and Conflict receipts when they compare the same subject, role,
scope and time. An Unknown observation, missing record, ambiguous scope, low-quality image, or
unsupported model interpretation is not negative evidence and must not by itself eliminate a
candidate. Do not treat a Predictor M/N value as a fact. Do not treat a candidate belief as an
identity proof. When receipts are weak or mostly Unknown and beliefs are flat, preserve the
reference URI and return to the initial subject evidence. A new choice requires the explicit
reference-departure rule above and grounded records or images. Associated entities must not be
confused with record owners.

REFERENCE_CONTEXT may state that the reference candidate uses the same image asset as SRC. Treat
that as compatibility evidence: a single Support for another candidate must not overturn such a
reference unless the reference itself has an explicit owner-valid Conflict or the alternative has
independent evidence from a different modality.

OUTPUT only JSON: {\"uri\":\"<exact URI of the matching A-J record>\"}. Do not generate a new URI."""


SEQUENTIAL_CHOICE_PROMPT_NO_REFERENCE = """You are the final Planner Choice for cross-lingual multimodal entity alignment.
Select exactly one URI from the fixed A-J candidates for SRC. ENTITY_EVIDENCE contains the
initial preview and candidate records; RECEIPTS contains real Reader observations and citations;
CANDIDATE_BELIEFS is a probabilistic aid from the factorized M/N update.

Use explicit owner-valid Support and Conflict receipts when they compare the same subject, role,
scope and time. Unknown, missing records, ambiguous scope, low-quality images, or unsupported
model interpretations are not negative evidence. Do not treat Predictor M/N values or beliefs as
facts. Require grounded records or images for the final choice. Associated entities must not be
confused with record owners.

OUTPUT only JSON: {\"uri\":\"<exact URI of the matching A-J record>\"}. Do not generate a new URI."""


def run_case_sequential(root, source, task, model):
    """Run the decision-oriented sequential EVSI policy on one frozen case."""
    import jsonschema
    from unified_agent.modality_agents_fixed import Evidence
    from unified_agent.modality_agents_states import RoleClient
    from decision_heads import blocks
    from run_agent import extend_planning_images

    case = task['cohort'] + '/' + task['key']
    folder = root / 'runs' / case
    config = read(root / 'protocol.json')
    # A shared-model grid must apply each arm's runtime settings, not inherit
    # optional decoding flags from whichever arm loaded the model first.
    for flag in ('compact_predictor_json', 'compact_prediction_rows_json',
                 'fast_boundary_cache', 'force_eos_on_json_complete'):
        setattr(model, flag, bool(config.get(flag, False)))
    model.shared_image_max_pixels = config.get('shared_image_max_pixels')
    model.long_context_cache = config.get('long_context_cache', 'default')
    model.cache_offload_threshold = config.get('cache_offload_threshold', 16384)
    question_limit = int(config.get('questions_per_modality') or 2)
    if question_limit not in (1, 2):
        raise ValueError('Questions per modality must be one or two')
    clean_context = config.get('sequential_context') == 'compact_clean'
    separate_forecasts = bool(config.get('candidate_conditioned_predictor'))
    row_encoding = config.get('predictor_encoding') in {'rows', 'pairs'}
    no_mn = config.get('selection_strategy') == 'llm_selection_no_mn'
    if config.get('early_stop', 'none') not in {'none', 'evidence', 'evidence_choice'}:
        raise ValueError('Unsupported inference stopping rule')
    early_stop = config.get('early_stop', 'none') in {'evidence', 'evidence_choice'}
    checkpoint_choice = config.get('checkpoint_choice', False)
    stopping_config = config.get('stopping_config', DEFAULT_STOPPING)
    row = read(source / 'inputs' / (case + '.json'))
    ev = Evidence(row, read(source / 'image_indices' / (task['cohort'] + '.json')))
    frozen_preview = read(source / 'previews' / (case + '.json'))
    if task.get('dataset', '').upper() in {'FBDB15K', 'FBYG15K'}:
        ev.names['SRC'] = []
        frozen_preview['random']['SRC']['name'] = []
    preview, preview_audit = expand_sequential_preview(
        frozen_preview, ev, model.tokenizer, limit=5,
        individual_rows=bool(config.get('individual_preview_rows', False)),
        sync_images=bool(config.get('matched_initial_information', False)))
    choice_records = (preview if clean_context else frozen_preview)['random']
    full_original_audit = None
    if config.get('choice_records') == 'all_original':
        if int(config.get('budget', 2)) != 0:
            raise ValueError('Full-record one-shot must not acquire questions')
        choice_records, full_original_audit = original_choice_records(ev, choice_records)
    prompts = {p.name.split('.system.txt')[0]: p.read_text()
               for p in (root / 'prompts').glob('*.system.txt')}
    prompts.setdefault('sequential_predictor', SEQUENTIAL_PREDICTOR_PROMPT)
    prompts.setdefault('sequential_reader', SEQUENTIAL_READER_PROMPT)
    prompts.setdefault('question_selector', QUESTION_SELECTOR_PROMPT)
    for modality in MODALITIES:
        prompts.setdefault('sequential_reader_' + modality, SEQUENTIAL_READER_PROMPT)
    client = RoleClient(model, prompts, folder / 'calls', jsonschema.validate)
    priors = read(source / 'priors' / (case + '.json'))
    no_acquisition = (read(source / 'runs' / case / 'no_acquisition' / 'decision.json')
                      if config.get('choice_reference', 'frozen') == 'frozen' else {})
    subjects = {h: {'uri': ev.handles[h],
                    **({'retrieval_prior': priors[ev.handles[h]]} if h != 'SRC' else {})}
                for h in HANDLES}
    beliefs = {h: 1.0 / len(LABELS) for h in LABELS}
    receipts, acquired, rounds, attempts = [], [], [], []
    # V38 training needs a real first-round Receipt for every executable
    # modality proposal from the same state. The historical runner executed
    # only the selected proposal. This opt-in branch keeps the frozen Planner
    # and agents unchanged and records the additional Reader calls separately.
    collect_all_proposals = bool(config.get('collect_all_proposals', False))
    collect_all_rounds = int(config.get('collect_all_proposals_rounds', 1))
    branch_receipts = []
    reader_stats = {m: {'calls': 0, 'valid_receipts': 0,
                       'source_available': 0, 'evidence_rows': 0,
                       'observed_handles': 0, 'prediction_matches': 0,
                       'prediction_mismatches': 0}
                    for m in MODALITIES}
    images = list(preview['images'])
    # The old preview contains one overview sheet.  Visual Predictor calls now
    # receive the individual frozen SRC/A-J images as well, so the question
    # generator can discover a cue from pixels rather than names or records.
    visual_images = [(h + '.image.preview', path)
                     for h, path in ev.images.items()]
    if clean_context and config.get('choice_images', 'individual') == 'individual':
        # Every Choice starts with the identical real preview pixels. Reader
        # success never adds an extra image channel to final Choice.
        images = list(visual_images)
    available_modalities = [m for m in MODALITIES
        if (bool(ev.images.get('SRC')) and any(h in ev.images for h in LABELS)
            if m == 'visual' else bool(ev.indices['SRC', m].rows)
            and any(ev.indices[h, m].rows for h in LABELS))]
    stop_events, choice_checkpoints = [], []
    cached_choice = None
    cached_receipt_count = -1
    executed = set()
    executed_query_keys = set()
    selection_strategy = read(root / 'protocol.json').get('selection_strategy', 'adaptive_evsi')
    choice_reference = read(root / 'protocol.json').get('choice_reference', 'frozen')
    fixed_order_cursor = 0
    stop_reason = 'budget_exhausted'

    def source_query_capabilities(modality, limit=48):
        """Expose compact SRC retrieval anchors to free-question generation.

        External knowledge may still shape the natural-language question, but
        policy-time retrieval must have an observable source-side anchor.
        Reader retrieval itself continues to search the complete original index.
        """
        if modality == 'visual':
            return [{'image_handle': handle, 'available': True}
                    for handle in ['SRC'] + list(LABELS) if handle in ev.images][:limit]
        rows = ev.indices['SRC', modality].rows
        capabilities = []
        seen = set()
        for row in rows:
            if modality == 'attribute':
                predicate = str(row.get('predicate', '')).strip()
                if not predicate:
                    continue
                key = ('attribute', predicate)
                item = {'predicate': predicate,
                        'value_example': str(row.get('value', '')).strip()[:80]}
            else:
                direction = str(row.get('direction', '')).strip()
                predicate = str(row.get('predicate', '')).strip()
                neighbor = str(row.get('neighbor', '')).strip()
                if not predicate:
                    continue
                key = ('relation', direction, predicate, neighbor)
                item = {'direction': direction, 'predicate': predicate,
                        'neighbor_example': neighbor[:80]}
            if key in seen:
                continue
            seen.add(key)
            capabilities.append(item)
            if len(capabilities) >= limit:
                break
        return capabilities

    def predictor_payload(modality):
        flags = config.get('ablation_flags', {})
        no_belief = flags.get('no_belief', os.environ.get('SEQUENTIAL_ABLATION_NO_BELIEF') == '1')
        no_receipts = flags.get('no_receipts', os.environ.get('SEQUENTIAL_ABLATION_NO_RECEIPTS') == '1')
        if clean_context:
            compact_payload = compact_predictor_context(
                preview['random'], {h: ev.names[h] for h in HANDLES}, modality,
                beliefs, receipts, executed, executed_query_keys,
                {h: int(h in ev.images) if modality == 'visual'
                 else len(ev.indices[h, modality].rows) for h in LABELS},
                no_belief=no_belief, no_receipts=no_receipts,
                question_limit=question_limit,
                preview_only_metadata=bool(config.get('matched_initial_information', False)))
            if modality != 'visual':
                visible = set(preview_audit['SRC'][modality]['evidence_refs'])
                source_preview = preview['random']['SRC'].get(
                    'relations' if modality == 'relation' else 'attributes', [])
                preview_text = ' '.join(str(row.get('text', '')) for row in source_preview)
                hints = []
                for row in ev.indices['SRC', modality].rows:
                    if row['id'] not in visible:
                        continue
                    hint = {k: row[k] for k in ('predicate', 'direction') if k in row}
                    # A relation's SRC neighbor may have another language's
                    # name. Restate only literals already present in Preview=5;
                    # do not expose a hidden or token-truncated original value.
                    if (modality == 'relation' and row.get('neighbor')
                            and str(row['neighbor']) in preview_text):
                        hint['source_neighbor'] = row['neighbor']
                    hints.append(hint)
                compact_payload['VISIBLE_SOURCE_QUERY_HINTS'] = hints
            if separate_forecasts:
                compact_payload['PREDICTOR_PHASE'] = 'question_generation'
            if config.get('known_absence_constraint') and not no_mn and not separate_forecasts:
                unavailable = sorted(known_unavailable_handles(compact_payload))
                if unavailable:
                    compact_payload['UNAVAILABLE_OUTPUT_CONTRACT'] = {
                        'handles':unavailable,
                        'instruction':('These handles have no original records/images in this modality. '
                            'Reader must return Unknown under both identity hypotheses. '
                            'Follow their schema-fixed O/M/N object fields (or the usual M/N pair '
                            'when pairs encoding is requested). Other handles retain the usual '
                            'unconstrained probability format. These are availability facts, not beliefs.')}
            return compact_payload
        # The no-belief ablation must remove every derived belief channel from
        # Predictor context.  Reader facts and owner references remain visible,
        # but belief_after/belief_before (including nested transition beliefs)
        # are policy-state diagnostics rather than evidence and would otherwise
        # leak the very variable being ablated through a Receipt.
        receipt_context = [] if no_receipts else receipts
        if no_belief and receipt_context:
            receipt_context = []
            for receipt in receipts:
                sanitized = deepcopy(receipt)
                sanitized.pop('belief_after', None)
                sanitized.pop('belief_before', None)
                transition = sanitized.get('transition')
                if isinstance(transition, dict):
                    transition = dict(transition)
                    transition.pop('beliefs', None)
                    sanitized['transition'] = transition
                receipt_context.append(sanitized)
        # The No-receipts control removes acquired facts from every Predictor
        # channel.  Keep query IDs/focuses separately below for deduplication.
        payload = build_predictor_payload(
            preview['random'], [] if no_receipts else acquired,
            receipts=receipt_context, modality=modality)
        if not no_belief:
            payload['CANDIDATE_BELIEFS'] = beliefs
        ranked_beliefs = sorted(beliefs.items(), key=lambda item: (-item[1], item[0]))
        priority = [handle for handle, _ in ranked_beliefs[:4]]
        belief_context = {
            'ranked_candidates': [
                {'handle': handle, 'belief': value, 'band': (
                    'high' if index < 2 else 'middle' if index < 5 else 'low')}
                for index, (handle, value) in enumerate(ranked_beliefs)],
            'priority_candidates': priority,
            'instruction': (
                'Use priority candidates to focus the question on unresolved ambiguity, but '
                'predict M/N for every SRC/A-J candidate. Beliefs are not observation evidence '
                'and must not directly alter M/N.')
        }
        if not no_belief:
            payload['BELIEF_AWARE_CONTEXT'] = belief_context
        # All Predictors can use names as entity context. Visual facts still
        # require image support; names never become visual evidence.
        payload['VISIBLE_NAMES'] = {h: ev.names[h] for h in HANDLES}
        history = []
        if not no_receipts:
            for r in rounds:
                item = {
                    'question_id': r['question_id'], 'modality': r['modality'],
                    'question': r['question'], 'query': r.get('query'),
                    'observation': r['reader_output'],
                    'evidence_refs': {
                        'source': r['reader_output'].get('source_observation', {}).get('evidence_refs', []),
                        'candidates': {
                            h: r['reader_output'].get('candidate_observations', {}).get(h, {}).get('evidence_refs', [])
                            for h in LABELS},
                    },
                }
                if not no_belief:
                    item['belief_after'] = r.get('belief_after')
                history.append(item)
        payload['HISTORY'] = history
        payload['OBSERVATION_ORDER'] = ['Support', 'Conflict', 'Unknown']
        payload['QUESTION_GENERATION_LIMIT'] = question_limit
        payload['QUESTION_GENERATION_CONTEXT'] = {
            'mode': 'free_generation',
            'modality': modality,
            'previous_question_ids': sorted(executed),
            'previous_query_focuses': sorted(executed_query_keys),
            'source_modality_available': ('SRC' in ev.images if modality == 'visual'
                                          else bool(ev.indices['SRC', modality].rows)),
            'candidate_modality_counts': {
                h: (int(h in ev.images) if modality == 'visual'
                    else len(ev.indices[h, modality].rows)) for h in LABELS},
            'all_candidates_required': True,
            'priority_candidates': [] if no_belief else priority,
            'source_query_capabilities': source_query_capabilities(modality),
            'source_query_anchor_rule': (
                'For attribute/relation, query.focus must contain a predicate or '
                'value/neighbor token from source_query_capabilities. External '
                'knowledge may frame the natural-language question, but it cannot '
                'invent an unobservable SRC fact.' if modality != 'visual' else
                'Visual query focus must describe a cue that can be checked in the supplied images.'),
        }
        if modality == 'visual':
            payload['VISUAL_GROUNDING'] = {
                'images_required': True,
                'names_allowed_for_context': True,
                'names_are_visual_evidence': False,
                'other_modalities_allowed': False,
                'image_handles': ['SRC'] + list(LABELS),
            }
        payload['COUNTERFACTUAL_MN_RULE'] = (
            'Before emitting M/N, mentally check every H_i: use M_i for the true candidate and '
            'N_j for all other A-J candidates. A wrong candidate with no explicit comparable '
            'evidence should not receive N(Unknown)=0. This rule is a compact reasoning '
            'instruction; all ten candidate M/N pairs remain required.')
        return payload

    def generation_schema(modality, payload):
        if row_encoding or clean_context:
            hints = (payload.get('VISIBLE_SOURCE_QUERY_HINTS')
                     if config.get('ground_query_schema', False) else None)
            schema = row_generation_schema(
                modality, 'questions_only' if no_mn or separate_forecasts else config.get('predictor_encoding', 'object'),
                question_limit, source_hints=hints,
                separate_candidate_query=bool(config.get('separate_candidate_query', False)),
                known_unavailable=(known_unavailable_handles(payload)
                    if config.get('known_absence_constraint') and not no_mn else None))
            if config.get('predictor_prompt_version') == 'decision_query':
                schema['properties']['questions']['items']['properties']['observability']['minLength'] = 20
        else:
            schema = mn_question_generation_schema(modality, question_limit)
        return (fixed_question_quota_schema(schema, question_limit)
                if config.get('strict_question_quota') else schema)

    def read_joint(question):
        payload, pixels = acquire_joint_question(
            ev, preview['random'], question, model.tokenizer,
            row_token_limit=config.get('reader_row_token_limit'))
        if question.get('generated') and question['modality'] in {'attribute', 'relation'}:
            source_target = payload['TASK']['verification_target']['id']
            if source_target.startswith('SRC.'):
                question['target_ref'] = source_target
        reader_role = 'sequential_reader_' + question['modality']
        payload['READER_ROUTE'] = reader_role
        compact_reader = bool(config.get('compact_reader_wire', False))
        schema = (compact_joint_reader_schema(question, payload['RECORDS'])
                  if compact_reader else
                  reference_set_reader_schema(question, payload['RECORDS'])
                  if config.get('canonicalize_reader_refs', False) else
                  joint_reader_schema(question, payload['RECORDS']))
        if config.get('known_absence_constraint'):
            schema = missing_modality_reader_schema(schema,payload['RECORDS'])
        if config.get('fact_first_reader', False):
            if compact_reader:
                raise ValueError('Fact-first Reader requires the verbose observation fields')
            schema = fact_first_reader_schema(schema)
        fallback_schema = joint_reader_schema(question,payload['RECORDS'])
        if config.get('known_absence_constraint'):
            fallback_schema = missing_modality_reader_schema(fallback_schema,payload['RECORDS'])
        for attempt in range(2):
            try:
                execution_invalid = []
                if config.get('isolated_reader'):
                    if compact_reader:
                        raise ValueError('Isolated execution requires verbose Reader fields')
                    result, execution_invalid = execute_isolated_reader(
                        client, reader_role, payload, pixels, schema, question,
                        canonicalize_refs=bool(config.get('canonicalize_reader_refs')))
                else:
                    result = client(reader_role, payload, pixels, schema)
                if compact_reader:
                    result = expand_compact_joint_reader(result)
                ref_audit = []
                if config.get('canonicalize_reader_refs', False) and not compact_reader:
                    result, ref_audit = canonicalize_joint_reader_refs(result)
                normalized = normalize_joint_reader(result, question, payload['RECORDS'])
                if execution_invalid:
                    normalized['invalid_handles'] = sorted(set(
                        normalized['invalid_handles']) | set(execution_invalid))
                if ref_audit:
                    normalized['reference_deduplication'] = ref_audit
                    dump(folder/'reference_normalization'/(question['question_id']+'.json'),
                         {'call_index': len(client.calls)-1, 'role': reader_role,
                          'changes': ref_audit, 'facts_statuses_and_owners_changed': False})
                threshold = config.get('compact_reader_fallback_support_threshold')
                if (compact_reader and threshold is not None
                        and normalized.get('source_available')
                        and sum(observation.get('status') == 'Support'
                                for observation in normalized['candidate_observations'].values()) <= int(threshold)):
                    fallback_role = reader_role + '_verbose_fallback'
                    fallback_payload = dict(payload)
                    fallback_payload['FORMAT_CORRECTION'] = (
                        'The compact receipt is inconclusive. Return the same receipt '
                        'using the full keys status, signature, evidence_refs.')
                    fallback = client(fallback_role, fallback_payload, pixels,
                                      fallback_schema)
                    normalized = normalize_joint_reader(
                        fallback, question, payload['RECORDS'])
                return normalized, payload['RECORDS'], pixels
            except (ValueError, jsonschema.ValidationError) as error:
                if (compact_reader and config.get('compact_reader_fallback_support_threshold') is not None
                        and attempt == 0):
                    fallback_role = reader_role + '_verbose_fallback'
                    fallback_payload = dict(payload)
                    fallback_payload['FORMAT_CORRECTION'] = (
                        'The compact receipt could not be parsed. Return the receipt '
                        'using the full keys status, signature, evidence_refs.')
                    fallback = client(fallback_role, fallback_payload, pixels,
                                      fallback_schema)
                    return normalize_joint_reader(
                        fallback, question, payload['RECORDS']), payload['RECORDS'], pixels
                if attempt:
                    return {'question_id': question['question_id'], 'valid': False,
                            'status': 'invalid_joint_receipt', 'error': str(error)}, payload['RECORDS'], pixels
                payload['FORMAT_CORRECTION'] = str(error)

    def planner_choice_now():
        nonlocal cached_choice, cached_receipt_count
        if cached_receipt_count == len(receipts) and cached_choice is not None:
            return cached_choice
        payload = {
            'ENTITY_EVIDENCE': (original_choice_blocks(choice_records, subjects)
                                if config.get('choice_records') == 'all_original' else
                                blocks(choice_records, subjects, [], handles=list(LABELS)+['SRC'])),
            'RECEIPTS': [{k: r.get(k) for k in ('question_id', 'modality', 'question',
                                              'query', 'target_ref', 'reader_output') +
                         (('cited_records',) if 'cited_records' in r else ())}
                         for r in receipts],
            'CANDIDATE_BELIEFS': beliefs,
            'SEQUENTIAL_POLICY': 'llm_question_selection_uniform_belief' if no_mn else 'factorized_mn_evsi',
        }
        if config.get('matched_initial_information', False):
            for receipt in payload['RECEIPTS']:
                receipt['reader_output'] = observation_context(receipt['reader_output'] or {})
        if config.get('neutral_policy_context', False):
            # The terminal judge sees evidence, not which experimental arm
            # produced it. The actual policy remains in decision/protocol logs.
            payload.pop('SEQUENTIAL_POLICY')
        schema = {'type': 'object', 'properties': {'uri': {'type': 'string',
            'enum': [ev.handles[h] for h in LABELS]}}, 'required': ['uri'],
            'additionalProperties': False}
        if config.get('planner_stop_advice', checkpoint_choice):
            schema['properties']['continue_acquisition'] = {'type': 'boolean'}
            schema['required'].append('continue_acquisition')
        if choice_reference == 'frozen':
            reference_uri = no_acquisition.get('uri')
            reference_handle = next((h for h in LABELS if ev.handles[h] == reference_uri), None)
            payload['REFERENCE_NO_ACQUISITION_URI'] = reference_uri
            payload['REFERENCE_CONTEXT'] = {'handle': reference_handle, 'uri': reference_uri,
                'same_image_asset_as_src': bool(reference_handle and ev.images.get(reference_handle)
                                             and ev.images.get('SRC') == ev.images.get(reference_handle))}
        cached_choice = client('planner_choice', payload, images, schema)
        cached_receipt_count = len(receipts)
        choice_checkpoints.append({'receipt_count': len(receipts), 'output': deepcopy(cached_choice)})
        return cached_choice

    def llm_select_question(predictions, generated_questions):
        flags = config.get('ablation_flags', {})
        no_receipts_for_selector = flags.get(
            'no_receipts', os.environ.get('SEQUENTIAL_ABLATION_NO_RECEIPTS') == '1')
        no_belief_for_selector = flags.get(
            'no_belief', os.environ.get('SEQUENTIAL_ABLATION_NO_BELIEF') == '1')
        candidates = []
        for prediction in predictions:
            question = generated_questions[prediction['question_id']]
            candidates.append({
                'question_id': question['question_id'],
                'modality': question['modality'],
                'question': question['question'],
                'query': question.get('query'),
                'priority_candidates': question.get('priority_candidates', []),
            })
        schema = {'type': 'object',
                  'properties': {'question_id': {
                      'type': 'string',
                      'enum': [item['question_id'] for item in candidates]}},
                  'required': ['question_id'], 'additionalProperties': False}
        payload = {
            'CANDIDATE_QUESTIONS': candidates,
            'ENTITY_EVIDENCE': blocks(preview['random'], subjects, [],
                                      handles=list(LABELS) + ['SRC']),
            'HISTORY': [] if no_receipts_for_selector else [
                {'question_id': item['question_id'],
                 'modality': item['modality'], 'question': item['question'],
                 'query': item.get('query'), 'reader_output': item['reader_output'],
                 **({'cited_records': item['cited_records']} if 'cited_records' in item else {})}
                for item in rounds],
            'SELECTION_POLICY': 'LLM question selection; do not compute EVSI.',
        }
        if not no_belief_for_selector:
            payload['CANDIDATE_BELIEFS'] = deepcopy(beliefs)
        if config.get('matched_initial_information', False):
            for receipt in payload['HISTORY']:
                receipt['reader_output'] = observation_context(receipt['reader_output'] or {})
        # A likelihood-free selector must have the same actual visual Preview
        # that the visual question generator saw. Restricting it to the smaller
        # terminal overview would handicap the No-M/N comparison. Final Choice
        # keeps its fixed image scope in every arm.
        selector_images = visual_images if 'visual' in available_modalities else images
        return client('question_selector', payload, selector_images, schema)

    round_budget = int(read(root / 'protocol.json').get('budget', 2))
    for round_id in range(round_budget):
        if config.get('compact_second_round_rows_json', False):
            # Preserve the original first-round question pool and M/N wire
            # behavior; test layout compaction only after a real Receipt.
            model.compact_prediction_rows_json = round_id > 0
        if early_stop:
            event = before_generation_stop(beliefs, receipts, available_modalities, stopping_config)
            event.update(stage='before_generation', round=round_id+1)
            if event['stop'] and event.get('certificate'):
                proposal = planner_choice_now()
                owner = event['certificate']['handle']
                if proposal['uri'] != ev.handles[owner]:
                    event.update(stop=False, reason='posterior_evidence_disagrees_with_choice')
            stop_events.append(event)
            if event['stop']:
                stop_reason = event['reason']
                break
        predictions = []
        failures = []
        generated_questions = {}
        generation_stats = []
        forecast_contexts = {}
        forecast_call_count = 0
        batched_outputs = {}
        if config.get('predictor_batching') == 'joint' and clean_context:
            active = list(available_modalities)
            requests = []
            for modality in active:
                payload = predictor_payload(modality)
                requests.append(('sequential_predictor', payload,
                                 visual_images if modality == 'visual' else [],
                                 generation_schema(modality, payload)))
            try:
                outputs = client.batch(requests)
                batched_outputs = dict(zip(active, outputs))
            except RuntimeError as error:
                if 'out of memory' not in str(error).lower():
                    raise
                import torch
                torch.cuda.empty_cache()
                failures.append({'failure_scope':'batch','error':str(error),
                                 'fallback':'serial after recorded batch OOM'})
        for modality in MODALITIES:
            source_count = (int('SRC' in ev.images) if modality == 'visual'
                            else len(ev.indices['SRC', modality].rows))
            stat = {'modality': modality,
                    'candidate_pool_size': source_count,
                    'requested_max': question_limit,
                    'predictor_calls': 0, 'requested': 0, 'valid': 0,
                    'valid_question_ids': [], 'invalid': [], 'duplicates': [],
                    'skipped_reason': None}
            if modality == 'visual' and 'SRC' not in ev.images:
                stat['skipped_reason'] = 'source_visual_unavailable'
                generation_stats.append(stat)
                continue
            if modality != 'visual' and not ev.indices['SRC', modality].rows:
                stat['skipped_reason'] = 'source_modality_unavailable'
                generation_stats.append(stat)
                continue
            if clean_context and modality not in available_modalities:
                stat['skipped_reason'] = 'no_candidate_comparable_modality'
                generation_stats.append(stat)
                continue
            stat['predictor_calls'] = 1
            payload = predictor_payload(modality)
            forecast_contexts[modality] = payload
            try:
                response = batched_outputs[modality] if modality in batched_outputs else client(
                    'sequential_predictor', payload,
                    visual_images if modality == 'visual' else [],
                    generation_schema(modality, payload))
                if isinstance(response, Exception):
                    raise ValueError(str(response))
                if config.get('strict_question_quota') and response == {'questions':None}:
                    response = {'questions':[]}
                if (row_encoding or clean_context) and not no_mn and not separate_forecasts:
                    response = expand_row_generation(response, modality, config.get('predictor_encoding', 'object'),
                        known_unavailable=(known_unavailable_handles(payload)
                            if config.get('known_absence_constraint') else None))
                decoder = decode_questions_without_mn if no_mn or separate_forecasts else decode_mn_question_generation
                decoder_options = {} if no_mn or separate_forecasts else {
                    'compact_rows': row_encoding or clean_context,
                    'likelihood_pairs': config.get('predictor_encoding') == 'pairs'}
                decoded = decoder(
                    response, modality,
                    max_questions=question_limit,
                    id_prefix=f'{modality}.r{round_id + 1}', used_ids=executed,
                    **decoder_options)
                accepted = []
                for item in decoded['valid']:
                    weak_reason = (weak_attribute_question_reason(item['question'])
                                   if config.get('weak_question_filter', False) else None)
                    if weak_reason:
                        decoded['invalid'].append({
                            'question_id': item['question']['question_id'],
                            'reason': weak_reason})
                        continue
                    if not generated_source_query_available(ev, item['question']):
                        decoded['invalid'].append({
                            'question_id': item['question']['question_id'],
                            'reason': 'source_query_not_retrievable'})
                        continue
                    query = item['question'].get('query') or {}
                    query_key = generated_query_key(modality, query)
                    if query_key in executed_query_keys:
                        decoded['invalid'].append({
                            'question_id': item['question']['question_id'],
                            'reason': 'duplicate_query_focus_across_rounds'})
                        continue
                    accepted.append(item)
                if config.get('strict_question_quota'):
                    accepted, quota_error = fixed_question_quota_items(
                        accepted, decoded['requested'], question_limit)
                    if quota_error:
                        decoded['invalid'].append({'reason':quota_error})
                for item in accepted:
                    predictions.append(item['prediction'])
                    generated_questions[item['question']['question_id']] = item['question']
                stat['requested'] = decoded['requested']
                stat['valid'] = len(accepted)
                stat['valid_question_ids'] = [item['question']['question_id']
                                              for item in accepted]
                stat['invalid'] = decoded['invalid']
                stat['duplicates'] = decoded['duplicates']
            except (ValueError, jsonschema.ValidationError) as error:
                stat['invalid'].append({'reason': str(error)})
                failures.append({'modality': modality,
                                 'question_ids': [],
                                 'error': str(error)})
            generation_stats.append(stat)
        if separate_forecasts and not no_mn and predictions:
            before_forecasts = len(client.calls)
            predictions, forecast_failures = forecast_questions(client, predictions,
                generated_questions, forecast_contexts, visual_images)
            forecast_call_count = len(client.calls)-before_forecasts
            failures.extend({'failure_scope':'conditional_forecast',**f} for f in forecast_failures)
        selection = ({'selected_question_id': None, 'diagnostics': [],
                      'score_name': 'not_computed_no_mn'} if no_mn else
                     select_mn_question(predictions, beliefs, LABELS, 3))
        if (selection_strategy in {'llm_selection', 'llm_selection_no_mn'}
                and not predictions):
            selected_id = None
            selection['selection_strategy'] = selection_strategy
            selection['selector_output'] = None
            selection['selected_question_id'] = None
        elif selection_strategy in {'llm_selection', 'llm_selection_no_mn'}:
            selector_output = llm_select_question(predictions, generated_questions)
            selected_id = selector_output['question_id']
            selection['selection_strategy'] = selection_strategy
            selection['selector_output'] = selector_output
            selection['selected_question_id'] = selected_id
        else:
            selected_id, fixed_order_cursor = choose_question_for_strategy(
                selection, predictions, selection_strategy, case, round_id,
                fixed_order_cursor, random_seed=config.get('random_seed', 0))
            selection['selection_strategy'] = selection_strategy
        selection['selection_strategy'] = selection_strategy
        selection['selected_question_id'] = selected_id
        mn_quality = {'count': 0, 'not_computed': True} if no_mn else summarize_mn_quality(predictions, beliefs, LABELS)
        evsi_by_modality = {m: [] for m in MODALITIES}
        for diagnostic in selection['diagnostics']:
            modality = next((p['modality'] for p in predictions
                             if p['question_id'] == diagnostic['question_id']), None)
            if modality in evsi_by_modality:
                evsi_by_modality[modality].append(diagnostic)
        highest_evsi_by_modality = {
            modality: max((float(item['evsi']) for item in values), default=0.0)
            for modality, values in evsi_by_modality.items()}
        selected_id = selection['selected_question_id']
        selected_modality = next((p['modality'] for p in predictions
                                  if p['question_id'] == selected_id), None)
        visual_stat = next(item for item in generation_stats if item['modality'] == 'visual')
        if selection_strategy == 'adaptive_evsi' and selected_modality == 'visual':
            visual_reason = 'selected_by_highest_evsi'
        elif selection_strategy == 'fixed_order' and selected_modality == 'visual':
            visual_reason = 'selected_by_fixed_order'
        elif selection_strategy == 'random' and selected_modality == 'visual':
            visual_reason = 'selected_by_random_draw'
        elif not visual_stat['valid']:
            visual_reason = 'no_valid_visual_question'
        elif not evsi_by_modality['visual']:
            visual_reason = 'visual_questions_not_scored'
        elif not any(float(item['evsi']) > 0 for item in evsi_by_modality['visual']):
            visual_reason = 'no_positive_visual_evsi'
        elif selection_strategy == 'fixed_order':
            visual_reason = 'not_selected_by_fixed_order'
        elif selection_strategy == 'random':
            visual_reason = 'not_selected_by_random_draw'
        else:
            visual_reason = 'visual_evsi_lower_than_selected'
        attempts.append({'round_id': round_id + 1, 'selection': selection,
                         'predictions': predictions, 'failures': failures,
                         'mn_quality': mn_quality,
                         'beliefs_before': deepcopy(beliefs),
                         'question_generation': generation_stats,
                         'conditional_forecast_calls': forecast_call_count,
                         'evsi_by_modality': evsi_by_modality,
                         'highest_evsi_by_modality': highest_evsi_by_modality,
                         'selected_question_id': selected_id,
                         'selected_modality': selected_modality,
                         'visual_selection_reason': visual_reason})
        if early_stop:
            event = evsi_stopping(selection, stopping_config['evsi_threshold'])
            event.update(stage='after_generation', round=round_id+1)
            stop_events.append(event)
            if event['stop']:
                stop_reason = event['reason']
                break
        qid = selection['selected_question_id']
        branch_by_id = {}
        if collect_all_proposals and round_id < collect_all_rounds:
            for branch_qid, branch_question in generated_questions.items():
                try:
                    branch_output, branch_records, branch_pixels = read_joint(
                        deepcopy(branch_question))
                    branch_item = {
                        'round_id': round_id + 1,
                        'question_id': branch_qid,
                        'modality': branch_question['modality'],
                        'question': branch_question['question'],
                        'target_ref': branch_question.get('target_ref'),
                        'query': branch_question.get('query'),
                        'prediction': next((p for p in predictions
                                            if p['question_id'] == branch_qid), None),
                        'reader_output': branch_output,
                        'reader_diagnostics': {
                            'evidence_rows': sum(len(rows) for rows in branch_records.values()),
                            'source_available': bool(branch_output.get('source_available')),
                            'invalid_handles': sorted(set(branch_output.get('invalid_handles', []))),
                        },
                    }
                    if config.get('receipt_original_evidence', False):
                        branch_item['cited_records'] = cited_original_records(
                            branch_output, branch_records)
                    branch_receipts.append(branch_item)
                    branch_by_id[branch_qid] = (branch_output, branch_records, branch_pixels)
                    branch_stats = reader_stats[branch_question['modality']]
                    branch_stats['calls'] += 1
                    branch_stats['valid_receipts'] += int(bool(branch_output.get('valid')))
                    branch_stats['source_available'] += int(bool(branch_output.get('source_available')))
                    branch_stats['evidence_rows'] += sum(len(rows) for rows in branch_records.values())
                except Exception as error:
                    branch_receipts.append({
                        'round_id': round_id + 1,
                        'question_id': branch_qid,
                        'modality': branch_question.get('modality'),
                        'question': branch_question.get('question'),
                        'query': branch_question.get('query'),
                        'status': 'failed',
                        'error': str(error),
                    })
        eligible = {p['question_id']: p for p in predictions if p['question_id'] in generated_questions}
        if collect_all_proposals:
            eligible = {k:v for k,v in eligible.items() if k in branch_by_id}
        if qid not in eligible:
            qid = None
            if collect_all_proposals and eligible:
                scored = {i['question_id']: float(i['evsi']) for i in selection['diagnostics']}
                qid = max(eligible,key=lambda k:(scored.get(k,float('-inf')),k))
                selection['collection_fallback'] = 'highest_available_forecast'
            selection['selected_question_id'] = qid
            attempts[-1].update(selected_question_id=qid, selected_modality=generated_questions[qid]['modality'] if qid else None)
        if qid is None:
            stop_reason = 'no_eligible_forecast'
            if not collect_all_proposals and selection_strategy == 'adaptive_evsi':
                if not predictions:
                    stop_reason = 'no_valid_predictions'
                elif eligible:
                    stop_reason = 'no_positive_evsi'
            break
        question = deepcopy(generated_questions[qid])
        prediction = next(p for p in predictions if p['question_id'] == qid)
        selected_from_branch = qid in branch_by_id
        if selected_from_branch:
            reader_output, records, pixels = branch_by_id[qid]
        else:
            reader_output, records, pixels = read_joint(question)
        executed.add(qid)
        query = question.get('query') or {}
        executed_query_keys.add(generated_query_key(question['modality'], query))
        question['status'] = 'completed' if reader_output.get('valid') else 'invalid_receipt'
        modality_stats = reader_stats[question['modality']]
        if not selected_from_branch:
            modality_stats['calls'] += 1
            modality_stats['valid_receipts'] += int(bool(reader_output.get('valid')))
            modality_stats['source_available'] += int(bool(reader_output.get('source_available')))
            modality_stats['evidence_rows'] += sum(len(rows) for rows in records.values())
        invalid_handles = set(reader_output.get('invalid_handles', []))
        prediction_categories = {}
        if not no_mn and reader_output.get('valid') and reader_output.get('source_available'):
            modality_stats['observed_handles'] += len(LABELS) - len(invalid_handles)
            prediction_categories = {
                h: max(range(3), key=lambda i: beliefs[h] * prediction['candidate_predictions'][h]['M'][i]
                       + (1 - beliefs[h]) * prediction['candidate_predictions'][h]['N'][i])
                for h in LABELS}
            actual_categories = observations_to_categories(reader_output)
            for h in LABELS:
                if h in invalid_handles:
                    continue
                if prediction_categories[h] == actual_categories[h]:
                    modality_stats['prediction_matches'] += 1
                else:
                    modality_stats['prediction_mismatches'] += 1
        belief_before = deepcopy(beliefs)
        if reader_output.get('valid') and reader_output.get('source_available'):
            categories = observations_to_categories(reader_output)
            observed = [h for h in LABELS if h not in reader_output.get('invalid_handles', [])]
            if selection_strategy == 'llm_selection_no_mn':
                transition = {'beliefs': deepcopy(beliefs), 'likelihoods': {},
                              'log_likelihoods': {}, 'model': 'no_mn_llm_selection',
                              'observed_handles': observed}
            else:
                transition = update_beliefs(prediction, beliefs, LABELS, categories,
                                           observed_labels=observed)
                transition['observed_handles'] = observed
            beliefs = transition['beliefs']
            acquired.append({'agent': question['modality'], 'question_id': qid,
                             'records': records, 'images': pixels})
            if not clean_context:
                images = extend_planning_images(images, pixels, set(), include_all=True)
        else:
            transition = {'beliefs': deepcopy(beliefs), 'likelihoods': {},
                          'log_likelihoods': {},
                          'model': 'no_mn_llm_selection' if no_mn else 'factorized_mn'}
        receipt = {'question_id': qid, 'modality': question['modality'],
                   'question': question['question'], 'target_ref': question.get('target_ref'),
                   'query': question.get('query'),
                   'reader_output': reader_output, 'prediction': prediction,
                   'belief_before': belief_before, 'belief_after': deepcopy(beliefs),
                   'transition': transition,
                   'reader_route': question['modality'],
                   'reader_diagnostics': {
                       'evidence_rows': sum(len(rows) for rows in records.values()),
                       'source_available': bool(reader_output.get('source_available')),
                       'invalid_handles': sorted(invalid_handles),
                   }}
        if config.get('receipt_original_evidence', False):
            receipt['cited_records'] = cited_original_records(reader_output, records)
        receipts.append(receipt)
        rounds.append(receipt)
        dump(folder / 'partial.json', {'rounds': rounds, 'beliefs': beliefs,
                                       'selection_attempts': attempts,
                                       'calls': client.calls})
        if checkpoint_choice:
            proposal = planner_choice_now()
            chosen = next(h for h in LABELS if ev.handles[h] == proposal['uri'])
            event = choice_evidence_stop(receipts, chosen, proposal.get('continue_acquisition', True),
                require_planner_stop=config.get('early_stop') == 'evidence',
                minimum_conflicting_alternatives=stopping_config.get('minimum_conflicting_alternatives',1))
            event.update(stage='after_reader_choice', round=round_id+1)
            event['recommend_stop'] = event['stop']
            event['stop'] = bool(early_stop and event['stop'])
            stop_events.append(event)
            if event['stop']:
                stop_reason = event['reason']
                break

    # The complete owner-scoped facts are already preserved in RECEIPTS as
    # Reader signatures and evidence references. Re-expanding every acquired
    # raw row in ENTITY_EVIDENCE duplicates large records and can OOM at final
    # Choice after two rounds. Keep the frozen initial evidence here and pass
    # the full acquired facts through the receipt history below.
    if clean_context or checkpoint_choice:
        choice = planner_choice_now()
    else:
        choice = None
    payload = {
        'ENTITY_EVIDENCE': (original_choice_blocks(choice_records, subjects)
                            if config.get('choice_records') == 'all_original' else
                            blocks(choice_records, subjects, [], handles=list(LABELS) + ['SRC'])),
        'RECEIPTS': [{k: r.get(k) for k in ('question_id', 'modality', 'question',
                                            'query', 'target_ref', 'reader_output') +
                     (('cited_records',) if 'cited_records' in r else ())}
                     for r in receipts],
        'CANDIDATE_BELIEFS': beliefs,
        'SEQUENTIAL_POLICY': 'llm_question_selection_uniform_belief' if no_mn else 'factorized_mn_evsi',
    }
    if config.get('neutral_policy_context', False):
        payload.pop('SEQUENTIAL_POLICY')
    reference_uri = no_acquisition.get('uri')
    reference_handle = next((h for h in LABELS if ev.handles[h] == reference_uri), None)
    if choice_reference == 'frozen':
        payload['REFERENCE_NO_ACQUISITION_URI'] = reference_uri
        payload['REFERENCE_CONTEXT'] = {
            'handle': reference_handle,
            'uri': reference_uri,
            'same_image_asset_as_src': bool(
                reference_handle and ev.images.get(reference_handle)
                and ev.images.get('SRC') == ev.images.get(reference_handle)),
        }
    if choice is None:
        choice = client('planner_choice', payload, images, {
            'type': 'object', 'properties': {'uri': {'type': 'string',
                'enum': [ev.handles[h] for h in LABELS]}}, 'required': ['uri'],
            'additionalProperties': False})
    chosen_handle = next(h for h in LABELS if ev.handles[h] == choice['uri'])
    result = {'task': task,
              'choice': chosen_handle,
              'uri': choice['uri'], 'rounds': rounds,
              'inspections': len(rounds), 'beliefs': beliefs,
              'preview_audit': preview_audit,
              'choice_records': config.get('choice_records', 'preview5'),
              'full_original_audit': full_original_audit,
              'stop_reason': stop_reason, 'planner_output': choice,
              'stop_events': stop_events, 'choice_checkpoints': choice_checkpoints,
              'sequential_context': config.get('sequential_context', 'legacy'),
              'predictor_encoding': config.get('predictor_encoding', 'object'),
              'predictor_batching': config.get('predictor_batching', 'serial'),
              'questions_per_modality': question_limit,
              'strict_question_quota': bool(config.get('strict_question_quota', False)),
              'candidate_conditioned_predictor': bool(config.get('candidate_conditioned_predictor', False)),
              'ground_query_schema': bool(config.get('ground_query_schema', False)),
              'copy_visible_query_literals': bool(config.get('copy_visible_query_literals', False)),
              'separate_candidate_query': bool(config.get('separate_candidate_query', False)),
              'predictive_unknown_semantics': bool(config.get('predictive_unknown_semantics', False)),
              'fact_first_reader': bool(config.get('fact_first_reader', False)),
              'isolated_reader': bool(config.get('isolated_reader', False)),
              'receipt_original_evidence': bool(config.get('receipt_original_evidence', False)),
              'known_absence_constraint': bool(config.get('known_absence_constraint', False)),
              'individual_preview_rows': bool(config.get('individual_preview_rows', False)),
              'compact_predictor_json': bool(config.get('compact_predictor_json', False)),
              'compact_prediction_rows_json': bool(config.get('compact_prediction_rows_json', False)),
              'compact_second_round_rows_json': bool(config.get('compact_second_round_rows_json', False)),
              'compact_reader_wire': bool(config.get('compact_reader_wire', False)),
              'canonicalize_reader_refs': bool(config.get('canonicalize_reader_refs', False)),
              'matched_initial_information': bool(config.get('matched_initial_information', False)),
              'shared_image_max_pixels': config.get('shared_image_max_pixels'),
              'reader_row_token_limit': config.get('reader_row_token_limit'),
              'force_eos_on_json_complete': bool(config.get('force_eos_on_json_complete', False)),
              'compact_reader_fallback_support_threshold': config.get('compact_reader_fallback_support_threshold'),
              'fast_boundary_cache': bool(config.get('fast_boundary_cache', False)),
              'balanced_mn_examples': bool(config.get('balanced_mn_examples', False)),
              'discriminative_one_prompt': bool(config.get('discriminative_one_prompt', False)),
              'early_stop': config.get('early_stop', 'none'),
              'stopping_config': stopping_config,
              'choice_images': config.get('choice_images', 'individual' if clean_context else 'legacy_acquired'),
              'selection_attempts': attempts,
              'question_generation_stats': {
                  modality: [item for a in attempts
                             for item in a['question_generation']
                             if item['modality'] == modality]
                  for modality in MODALITIES},
              'reader_stats': reader_stats,
              'collect_all_proposals': collect_all_proposals,
              'collect_all_proposals_rounds': collect_all_rounds,
              'branch_receipts': branch_receipts,
              'policy_calls': deepcopy(client.calls), 'labels_loaded': False,
              'policy_mode': 'sequential_evsi', 'choice_policy': 'planner_choice',
              'selection_strategy': selection_strategy,
              'choice_reference': choice_reference,
              'protocol_version': 'sequential_evsi_v3_stopping' if clean_context else 'sequential_evsi_v2',
              'question_generation_version': ('clean_preview5_global_receipts_rows_v1' if clean_context else
                  'belief_aware_free_query_generation_per_modality_top2_compact_mn_v4'),
              'ablation_flags': {
                  'no_belief': config.get('ablation_flags', {}).get('no_belief', os.environ.get('SEQUENTIAL_ABLATION_NO_BELIEF') == '1'),
                  'no_receipts': config.get('ablation_flags', {}).get('no_receipts', os.environ.get('SEQUENTIAL_ABLATION_NO_RECEIPTS') == '1'),
              }}
    dump(folder / 'decision.json', result)
    return result


def worker(args):
    # Reuse the same local Python-3.9 dependencies as the historical pilots.
    # Preflight imports before paying the cost of loading model weights.
    dependency_root = args.root.resolve().parent
    for name in ('unified_agent_dependencies_py39', 'review_validation_dependencies_py39'):
        sys.path.insert(0, str(dependency_root / name))
    import jsonschema
    from lmformatenforcer.integrations.transformers import build_token_enforcer_tokenizer_data
    for rel, digest in read(args.root / 'code_sha256.json').items():
        if sha(args.root / 'code_snapshot' / rel) != digest:
            raise ValueError('Code snapshot changed: ' + rel)
    for path, digest in read(args.root / 'input_sha256.json').items():
        if sha(path) != digest:
            raise ValueError('Frozen input changed: ' + path)
    for name, digest in read(args.root / 'prompt_sha256.json').items():
        if sha(args.root / 'prompts' / name) != digest:
            raise ValueError('Frozen prompt changed: ' + name)
    config = read(args.root / 'protocol.json')
    dump(args.root / 'progress' / (str(args.worker_id) + '.json'),
         {'phase': 'loading_model', 'pid': os.getpid(), 'time': time.time()})
    model = load_model(config)
    source = Path(config['source'])
    tasks = read(args.root / 'tasks.json')[args.worker_id::config['workers']]
    for task in tasks:
        folder = args.root / 'runs' / task['cohort'] / task['key']
        if (folder / 'decision.json').exists() or (folder / 'failed.json').exists():
            continue
        dump(args.root / 'progress' / (str(args.worker_id) + '.json'),
             {'phase': 'case', 'task': task, 'time': time.time()})
        started = time.time()
        try:
            if config.get('policy_mode') == 'sequential_evsi':
                run_case_sequential(args.root, source, task, model)
            else:
                run_case(args.root, source, task, model)
            print(json.dumps({'event': 'case_done', 'task': task,
                              'seconds': time.time() - started}), flush=True)
        except Exception:
            dump(folder / 'failed.json', {'error': traceback.format_exc()})
            print(traceback.format_exc(), flush=True)
        import torch
        torch.cuda.empty_cache()
    dump(args.root / 'done' / (str(args.worker_id) + '.json'), {'time': time.time()})


def launch(args):
    if (args.root / 'launch.json').exists():
        raise FileExistsError('Pilot was already launched; do not duplicate workers')
    config = read(args.root / 'protocol.json')
    jobs = []
    (args.root / 'logs').mkdir(exist_ok=True)
    for wid in range(config['workers']):
        count = config.get('gpus_per_worker', 2)
        first = config.get('gpu_offset', 0) + count * wid
        devices = list(range(first, first + count))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(map(str, devices)),
                   HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                   TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='2',
                   MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
        with (args.root / 'logs' / (str(wid) + '.log')).open('a') as log:
            interpreter = str(PYTHON39) if PYTHON39.is_file() else sys.executable
            process = subprocess.Popen(
                [interpreter, '-u', str(args.root / 'code_snapshot' / Path(__file__).name),
                 'worker', '--root', str(args.root), '--worker-id', str(wid)],
                env=env, cwd=str(args.root), stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        jobs.append({'worker': wid, 'pid': process.pid, 'gpus': devices})
    dump(args.root / 'launch.json', jobs)
    print(json.dumps(jobs), flush=True)


def report(args):
    config = read(args.root / 'protocol.json')
    source = Path(config['source'])
    results, failures, missing = [], [], []
    availability, questions = Counter(), Counter()
    actual_statuses, signature_pairs = Counter(), Counter()
    receipt_statuses = Counter()
    source_consistency_errors = []
    source_prediction_metrics = Counter()

    def compare(prediction, vector, scope):
        for h in HANDLES:
            actual = vector[h]
            expected = prediction['source'] if h == 'SRC' else prediction['candidates'][h]
            actual_statuses[scope + ':' + actual['availability']] += 1
            if expected['availability'] == 'observable' and actual['availability'] == 'observable':
                signature_pairs[scope + ':both_observable'] += 1
                signature_pairs[scope + ':exact_normalized_match'] += int(
                    expected['signature'] == actual['signature'])

    def compare_source_receipt(prediction, receipt, scope):
        observation = (receipt or {}).get('source_observation') or {}
        if not (receipt or {}).get('valid') or observation.get('status') != 'observable':
            return
        actual = observation.get('signature')
        source_prediction = prediction.get('source', {})
        if source_prediction.get('availability') == 'observable':
            source_prediction_metrics_local = (
                source_prediction.get('signature') == actual)
            source_prediction_metrics[scope + ':src_observable_prediction'] += 1
            source_prediction_metrics[scope + ':src_exact_match'] += int(
                source_prediction_metrics_local)
        candidates = prediction.get('candidates', {})
        observable = [entry.get('signature') for entry in candidates.values()
                      if entry.get('availability') == 'observable']
        matches = sum(signature == actual for signature in observable)
        source_prediction_metrics[scope + ':candidate_observable_predictions'] += len(observable)
        source_prediction_metrics[scope + ':candidate_matches_to_actual_src'] += matches
        source_prediction_metrics[scope + ':candidate_nonmatches_to_actual_src'] += (
            len(observable) - matches)
        source_prediction_metrics[scope + ':receipts_with_actual_src'] += 1
    for task in read(args.root / 'tasks.json'):
        case = task['cohort'] + '/' + task['key']
        folder = args.root / 'runs' / case
        if not (folder / 'decision.json').exists():
            (failures if (folder / 'failed.json').exists() else missing).append(case)
            continue
        decision = read(folder / 'decision.json')
        # Evaluation labels are opened only here, after inference.
        row = read(source / 'inputs' / (case + '.json'))
        gold = read(source / 'labels' / (task['dataset'] + '.json'))[row['source']]
        baseline = read(source / 'runs' / case / 'no_acquisition' / 'decision.json')
        for attempt in decision['selection_attempts']:
            questions['evaluated'] += attempt.get('questions_evaluated', 0)
            questions['diagnostics_emitted'] += len(attempt['selection']['diagnostics'])
            questions['invalid_predictions'] += sum(
                item.get('failure_scope') == 'question'
                for item in attempt.get('invalid_predictions', []))
            questions['batch_failure_events'] += len(attempt.get('batch_failures', []))
            questions['batch_failure_question_count'] += sum(
                len(event.get('question_ids', []))
                for event in attempt.get('batch_failures', []))
            for score in attempt['selection']['diagnostics']:
                questions['scorable'] += int(score.get(
                    'scorable', score.get('observable_candidates', 0) > 0))
                questions['positive'] += int(
                    score.get('score_bits', score.get('source_split_lower_bound_bits', 0)) > 0)
            for prediction in attempt['predictions']:
                for entry in [prediction['source']] + list(prediction['candidates'].values()):
                    availability[entry['availability']] += 1
        for round_ in decision['rounds']:
            reader_output = round_['reader_output']
            if reader_output.get('observation_vector'):
                compare(round_['prediction'], reader_output['observation_vector'], 'policy')
            elif 'valid' in reader_output:
                receipt_statuses['valid' if reader_output.get('valid') else 'invalid_receipt'] += 1
                compare_source_receipt(round_['prediction'], reader_output, 'policy')
        if (folder / 'reader_probe.json').exists():
            probe = read(folder / 'reader_probe.json')
            prediction = next((p for a in decision['selection_attempts']
                               for p in a['predictions']
                               if p['question_id'] == probe['question_id']), None)
            if prediction and probe['result'].get('observation_vector'):
                compare(prediction, probe['result']['observation_vector'], 'diagnostic_probe')
            elif 'valid' in probe['result']:
                receipt_statuses['valid' if probe['result'].get('valid') else 'invalid_receipt'] += 1
                if prediction:
                    compare_source_receipt(prediction, probe['result'], 'diagnostic_probe')
        for round_ in decision['rounds']:
            reader_output = round_['reader_output']
            if reader_output.get('observation_vector'):
                check = reader_output.get('question_check', {})
                source_vector = reader_output['observation_vector']['SRC']
                if check.get('status') in {'answered', 'partially_answered'}:
                    expected_ref = (check['target_ref'] if round_['modality'] in {'attribute', 'relation'}
                                    else 'SRC.image.full')
                    if (source_vector['availability'] != 'observable'
                            or expected_ref not in source_vector['refs']):
                        source_consistency_errors.append(case)
            elif reader_output.get('status') == 'invalid_receipt':
                source_consistency_errors.append(case)
        results.append({
            'case': case, 'dataset': task['dataset'],
            'correct': decision['uri'] == gold, 'baseline_correct': baseline['uri'] == gold,
            'inspections': decision['inspections'], 'stop_reason': decision['stop_reason'],
            'calls': len(decision['policy_calls']),
            'input_tokens': sum(c.get('input_tokens', 0) for c in decision['policy_calls']),
            'output_tokens': sum(c.get('output_tokens', 0) for c in decision['policy_calls']),
            'model_seconds': sum(c.get('seconds', 0) for c in decision['policy_calls']),
            'reader_probe': (folder / 'reader_probe.json').exists(),
            'reader_probe_failed': (folder / 'reader_probe_failed.json').exists(),
            'receipt_statuses': [r['reader_output'].get('status',
                                'valid' if r['reader_output'].get('valid') else 'legacy_vector')
                                for r in decision['rounds']],
            'selected_questions': [r['question_id'] for r in decision['rounds']],
        })
    n = len(results)
    value = {
        'requested': config['n'], 'completed': n, 'failed': failures, 'pending': missing,
        'correct': sum(r['correct'] for r in results),
        'baseline_correct': sum(r['baseline_correct'] for r in results),
        'selection_questions': dict(questions), 'prediction_availability': dict(availability),
        'actual_vector_statuses': dict(actual_statuses),
        'signature_pairs': dict(signature_pairs),
        'receipt_statuses': dict(receipt_statuses),
        'source_prediction_metrics': dict(source_prediction_metrics),
        'answered_but_invalid_source_signature': source_consistency_errors,
        'inspections': sum(r['inspections'] for r in results), 'cases': results,
        'interpretation': ('Small integration diagnostic, not an independent accuracy benchmark. '
                           'Source-anchored candidate matches compare predictions with the actual '
                           'SRC receipt; they are not actual A-J partitions or ARI. Exact '
                           'signature agreement is lexical, not semantic correctness.'),
    }
    value['workers_complete'] = len(list((args.root / 'done').glob('*.json'))) == config['workers']
    value['all_policy_cases_succeeded'] = value['workers_complete'] and not failures and not missing
    all_calls = [read(p) for p in args.root.glob('runs/*/*/calls/*.meta.json')]
    value['total_test_calls_including_probes_and_failures'] = len(all_calls)
    value['total_test_model_seconds_including_probes_and_failures'] = sum(
        c.get('seconds', 0) for c in all_calls)
    dump(args.root / 'report.json', value)
    print(json.dumps(value, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['prepare', 'launch', 'worker', 'report'])
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--n', type=int, default=5)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--gpus-per-worker', type=int, choices=[1, 2], default=2)
    parser.add_argument('--gpu-offset', type=int, default=0)
    parser.add_argument('--worker-id', type=int, default=0)
    parser.add_argument('--policy-mode', choices=['partition', 'sequential_evsi'],
                        default='partition')
    parser.add_argument('--selection-strategy',
                        choices=['adaptive_evsi', 'fixed_order', 'random',
                                 'llm_selection', 'llm_selection_no_mn'],
                        default='adaptive_evsi')
    parser.add_argument('--random-seed', type=int, default=0)
    parser.add_argument('--choice-reference', choices=['frozen', 'none'],
                        default='frozen',
                        help='Whether sequential Choice receives the same-input no-acquisition URI.')
    parser.add_argument('--sequential-context', choices=['legacy', 'compact_clean'], default='legacy')
    parser.add_argument('--predictor-encoding', choices=['object', 'rows', 'pairs'], default='object')
    parser.add_argument('--predictor-prompt-version', choices=['legacy', 'grounded_short', 'decision_query'], default='legacy')
    parser.add_argument('--compact-output-prompt', choices=['none', 'predictor', 'all'], default='none',
                        help='Request compact JSON in the prompt, preserving the full original schema')
    parser.add_argument('--predictor-batching', choices=['serial', 'joint'], default='serial')
    parser.add_argument('--questions-per-modality', type=int, choices=[1, 2], default=2)
    parser.add_argument('--strict-question-quota', action='store_true',
                        help='Require abstention or exactly the fixed quota of executable questions')
    parser.add_argument('--candidate-conditioned-predictor', action='store_true',
                        help='Same Predictor generates questions then forecasts every owner without belief in the likelihood input')
    parser.add_argument('--ground-query-schema', action='store_true',
                        help='Restrict machine query fields to SRC predicates visible in Preview=5')
    parser.add_argument('--copy-visible-query-literals', action='store_true',
                        help='Copy visible source literals and roles without limiting queries to preview fields')
    parser.add_argument('--separate-candidate-query', action='store_true',
                        help='Generate SRC and candidate schema/language retrieval terms separately')
    parser.add_argument('--predictive-unknown-semantics', action='store_true',
                        help='Distinguish future Reader Unknown from currently unseen preview values')
    parser.add_argument('--fact-first-reader', action='store_true',
                        help='Generate cited actual facts before classifying the same observation labels')
    parser.add_argument('--isolated-reader', action='store_true',
                        help='Same modality Reader extracts SRC then compares each owner on isolated bounded pages')
    parser.add_argument('--receipt-original-evidence', action='store_true',
                        help='Pass only valid Reader-cited original rows with receipts to Predictor and Choice')
    parser.add_argument('--known-absence-constraint', action='store_true',
                        help='Schema-enforce Unknown for absent original modalities, without repairing model probabilities')
    parser.add_argument('--strict-source-token-prompt', action='store_true',
                        help='Prompt for exact SRC predicate tokens without constraining the query schema')
    parser.add_argument('--individual-preview-rows', action='store_true',
                        help='Present the same five sampled original rows with explicit record boundaries')
    parser.add_argument('--compact-predictor-json', action='store_true',
                        help='Experimental: suppress structural JSON whitespace, retain spaces inside strings')
    parser.add_argument('--compact-prediction-rows-json', action='store_true',
                        help='Experimental: compact only A-J prediction rows, preserving question/query output choices')
    parser.add_argument('--compact-second-round-rows-json', action='store_true',
                        help='Experimental: keep first-round Predictor identical, compact only second-round A-J rows')
    parser.add_argument('--compact-reader-wire', action='store_true',
                        help='Experimental: shorter Reader JSON keys; expand to original receipt before validation')
    parser.add_argument('--canonicalize-reader-refs', action='store_true',
                        help='Deduplicate repeated citation IDs before unchanged owner/target validation')
    parser.add_argument('--matched-initial-information', action='store_true',
                        help='Shared real initial images/resolution in every role; no hidden original counts')
    parser.add_argument('--long-context-cache', choices=['default', 'offloaded_long', 'synchronous_offloaded_long'], default='default',
                        help='Optional full-precision CPU KV storage for long contexts; never truncate inputs')
    parser.add_argument('--cache-offload-threshold', type=int, default=16384)
    parser.add_argument('--reader-row-token-limit', type=int,
                        help='Experimental per-owner Reader page token cap; retrieval still searches full originals')
    parser.add_argument('--force-eos-on-json-complete', action='store_true',
                        help='Experimental: stop generation immediately once constrained JSON can legally end')
    parser.add_argument('--compact-reader-fallback-support-threshold', type=int,
                        help='Experimental: verbose Reader fallback when compact receipt has at most this many Supports')
    parser.add_argument('--fast-boundary-cache', action='store_true',
                        help='Experimental: reuse exactly matching fixed-schema JSON boundary allowlists')
    parser.add_argument('--balanced-mn-examples', action='store_true',
                        help='Replace the single numeric M/N example with diverse observability examples')
    parser.add_argument('--discriminative-one-prompt', action='store_true',
                        help='Compare source-anchored query alternatives internally before emitting one question')
    parser.add_argument('--weak-question-filter', action='store_true',
                        help='Experimental label-blind rejection of presence/format-only attribute questions.')
    parser.add_argument('--early-stop', choices=['none', 'evidence', 'evidence_choice'], default='none')
    parser.add_argument('--checkpoint-choice', action='store_true')
    parser.add_argument('--planner-stop-advice', action='store_true',
                        help='Optional diagnostic stop boolean; evidence_choice requires only the ordinary URI output.')
    parser.add_argument('--choice-images', choices=['initial_preview', 'individual'], default='initial_preview')
    parser.add_argument('--choice-records', choices=['preview5', 'all_original'], default='preview5')
    parser.add_argument('--neutral-policy-context', action='store_true',
                        help='Hide the experiment-arm label from terminal Choice in every control')
    parser.add_argument('--stop-posterior', type=float, default=.95)
    parser.add_argument('--stop-margin', type=float, default=.5)
    parser.add_argument('--stop-evsi', type=float, default=.005)
    parser.add_argument('--dataset', type=str, default=None)
    parser.add_argument('--keys', type=str, default='')
    parser.add_argument('--task-manifest', type=Path)
    parser.add_argument('--task-group', type=str)
    parser.add_argument('--budget', type=int, default=2)
    parser.add_argument('--collect-all-proposals', action='store_true',
                        help='Execute every valid first-round modality proposal and save its Reader Receipt.')
    parser.add_argument('--collect-all-proposals-rounds', type=int, default=1,
                        help='Number of initial rounds for all-proposal Receipt collection.')
    args = parser.parse_args()
    args.root = args.root.resolve()
    {'prepare': prepare, 'launch': launch, 'worker': worker, 'report': report}[args.mode](args)


if __name__ == '__main__':
    main()
