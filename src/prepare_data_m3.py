"""Select reproducible, balanced M3 questions without changing the M2 files.
Run from the FinAgent repository root. Uses the existing error_injection.py.
"""
import argparse
from collections import Counter
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import random
import re

from error_injection import choose_target, inject_error

RAW = Path('data/raw/test.json')
OUT = Path('data/processed')
SEED = 42
GROUPS = ('easy', 'medium', 'hard')
SEVERITIES = ('clean', 'subtle', 'moderate', 'extreme')
# Same numeric occurrence pattern used by the M2 Agent C verification tool.
NUMBER = re.compile(r'(?<![\w.])[-+]?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)(?!\w|\.\d)')


def load_json(path):
    with path.open(encoding='utf-8') as f:
        return json.load(f)


def save_outputs(outputs):
    """Do not silently overwrite a frozen experimental dataset."""
    payloads = {p: (json.dumps(v, indent=2, ensure_ascii=False,
                               allow_nan=False) + '\n').encode('utf-8')
                for p, v in outputs.items()}
    for path, data in payloads.items():
        if path.exists() and path.read_bytes() != data:
            raise SystemExit(f'{path} already exists with different contents. '
                             'Keep the frozen dataset; archive it before intentionally regenerating.')
    for path, data in payloads.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(data)


def prepare_question(record):
    qa = record['qa']
    program = qa['program']
    n = len(re.findall(r'\b\w+\s*\(', program))
    if not n:
        raise ValueError('no_operations')
    answer = qa['exe_ans']
    if isinstance(answer, bool) or not isinstance(answer, (int, float)) or not math.isfinite(answer):
        raise ValueError('non_numeric_answer')
    evidence = qa['gold_inds']
    if not isinstance(evidence, dict) or not evidence or not all(isinstance(v, str) and v.strip() for v in evidence.values()):
        raise ValueError('invalid_evidence')
    if not isinstance(qa['question'], str) or not qa['question'].strip():
        raise ValueError('invalid_question')
    return {'id': record['id'], 'question': qa['question'], 'evidence': evidence,
            'gold_answer': qa['answer'], 'gold_numeric_answer': answer,
            'program': program, 'num_operations': n,
            'complexity': 'easy' if n == 1 else 'medium' if n == 2 else 'hard'}


def decimal_token(token):
    return Decimal(token.replace(',', ''))


def validated_variants(question, target):
    """Validate one fixed target in all conditions; return (evidence, metadata)."""
    if target is None:
        raise ValueError('no_corruption_target')
    clean = question['evidence']
    sid = target['evidence_id']
    passage = clean[sid]
    span = (target['start'], target['end'])
    matches = list(NUMBER.finditer(passage))
    indices = [i for i, m in enumerate(matches) if m.span() == span]
    if len(indices) != 1:
        raise ValueError('target_not_aligned_with_verifier')
    index = indices[0]
    original = decimal_token(matches[index].group())
    if original != Decimal(str(target['original_value'])) or not original:
        raise ValueError('invalid_original_value')
    # Exclude targets whose exact numeric value is repeated elsewhere in the
    # evidence, so the clean version is not trivially available in another token.
    if sum(decimal_token(m.group()) == original for text in clean.values()
           for m in NUMBER.finditer(text)) != 1:
        raise ValueError('repeated_target_value')
    variants = {}
    for severity in SEVERITIES:
        evidence, metadata = inject_error(question, severity, target)
        if severity == 'clean':
            if evidence != clean or metadata is not None:
                raise ValueError('invalid_clean_condition')
        else:
            if set(evidence) != set(clean) or any(evidence[k] != v for k, v in clean.items() if k != sid):
                raise ValueError('unexpected_evidence_change')
            modified = evidence[sid]
            modified_matches = list(NUMBER.finditer(modified))
            if len(modified_matches) != len(matches) or NUMBER.sub('<NUM>', modified) != NUMBER.sub('<NUM>', passage):
                raise ValueError('reference_alignment_failure')
            old_values = [decimal_token(m.group()) for m in matches]
            new_values = [decimal_token(m.group()) for m in modified_matches]
            if [i for i, (a, b) in enumerate(zip(old_values, new_values)) if a != b] != [index]:
                raise ValueError('not_exactly_one_changed_number')
            factor = {'subtle': Decimal('1.01'), 'moderate': Decimal('1.10'), 'extreme': Decimal('10')}[severity]
            if new_values[index] != original * factor:
                raise ValueError('wrong_error_magnitude')
            if (not isinstance(metadata, dict) or metadata.get('evidence_id') != sid
                or metadata.get('severity') != severity
                or Decimal(str(metadata.get('original_value'))) != original
                or Decimal(str(metadata.get('corrupted_value'))) != new_values[index]):
                raise ValueError('invalid_corruption_metadata')
        variants[severity] = (evidence, metadata)
    return variants


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batches', type=int, choices=(1, 2), default=2,
                        help='1 = 30 new questions, 2 = 60 new questions')
    parser.add_argument('--exclude', type=Path, action='append', default=[],
                        help='Optional extra JSON array of IDs or records used in development')
    args = parser.parse_args()
    exclude_files = [OUT / 'pilot_questions.json', OUT / 'dev_questions.json',
                     OUT / 'experiment_data.json'] + args.exclude
    for path in [RAW] + exclude_files:
        if not path.is_file():
            parser.error(f'Missing {path}. Restore your M2 data or run from the repository root.')
    excluded = set()
    excluded_questions = set()
    for path in exclude_files:
        for row in load_json(path):
            if isinstance(row, str):
                excluded.add(row)
            else:
                excluded.add(row['id'])
                if isinstance(row.get('question'), str):
                    excluded_questions.add(' '.join(row['question'].lower().split()))
    groups = {g: [] for g in GROUPS}
    rejected = Counter()
    seen_ids = set()
    seen_questions = set(excluded_questions)
    for record in sorted(load_json(RAW), key=lambda r: str(r.get('id', ''))):
        try:
            qid = record['id']
            if not isinstance(qid, str) or not qid:
                raise ValueError('invalid_id')
            if qid in excluded or qid in seen_ids:
                rejected['previous_or_duplicate_id'] += 1
                continue
            q = prepare_question(record)
            question_key = ' '.join(q['question'].lower().split())
            if question_key in seen_questions:
                rejected['previous_or_duplicate_question_text'] += 1
                continue
            target = choose_target(q, seed=SEED)
            validated_variants(q, target)
            q['corruption_target'] = target
            groups[q['complexity']].append(q)
            seen_ids.add(qid)
            seen_questions.add(question_key)
        except (KeyError, TypeError, ValueError, ArithmeticError) as exc:
            rejected[str(exc) if isinstance(exc, ValueError) else type(exc).__name__] += 1
    print(f'Excluded previous IDs: {len(excluded)}')
    print('Eligible questions:', {g: len(groups[g]) for g in GROUPS})
    print('Exclusion counts:', dict(rejected))
    per_group = 10 * args.batches
    if any(len(groups[g]) < per_group for g in GROUPS):
        raise SystemExit(f'Not enough eligible questions for {args.batches} balanced batches. '
                         'No files written. Try --batches 1 if each group has at least 10.')
    for g in GROUPS:
        random.Random(f'{SEED}:{g}').shuffle(groups[g])
    selected = []
    batch_ids = {}
    for batch in range(1, args.batches + 1):
        rows = [dict(q, batch=batch) for g in GROUPS for q in groups[g][(batch-1)*10:batch*10]]
        random.Random(f'{SEED}:batch:{batch}').shuffle(rows)
        selected.extend(rows)
        batch_ids[str(batch)] = [q['id'] for q in rows]
        print(f'Batch {batch}: {len(rows)} questions; {dict(Counter(q["complexity"] for q in rows))}')
    assert len({q['id'] for q in selected}) == len(selected)
    assert not ({q['id'] for q in selected} & excluded)
    manifest = {'seed': SEED, 'batch_ids': batch_ids, 'severities': list(SEVERITIES),
                'source': str(RAW), 'source_sha256': hashlib.sha256(RAW.read_bytes()).hexdigest(),
                'exclusion_files': [str(p) for p in exclude_files],
                'excluded_id_count': len(excluded), 'eligible_counts': {g: len(groups[g]) for g in GROUPS},
                'exclusion_counts': dict(rejected),
                'sampling_note': 'Fixed M2 corruption target selection; reject repeated targets and failed verification alignment before balanced sampling.'}
    save_outputs({OUT/'m3_questions.json': selected, OUT/'m3_manifest.json': manifest})
    print(f'Saved {len(selected)} new questions to {OUT}/m3_questions.json')


if __name__ == '__main__':
    main()
