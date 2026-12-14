"""Generate four severity conditions and two balanced M3 batch files."""
from collections import Counter
import csv
import io
from pathlib import Path

from prepare_data_m3 import (OUT, GROUPS, SEVERITIES, load_json,
                             save_outputs, validated_variants)


def main():
    questions = load_json(OUT / 'm3_questions.json')
    manifest = load_json(OUT / 'm3_manifest.json')
    if not questions or len({q['id'] for q in questions}) != len(questions):
        raise SystemExit('Question list is empty or contains duplicate IDs.')
    excluded = set()
    for filename in manifest['exclusion_files']:
        for row in load_json(Path(filename)):
            excluded.add(row if isinstance(row, str) else row['id'])
    if excluded & {q['id'] for q in questions}:
        raise SystemExit('M3 contains a previously used question ID.')
    batches = sorted({q['batch'] for q in questions})
    if batches not in ([1], [1, 2]):
        raise SystemExit('Invalid batch numbering.')
    all_records = []
    outputs = {}
    review = []
    for batch in batches:
        rows = [q for q in questions if q['batch'] == batch]
        if [q['id'] for q in rows] != manifest['batch_ids'][str(batch)]:
            raise SystemExit('Question IDs do not match the frozen manifest.')
        if Counter(q['complexity'] for q in rows) != Counter({g: 10 for g in GROUPS}):
            raise SystemExit(f'Batch {batch} is not balanced.')
        records = []
        for q in rows:
            target = q['corruption_target']
            variants = validated_variants(q, target)
            for severity in SEVERITIES:
                evidence, metadata = variants[severity]
                # Same schema as M2; gold/reference data is backend/evaluator only.
                records.append({'id': q['id'], 'question': q['question'],
                                'complexity': q['complexity'], 'num_operations': q['num_operations'],
                                'severity': severity, 'retrieval_evidence': evidence,
                                'verification_evidence': q['evidence'], 'gold_answer': q['gold_answer'],
                                'gold_numeric_answer': q['gold_numeric_answer'],
                                'corruption_metadata': metadata})
            sid = target['evidence_id']
            review.append({'batch': batch, 'id': q['id'], 'complexity': q['complexity'],
                           'question': q['question'], 'program': q['program'],
                           'gold_answer': q['gold_answer'], 'source_id': sid,
                           'original_value': target['original_value'],
                           'clean_passage': q['evidence'][sid],
                           **{s + '_passage': variants[s][0][sid] for s in SEVERITIES if s != 'clean'}})
        if len(records) != 120 or Counter(r['severity'] for r in records) != Counter({s: 30 for s in SEVERITIES}):
            raise SystemExit('Unexpected batch size or severity counts.')
        outputs[OUT / f'm3_batch_{batch}.json'] = records
        all_records.extend(records)
        print(f'Batch {batch}: {len(rows)} questions, {len(records)} records')
    if len({(r['id'], r['severity']) for r in all_records}) != len(all_records):
        raise SystemExit('Duplicate experimental record.')
    outputs[OUT/'m3_experiment_data.json'] = all_records
    buf = io.StringIO(newline='')
    writer = csv.DictWriter(buf, fieldnames=list(review[0]))
    writer.writeheader()
    writer.writerows(review)
    review_path = OUT/'m3_corruption_review.csv'
    review_bytes = buf.getvalue().encode('utf-8')
    if review_path.exists() and review_path.read_bytes() != review_bytes:
        raise SystemExit(f'{review_path} already exists with different contents.')
    save_outputs(outputs)
    if not review_path.exists():
        review_path.write_bytes(review_bytes)
    print(f'Total: {len(questions)} questions, {len(all_records)} experiment records')
    print('Severity counts:', dict(Counter(r['severity'] for r in all_records)))
    print('No M2 files changed; no API calls made.')
    print(f'Manual review: {review_path}')


if __name__ == '__main__':
    main()
