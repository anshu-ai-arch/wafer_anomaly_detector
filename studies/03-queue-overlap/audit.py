"""Paired audit on a frozen model. Only the aggregate table is published."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
K = 200
GROUPS = ('both', 'confidence_only', 'margin_only', 'neither')


def build(root):
    labels = json.loads((root / 'wm_scratch_ridge/wafer_scratch_ridge_cases.json').read_text())
    rows = {}
    for line in (root / 'wm_ridge_strict/wafer_ridge_strict_cases.jsonl').read_text().splitlines():
        case = json.loads(line)
        key = case['image']
        if key in rows or case['cohort'] != 'test':
            raise ValueError('Duplicate or non-test case')
        pred, = case['predicted_classes']
        scores = case['wafer_classifier']['candidate_scores']
        first, second = sorted(scores.values(), reverse=True)[:2]
        if pred != labels[key]['geometry_ridge']['candidate'] or scores[pred] != first:
            raise ValueError('Prediction mismatch')
        rows[key] = (round(first, 10), round(first-second, 10), labels[key]['truth'], pred)
    if set(rows) != set(labels) or len(rows) != 1614:
        raise ValueError('Incomplete join')
    queues = []
    for col in (0, 1):
        order = sorted(rows, key=lambda k: rows[k][col])
        if rows[order[K-1]][col] == rows[order[K]][col]:
            raise ValueError('Boundary tie')
        queues.append(set(order[:K]))
    conf, margin = queues
    table = Counter()
    for key, (_, _, truth, pred) in rows.items():
        group = GROUPS[int(key not in margin) + 2*int(key not in conf)]
        table[truth, group] += 1
        table[truth, group + '_errors'] += int(truth != pred)
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['true_class','queue','maps','errors'])
    for label in sorted({r[2] for r in rows.values()}):
        for group in GROUPS:
            writer.writerow([label, group, table[label,group], table[label,group+'_errors']])


def summarize():
    with (HERE / 'counts.csv').open() as f:
        rows = list(csv.DictReader(f))
    counts = Counter()
    classes = sorted({r['true_class'] for r in rows})
    if len(classes) != 9 or len(rows) != 36 or len({(r['true_class'], r['queue']) for r in rows}) != 36:
        raise ValueError('Invalid table')
    for r in rows:
        g, n, e = r['queue'], int(r['maps']), int(r['errors'])
        if g not in GROUPS or not 0 <= e <= n:
            raise ValueError('Invalid counts')
        counts[g] += n
        counts[g+'_errors'] += e
    if any(counts['both'] + counts[g] != K for g in GROUPS[1:3]):
        raise ValueError('Review budget mismatch')
    for g in GROUPS:
        print(f"{g}: {counts[g+'_errors']} errors in {counts[g]} maps")
    print('Change in errors queued when switching to margin, by true class')
    for c in classes:
        by = {r['queue']: int(r['errors']) for r in rows if r['true_class'] == c}
        print(f"{c}: {by['margin_only'] - by['confidence_only']:+d}")


if __name__ == '__main__':
    if len(sys.argv) == 2:
        build(Path(sys.argv[1]))
    else:
        summarize()
