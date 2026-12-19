"""Compare errors outside two fixed review queues."""
import csv
import json
import sys
from pathlib import Path
from fractions import Fraction

HERE = Path(__file__).resolve().parent


def rebuild(root):
    labels = json.loads((root / 'wm_scratch_ridge/wafer_scratch_ridge_cases.json').read_text())
    scores = {}
    for line in (root / 'wm_ridge_strict/wafer_ridge_strict_cases.jsonl').read_text().splitlines():
        r = json.loads(line)
        key = r['image']
        pred, = r['predicted_classes']
        values = r['wafer_classifier']['candidate_scores']
        first, second = sorted(values.values(), reverse=True)[:2]
        assert key not in scores and r['cohort'] == 'test'
        assert pred == labels[key]['geometry_ridge']['candidate'] and values[pred] == first
        scores[key] = (round(first, 10), round(first-second, 10), pred)
    assert len(scores) == 1614 and set(scores) == set(labels)
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['ranking','correct','wrong_pattern','false_alarm','missed_defect'])
    for i, rank in enumerate(('confidence', 'margin')):
        order = sorted(scores, key=lambda k: scores[k][i])
        assert scores[order[199]][i] < scores[order[200]][i]
        counts = [0]*4
        for k in order[200:]:
            t, p = labels[k]['truth'], scores[k][2]
            category = 0 if p == t else 3 if p == 'none' else 2 if t == 'none' else 1
            counts[category] += 1
        writer.writerow([rank, *counts])


def report():
    with (HERE / 'counts.csv').open() as f:
        rows = {r.pop('ranking'): list(map(int, r.values())) for r in csv.DictReader(f)}
    with (HERE.parent / '03-queue-overlap/counts.csv').open() as f:
        prior = list(csv.DictReader(f))
    for rank, (correct, pattern, alarm, miss) in rows.items():
        outside = [r for r in prior if r['queue'] not in ('both', rank+'_only')]
        assert sum(int(r['maps']) for r in outside) == correct+pattern+alarm+miss == 1414
        assert sum(int(r['errors']) for r in outside) == pattern+alarm+miss
        assert sum(int(r['errors']) for r in outside if r['true_class']=='none') == alarm
        print(rank, 'outside errors', pattern+alarm+miss, 'missed defects', miss)
    _, a, b, c = rows['confidence']
    _, x, y, z = rows['margin']
    threshold = Fraction(a+b-x-y, z-c)
    assert z > c and threshold > 1
    print('miss weight | confidence | margin')
    for w in (1, 2, threshold, 3, 5):
        left, right = a+b+w*c, x+y+w*z
        assert (left-right) == (threshold-w)*(z-c)
        print(w, left, right, sep=' | ')


if __name__ == '__main__':
    rebuild(Path(sys.argv[1])) if len(sys.argv)>1 else report()
