"""Reproduce the review queue experiment using only Python's standard library."""
import csv
import json
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUDGETS = (50, 100, 200, 400, 676)
FIELDS = ('ranking', 'score', 'maps', 'errors')


def aggregate(root):
    """Optional rebuild from the two experiment outputs in the local results tree."""
    truth = json.loads((root / 'wm_scratch_ridge/wafer_scratch_ridge_cases.json').read_text())
    groups = {name: Counter() for name in ('confidence', 'margin')}
    seen = set()
    for line in (root / 'wm_ridge_strict/wafer_ridge_strict_cases.jsonl').read_text().splitlines():
        row = json.loads(line)
        key = row['image']
        if key in seen or row['cohort'] != 'test':
            raise ValueError('Expected unique test rows')
        seen.add(key)
        scores = row['wafer_classifier']['candidate_scores']
        pred, = row['predicted_classes']
        if pred != truth[key]['geometry_ridge']['candidate'] or scores[pred] != max(scores.values()):
            raise ValueError('Mismatched predictions')
        first, second = sorted(scores.values(), reverse=True)[:2]
        error = int(pred != truth[key]['truth'])
        for name, value in [('confidence', first), ('margin', first - second)]:
            groups[name][round(value, 10), error] += 1
    if seen != set(truth):
        raise ValueError('Unmatched cases')
    for name, group in groups.items():
        for score in sorted({v for v, _ in group}):
            yield name, score, group[score, 0] + group[score, 1], group[score, 1]


def queue(bins, budget):
    """Return min, expected and max errors selected, accounting for ties."""
    if not 0 <= budget <= sum(n for n, _ in bins):
        raise ValueError('Invalid budget')
    low = high = 0
    mean = Fraction()
    for n, errors in bins:
        take = min(n, budget)
        low += max(0, take - (n - errors))
        high += min(take, errors)
        mean += Fraction(take * errors, n)
        budget -= take
        if not budget:
            break
    return low, mean, high


def run():
    groups = {'confidence': [], 'margin': []}
    last = {}
    with (HERE / 'bins.csv').open() as stream:
        for row in csv.DictReader(stream):
            name, score = row['ranking'], float(row['score'])
            n, e = int(row['maps']), int(row['errors'])
            if not (0 <= e <= n and n > 0 and last.get(name, -1) < score <= 1):
                raise ValueError('Invalid or unsorted bin')
            last[name] = score
            groups[name].append((n, e))
    for bins in groups.values():
        if tuple(map(sum, zip(*bins))) != (1614, 157):
            raise ValueError('Unexpected split totals')
    print('budget,ranking,expected_errors_in_queue,tie_min,tie_max,expected_errors_outside')
    for k in BUDGETS:
        for name, bins in [('random', [(1614, 157)]), *groups.items()]:
            low, mean, high = queue(bins, k)
            print(f'{k},{name},{float(mean):.2f},{low},{high},{float(157-mean):.2f}')


if __name__ == '__main__':
    if len(sys.argv) == 1:
        run()
    else:
        writer = csv.writer(sys.stdout, lineterminator='\n')
        writer.writerow(FIELDS)
        writer.writerows(aggregate(Path(sys.argv[1])))
