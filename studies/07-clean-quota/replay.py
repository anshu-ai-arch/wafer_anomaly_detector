"""Review 50 predicted-clean and 150 predicted-defect maps."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from fractions import Fraction

HERE = Path(__file__).resolve().parent


def build(root):
    truth = json.loads((root / 'wm_scratch_ridge/wafer_scratch_ridge_cases.json').read_text())
    seen = set()
    bins = Counter()
    for line in (root / 'wm_ridge_strict/wafer_ridge_strict_cases.jsonl').read_text().splitlines():
        r = json.loads(line)
        key = r['image']
        assert key not in seen and r['cohort'] == 'test'
        seen.add(key)
        pred, = r['predicted_classes']
        scores = r['wafer_classifier']['candidate_scores']
        top, second = sorted(scores.values(), reverse=True)[:2]
        assert scores[pred] == top and pred == truth[key]['geometry_ridge']['candidate']
        group = 'clean' if pred == 'none' else 'defect'
        bins[round(top-second,10), group, int(pred != truth[key]['truth'])] += 1
    assert seen == set(truth) and len(seen) == 1614
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(['gap','prediction','maps','errors'])
    for gap, group in sorted({(g,p) for g,p,e in bins}):
        errors = bins[gap,group,1]
        out.writerow([gap,group,bins[gap,group,0]+errors,errors])


def replay(rows, slots):
    low = high = clean = 0
    expected = Fraction()
    for _, group, n, errors in rows:
        take = min(n, slots)
        slots -= take
        low += max(0, take - (n-errors))
        high += min(take, errors)
        expected += Fraction(take*errors, n)
        if group == 'clean':
            assert take in (0,n)
            clean += errors if take else 0
    assert slots == 0
    return low, high, expected, clean


def report():
    with (HERE/'bins.csv').open() as f:
        rows = sorted((float(r['gap']),r['prediction'],int(r['maps']),int(r['errors']))
                      for r in csv.DictReader(f))
    with (HERE.parent/'01-review-budget/bins.csv').open() as f:
        old = {float(r['score']):(int(r['maps']),int(r['errors']))
               for r in csv.DictReader(f) if r['ranking']=='margin'}
    assert set(old) == {g for g,*_ in rows}
    for g, counts in old.items():
        assert counts == tuple(sum(r[i] for r in rows if r[0]==g) for i in (2,3))
    assert rows_unique_cut(rows,200)
    total = sum(e for _,p,n,e in rows if p=='clean')
    base = replay(rows,200)
    assert base[:2] == (83,83) and total-base[3] == 14
    quota = tuple(map(sum, zip(*(replay([r for r in rows if r[1]==p],k)
                                 for p,k in [('clean',50),('defect',150)]))))
    for name,(lo,hi,mean,caught) in [('global',base),('quota',quota)]:
        print(name, 'missed defects outside',total-caught,'all errors outside',
              157-hi,'to',157-lo,'mean',157-mean)


def rows_unique_cut(rows,k):
    scores = [g for g,p,n,e in rows for _ in range(n)]
    return scores[k-1] < scores[k]


if __name__ == '__main__':
    build(Path(sys.argv[1])) if len(sys.argv)>1 else report()
