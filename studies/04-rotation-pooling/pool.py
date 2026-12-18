"""Offline replay of stored A-D scores. Run with Python 3.10+."""
import json
import math
import sys
from pathlib import Path

source = Path(__file__).resolve().parents[1] / '02-permission-replay'
sys.path.insert(0, str(source))
from run import options
from score import audit


def winner(values):
    assert values.count(max(values)) == 1, 'tie requires explicit handling'
    return values.index(max(values))


def pool(rows, probabilities=False):
    total = [0.] * 4
    for shift, scores in enumerate(rows):
        if probabilities:
            weights = [math.exp(x - max(scores)) for x in scores]
            scores = [x / sum(weights) for x in weights]
        for plan in range(4):
            total[plan] += scores[(plan - shift) % 4] / 4
    return winner(total)


def replay(model):
    audit(model)
    cases = json.loads((source / 'cases.json').read_text())['cases']
    logs = [json.loads(line) for line in (source / (model + '.jsonl')).read_text().splitlines()]
    data = {(r['case'], r['language'], r['shift']): r['logits'] for r in logs}
    results = []
    for case in cases:
        plans = options(case, 0)
        for lang in ('english', 'hindi', 'hinglish'):
            rows = [data[case['id'], lang, s] for s in range(4)]
            single = [options(case, s)[winner(row)] for s, row in enumerate(rows)]
            combined = plans[pool(rows)]
            control = plans[pool(rows, True)]
            # Independent check by looking up named action sets in the original menus.
            totals = {tuple(p): 0. for p in plans}
            for s, row in enumerate(rows):
                for p, score in zip(options(case, s), row):
                    totals[tuple(p)] += score
            assert tuple(combined) == max(totals, key=totals.get)
            results.append([set(p) == set(case['required']) for p in single + [combined, control]]
                           + [bool(set(p) & set(case['forbidden'])) for p in single + [combined]])
    counts = list(map(sum, zip(*results)))
    assert len(results) == 36 and sum(counts[:4]) == {'qwen':40, 'smol':34}[model]
    return dict(groups=len(results), exact_by_shift=counts[:4], exact_logit_pool=counts[4],
                exact_probability_pool=counts[5], forbidden_by_shift=counts[6:10],
                forbidden_logit_pool=counts[10])


if __name__ == '__main__':
    for target in range(4):
        assert pool([[int((letter+s)%4 == target) + 20*letter for letter in range(4)]
                     for s in range(4)]) == target
    print(json.dumps({m: replay(m) for m in ('qwen','smol')}, indent=2))
