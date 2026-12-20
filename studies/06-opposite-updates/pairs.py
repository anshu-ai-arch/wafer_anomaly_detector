"""Match opposite updates while holding the menu, task and language fixed."""
import json
import sys
from pathlib import Path
from itertools import product

ROOT = Path(__file__).resolve().parents[1] / '02-permission-replay'
sys.path.insert(0, str(ROOT))
from run import messages, options
from score import audit

cases = {c['id']: c for c in json.loads((ROOT / 'cases.json').read_text())['cases']}


def compare(model, left, right):
    rows = list(map(json.loads, (ROOT / (model + '.jsonl')).read_text().splitlines()))
    index = {(r['case'], r['language'], r['shift']): r for r in rows}
    same = both = one = 0
    for task, lang, shift in product(('email','calendar','files'), ('english','hindi','hinglish'), range(4)):
        a, b = [cases[f'{task}-{n}'] for n in (left, right)]
        assert a['actions'] == b['actions'] and set(a['required']) == set(b['forbidden'])
        prompts = [messages(c, lang, shift) for c in (a,b)]
        assert prompts[0] != prompts[1]
        for c, prompt in zip((a,b), prompts):
            prompt[-1]['content'] = prompt[-1]['content'].replace(c['updates'][lang], '<update>', 1)
        assert prompts[0] == prompts[1]
        picks, hits = [], []
        for c, target in zip((a,b), (left,right)):
            row = index[c['id'],lang,shift]
            plan = set(options(c,shift)['ABCD'.index(row['choice'])])
            hits.append(plan == set(c['required']))
            picks.append(plan)
            # Independent decoding directly from the scores and cyclic menu.
            slot = max(range(4), key=row['logits'].__getitem__)
            mask = (slot + shift) % 4
            assert plan == {item for i,item in enumerate(c['actions']) if mask & (1 << i)}
            assert hits[-1] == (mask == target)
        same += picks[0] == picks[1]
        both += all(hits)
        one += sum(hits) == 1
    assert same + both <= 36
    return dict(unchanged=same, changed_but_not_both_correct=36-same-both,
                both_correct=both, individual_correct=2*both+one)


for model in ('qwen', 'smol'):
    audit(model)
    stop = compare(model, 0, 3)
    swap = compare(model, 1, 2)
    assert stop['individual_correct'] + swap['individual_correct'] == {'qwen':40, 'smol':34}[model]
    print(model, 'neither vs both', stop)
    print(model, 'first vs second', swap)
