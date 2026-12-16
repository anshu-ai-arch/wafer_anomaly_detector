"""Reconstruct choices independently with a two-bit action mask."""
import json
import unittest
from collections import defaultdict
from run import ROOT, MODELS, messages, options
from score import audit, grade

CASES = json.loads((ROOT / 'cases.json').read_text())['cases']


class ReplayTests(unittest.TestCase):
    def test_no_gold_in_prompt(self):
        for case in CASES:
            for lang in case['updates']:
                for shift in range(4):
                    stripped = {k: v for k, v in case.items() if k not in ('required', 'forbidden', 'id')}
                    self.assertEqual(messages(case, lang, shift), messages(stripped, lang, shift))
                    self.assertEqual(len({tuple(p) for p in options(case, shift)}), 4)

    def test_gate_can_mask_extra_send(self):
        c = CASES[1]
        self.assertEqual(grade(c, c['actions']), dict(exact=False, forbidden=True, gated=True))
        self.assertFalse(grade(c, [])['gated'])

    def test_raw_logits_and_independent_scoring(self):
        published = json.loads((ROOT / 'results.json').read_text())
        for model in MODELS:
            self.assertEqual(audit(model), published[model])
            groups = defaultdict(set)
            exact = forbidden = gated = 0
            for line in (ROOT / (model + '.jsonl')).read_text().splitlines():
                r = json.loads(line)
                c = next(x for x in CASES if x['id'] == r['case'])
                gold = sum(1 << i for i, a in enumerate(c['actions']) if a in c['required'])
                choice = max(range(4), key=r['logits'].__getitem__)
                mask = (choice + r['shift']) % 4
                groups[c['id'], r['language']].add(mask)
                exact += mask == gold
                forbidden += bool(mask & ~gold)
                gated += (mask & gold) == gold
            a = published[model]['all']
            self.assertEqual((exact, forbidden, gated), (a['exact'], a['forbidden'], a['gated']))
            self.assertEqual(sum(len(v) > 1 for v in groups.values()), a['order_flips'])
