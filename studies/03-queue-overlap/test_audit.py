import csv
import contextlib
import io
import unittest
from audit import HERE, summarize


class Checks(unittest.TestCase):
    def test_against_published_marginals(self):
        with (HERE / 'counts.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(sum(int(r['maps']) for r in rows), 1614)
        self.assertEqual(sum(int(r['errors']) for r in rows), 157)
        with (HERE.parent / '01-review-budget' / 'bins.csv').open() as f:
            bins = list(csv.DictReader(f))
        for rank in ('confidence', 'margin'):
            count = wrong = 0
            for b in bins:
                if b['ranking'] == rank and count < 200:
                    count += int(b['maps'])
                    wrong += int(b['errors'])
            self.assertEqual(count, 200)
            selected = [r for r in rows if r['queue'] in ('both', rank + '_only')]
            self.assertEqual(sum(int(r['errors']) for r in selected), wrong)

    def test_summary(self):
        result = io.StringIO()
        with contextlib.redirect_stdout(result):
            summarize()
        self.assertEqual(result.getvalue(), (HERE / 'summary.txt').read_text())
