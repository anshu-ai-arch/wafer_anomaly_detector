import contextlib
import io
import unittest
from fractions import Fraction
from audit import HERE, queue, run


class ReviewTests(unittest.TestCase):
    def test_cutoff_tie(self):
        self.assertEqual(queue([(2, 1), (3, 2)], 4), (2, Fraction(7, 3), 3))

    def test_boundaries(self):
        self.assertEqual(queue([(5, 2)], 0), (0, 0, 0))
        self.assertEqual(queue([(5, 2)], 5), (2, 2, 2))
        for k in [-1, 6]:
            with self.assertRaises(ValueError):
                queue([(5, 2)], k)

    def test_published_table(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            run()
        self.assertEqual(out.getvalue(), (HERE / 'results.csv').read_text())
