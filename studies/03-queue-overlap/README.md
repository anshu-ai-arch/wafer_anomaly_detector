# Which mistakes change hands when a wafer review queue changes?

On the same 1,614 historical WM-811K maps, switching from low confidence to a small top-two score gap put **five more errors** into a 200-slot queue. That net number hides two changes. The new queue picked up **15 errors** and left **10 previously queued errors** behind.

## Paired replay

I compared the two sets of maps selected by the frozen geometry + ridge model in [study 01](../01-review-budget). I used the 200-slot budget because it was the smallest published nonzero budget where neither method split a tie at its cutoff. This is a follow-up on known results. No model was retrained and no new lots were used.

| Membership | Maps | Wrong predictions |
|---|---:|---:|
| Both queues | 161 | 68 |
| Lowest confidence only | 39 | 10 |
| Smallest gap only | 39 | 15 |
| Neither | 1,375 | 64 |

Both queues select exactly 200 cases. Confidence ranks by ascending maximum class score. Gap ranks by ascending difference between the highest and second-highest scores. The queues include 78 and 83 of the 157 wrong predictions, respectively. Their union costs 239 reviews and covers 93 wrong predictions. Reviewing both queues still leaves 64 errors outside review.

**The type of mistake matters.** The gap queue includes 3 more errors on true Edge-Loc and 2 more on true Loc. It also includes 1 fewer on Edge-Ring and 1 fewer on the no-defect class. For true Loc alone, 29 of 59 wrong predictions are absent from both queues. See [the class table](counts.csv) and [all differences](summary.txt).

This measures selection, not corrections, yield, or real review time. Labels are used only after ranking. No class costs, severity or lot correlations are modeled. A five-error difference on this reused split does not establish a better production policy. A next test would compare the queues on unseen lots with review costs fixed by engineers in advance.

## Reproduce

From the repository root with Python 3.9+ and no external packages:

```sh
cd studies/03-queue-overlap
python3 audit.py
python3 -m unittest -v
```

The tests check the summary and independently reconstruct the two marginal totals from study 01's frozen [score bins](../01-review-budget/bins.csv). Those bins alone cannot recover which cases overlapped. The published class-by-membership counts are the input for replaying the paired comparison.

To rebuild the counts locally, supply the original outputs of [ridge evaluation](../../experiments/wafer_ridge_strict_eval.py) and [scratch evaluation](../../experiments/wafer_scratch_ridge_eval.py) in their respective results folders:

```sh
python3 audit.py ../../results > rebuilt.csv
diff -u counts.csv rebuilt.csv
```

The builder checks for unmatched IDs, mismatched predictions, and boundary ties after rounding scores to ten decimal places as in study 01. An independent local check used cutoffs of 137/300 for confidence and 43/300 for gap, inclusive. All 72 map and error counts agreed. No per-map records or model weights are included.
