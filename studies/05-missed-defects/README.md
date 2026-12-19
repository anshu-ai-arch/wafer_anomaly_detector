# Which errors stay outside wafer review?

At 200 review slots, ranking by the smallest top-two score gap left five fewer errors outside review than ranking by lowest confidence. Yet **14 defect maps predicted as clean remained outside the gap queue, versus 11 outside the confidence queue**.

I replayed the frozen geometry + ridge predictions from [Study 03](../03-queue-overlap) on 1,614 WM-811K maps. Both policies rank before using labels and leave 1,414 maps outside review. Neither cutoff splits a tie.

| Outside review | Lowest confidence | Smallest gap |
|---|---:|---:|
| Wrong defect pattern | 63 | 54 |
| Clean map predicted defective | 5 | 6 |
| Defect map predicted clean | 11 | 14 |
| Total errors | 79 | 74 |

Here clean means the dataset label `none`. A wrong pattern means the predicted and reference classes are different defect types.

## When does the ranking flip?

Give each missed defect weight w and every other error weight 1. The weighted sums outside review are 68 + 11w for confidence and 60 + 14w for gap. They tie at w = 8/3. Above that, confidence leaves less weighted error. At triple weight the difference is only one point (101 vs 102).

These weights are hypothetical. This retrospective sensitivity analysis reuses the same test split. It measures no factory costs, human corrections or production escapes. The threshold depends on this class mix and review budget.

## Reproduce

Run from this folder with Python 3.9+ and the sibling study present.

```sh
python3 audit.py | diff - summary.txt
```

This checks totals and false alarms against Study 03. To rebuild the new aggregate table from the original local evaluation outputs described in [Study 01](../01-review-budget), run `python3 audit.py ../../results | diff - counts.csv`. The public replay uses aggregate counts only.
