# Should reviewers inspect maps the model calls clean?

Reserving 50 of 200 reviews for predicted-clean maps brought eight more missed defects into review. The tradeoff was five to nine additional errors outside review among maps predicted defective.

| Outside review | Global ranking | 50 clean + 150 defect predictions |
|---|---:|---:|
| Defect labeled clean | 14 | 6 |
| Other errors | 60 | 65–69 |
| All errors | 74 | 71–75 |

I reused the frozen geometry + ridge predictions on 1,614 historical WM-811K maps from [Study 05](../05-missed-defects). The baseline selects the 200 smallest gaps between the top two scores. The alternative applies the same rule separately to 216 predictions of class `none` and 1,398 other predictions. Reference labels enter only for scoring. The quarter-budget allocation is an exploratory choice on a familiar split.

The predicted-clean cutoff has no tie. The other cutoff splits a tie, so total errors outside review could rise by one or fall by three. Uniform tie breaking gives an expected 73.22 errors outside review. The range covers tie orders only. No human corrections or factory outcomes were measured.

## Reproduce

With Python 3.9+ in this folder run `python3 replay.py | diff - results.txt`. The script checks the new aggregate counts against every gap bin in [Study 01](../01-review-budget). At a tied cutoff with k places for n maps containing e errors, the expected number selected is k × e / n.

To rebuild the aggregate file with the same local evaluation outputs as Study 01, run `python3 replay.py ../../results | diff - bins.csv`. Raw maps and individual predictions are excluded.
