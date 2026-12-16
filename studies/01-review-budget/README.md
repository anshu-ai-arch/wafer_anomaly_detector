# Which 100 wafer maps should an engineer inspect first?

**With 100 review slots, ranking by the smallest gap between the top two class scores put 50–51 wrong predictions in the queue. Ranking by the lowest top score put 44–45 there.** At 400 slots the small advantage went the other way.

This is a retrospective replay on 1,614 WM-811K test maps. I froze the geometry + ridge model's predictions and changed only the queue order. The model made 157 label errors. Even the better 100-slot queue left at least 106 of them outside review.

## Results

Each entry is the expected number of wrong predictions in the queue, averaging uniformly over ties at the cutoff. Higher is better for this metric.

| Review slots | Random | Lowest top score | Smallest top-two gap |
|---:|---:|---:|---:|
| 50 | 4.86 | 20.60 | **21.00** |
| 100 | 9.73 | 44.50 | **50.29** |
| 200 | 19.45 | 78.00 | **83.00** |
| 400 | 38.91 | **119.60** | 118.75 |
| 676 | 65.76 | 148.00 | **151.00** |

The two rankings disagree when uncertainty is spread across classes. For example, scores of 0.45, 0.44, 0.11 indicate a close contest. Scores of 0.40, 0.31, 0.29 have a lower top score but a larger gap. The gap rule reviews the first case first.

## Reproduce the table

From the repository root, with Python 3.9+ and no third-party packages:

```sh
cd studies/01-review-budget
python3 audit.py
python3 -m unittest -v
```

[Aggregate score bins](bins.csv) contain the number of maps and errors per distinct score for each ranking. Each map contributes once per ranking. No images, IDs, model weights or raw labels are needed. [Full results](results.csv) include best and worst tie orderings and errors left outside the queue. Those ranges are **not confidence intervals**.

For a cutoff group with n maps, e errors and k slots left, the expected contribution is k × e / n. The random baseline treats all cases as one group. Scores are rounded to ten decimal places to collapse floating-point noise. Labels are used only to count errors after defining the ranking.

## Provenance and limits

To rebuild the aggregates from local outputs of [ridge evaluation](../../experiments/wafer_ridge_strict_eval.py) and [scratch evaluation](../../experiments/wafer_scratch_ridge_eval.py), run the following from this directory:

```sh
python3 audit.py ../../results > rebuilt.csv
diff -u bins.csv rebuilt.csv
```

The raw evaluation outputs are excluded from the repository. The join checks unique case IDs, matching predicted classes and complete coverage. This study reproduces the queue analysis from aggregate counts. Training the model requires separate access to WM-811K.

These are historical, repeatedly studied data. Reviewing a wrong prediction does not guarantee a human corrects it. The simulation prices all errors and review slots equally, ignores class-specific routing requirements and does not change the deployed defaults. The next test is to fix the budget and ranking before looking at new lots, then measure missed defects by class and actual review time.
