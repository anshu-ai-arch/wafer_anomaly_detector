"""Audit the frozen wafer policy on remaining fresh lots and the original nine-class split."""
import json
from pathlib import Path

import pandas as pd

from experiments.wafer_coverage_eval import remaining_holdout
from experiments.wafer_fresh_lots import geometry_scores
from experiments.wafer_fusion_eval import fit_model
from experiments.wafer_loc_confirm import sampled_lots
from experiments.wafer_loc_eval import route, score
from specagent.data.wm811k import CLASSES, load_split
from specagent.wafer_geometry import wafer_features

# Frozen optimized_96 thresholds from the previous coverage evaluation.
POLICY = {
    "Center": 0.5066666666666667, "Donut": None, "Edge-Loc": 0.5333333333333333,
    "Edge-Ring": 0.27, "Loc": 0.54, "Near-full": None, "Random": None,
    "Scratch": 0.6233333333333333, "none": 0.4166666666666667,
}


def remaining_pool(data):
    calibration, previous_test, excluded = sampled_lots(data)
    previous_holdout, seen = remaining_holdout(data, calibration, previous_test, excluded)
    seen |= set(previous_holdout.lot)
    return data[~data.lot.isin(seen)], seen


def fresh_sample(pool):
    return pd.concat([group.sample(n=min(300, len(group)), random_state=9247)
                      for _, group in pool.groupby("label")]).sort_values("row")


def review_by_truth(cases, split):
    truth = dict(zip(split.row.astype(str), split.label))
    counts = {name: {"total": 0, "reviewed": 0} for name in CLASSES}
    for case in cases:
        row = counts[truth[case["image"]]]
        row["total"] += 1
        row["reviewed"] += case["route"] == "review"
    return counts


def main():
    path = Path(__file__).resolve().parents[1] / "definitions/wm811k/cards.json"
    cards = json.loads(path.read_text())["cards"]
    data = load_split()
    pool, seen = remaining_pool(data)
    fresh = fresh_sample(pool)
    ref, calibration, historical = (data[data.split == split].copy()
                                    for split in ("ref", "calib", "test"))
    assert not set(fresh.lot) & seen and set(historical.label) == set(CLASSES)
    for split in (ref, calibration):
        split["features"] = split.waferMap.map(lambda wafer: wafer_features(wafer, local_clusters=True))
    model = fit_model(ref, calibration)
    report = {
        "policy": POLICY, "excluded_lots": len(seen),
        "fresh_pool": {name: {"maps": int((pool.label == name).sum()),
                              "lots": int(pool.loc[pool.label == name, "lot"].nunique())}
                       for name in CLASSES}, "cohorts": {},
    }
    with Path("wafer_nine_class_cases.jsonl").open("w") as out:
        for name, split in (("fresh", fresh), ("historical", historical)):
            cases = route(split, geometry_scores(model, split), POLICY, {}, 0.0, cards)
            result = score(cases, split)
            result["lots"] = split.lot.nunique()
            result["review_by_truth"] = review_by_truth(cases, split)
            report["cohorts"][name] = result
            for case in cases:
                out.write(json.dumps({"cohort": name, **case}) + "\n")
            print(name, result["accepted_accuracy"], result["reviewed"], flush=True)
    pd.concat([fresh.assign(cohort="fresh"), historical.assign(cohort="historical")])[
        ["row", "lot", "label", "cohort"]
    ].to_csv("wafer_nine_class_manifest.csv", index=False)
    Path("wafer_nine_class_eval.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
