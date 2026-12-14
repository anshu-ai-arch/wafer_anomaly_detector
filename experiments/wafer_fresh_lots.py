"""Freeze stricter none/Loc confidence gates before evaluating unused WM-811K lots."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.wafer_fusion_eval import fit_model
from experiments.wafer_loc_eval import class_thresholds, route, score
from specagent.data.wm811k import load_split
from specagent.wafer_geometry import wafer_features

TARGET_CLASSES = ("none", "Loc")
SAMPLE_PER_CLASS = 300
SEED = 1313


def fresh_sample(data):
    seen_lots = set(data.loc[data.split != "unused", "lot"])
    pool = data.loc[~data.lot.isin(seen_lots)]
    batches = [
        group.sample(n=min(len(group), SAMPLE_PER_CLASS), random_state=SEED)
        for _, group in pool.groupby("label")
    ]
    return pd.concat(batches).sort_values("row"), seen_lots


def geometry_scores(model, split):
    features = np.stack(split.waferMap.map(lambda wafer: wafer_features(wafer, local_clusters=True)))
    return {str(index): dict(zip(model.classes_, probs))
            for index, probs in zip(split.row, model.predict_proba(features))}


def main():
    cards_path = Path(__file__).resolve().parents[1] / "definitions/wm811k/cards.json"
    cards = json.loads(cards_path.read_text())["cards"]
    data = load_split()
    ref, calib = (data[data.split == split].copy() for split in ("ref", "calib"))
    fresh, seen_lots = fresh_sample(data)
    assert len(calib) == 825 and len(ref) == 2465 and not set(fresh.lot) & seen_lots
    assert not set(calib.lot) & set(ref.lot)
    for split in (ref, calib):
        split["features"] = split.waferMap.map(lambda wafer: wafer_features(wafer, local_clusters=True))
    model = fit_model(ref, calib)
    calibration_scores = geometry_scores(model, calib)
    candidates = route(calib, calibration_scores, 0.0, {}, 0.0, cards)
    baseline = class_thresholds(candidates, calib, 0.95)
    strict = class_thresholds(candidates, calib, 0.99)
    targeted = {**baseline, **{name: strict[name] for name in TARGET_CLASSES}}
    gates = {"baseline": baseline, "targeted": targeted}
    report = {
        "calibration_precision_goals": {"default": 0.95, "stricter_none_loc": 0.99},
        "sample_cap_per_truth_class": SAMPLE_PER_CLASS, "sample_seed": SEED,
        "seen_lot_count": len(seen_lots), "fresh_lot_count": fresh.lot.nunique(),
        "fresh_class_counts": fresh.label.value_counts().to_dict(), "arms": {},
    }
    print(f"Frozen gates on {len(calib)} calibration maps: {gates}", flush=True)
    fresh_scores = geometry_scores(model, fresh)
    with Path("wafer_fresh_cases.jsonl").open("w") as output:
        for name, gate in gates.items():
            results = {"thresholds": gate}
            for split, pool, scores in (("calib", calib, calibration_scores), ("fresh", fresh, fresh_scores)):
                cases = route(pool, scores, gate, {}, 0.0, cards)
                results[split] = score(cases, pool)
                for case in cases:
                    output.write(json.dumps({"arm": name, "split": split, **case}) + "\n")
            report["arms"][name] = results
            metrics = results["fresh"]
            print(name, metrics["accepted_accuracy"], metrics["review_coverage"], flush=True)
    fresh[["row", "lot", "label"]].to_csv("wafer_fresh_manifest.csv", index=False)
    Path("wafer_fresh_eval.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
