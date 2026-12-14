"""Tune a stricter Loc gate on new calibration lots and evaluate a separate holdout."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.wafer_fresh_lots import fresh_sample, geometry_scores
from experiments.wafer_fusion_eval import fit_model
from experiments.wafer_loc_eval import class_thresholds, route, score
from specagent.data.wm811k import load_split
from specagent.wafer_geometry import wafer_features

SEED = 2917


def sampled_lots(data):
    previous, seen = fresh_sample(data)
    excluded = seen | set(previous.lot)
    pool = data[~data.lot.isin(excluded)]
    lot_partition = {
        lot: int(hashlib.sha256(f"{SEED}:{lot}".encode()).hexdigest()[:8], 16) % 100
        for lot in pool.lot.unique()
    }
    tune_mask = pool.lot.map(lot_partition) < 60
    def cap(frame, limit):
        return pd.concat([group.sample(n=min(limit, len(group)), random_state=SEED)
                          for _, group in frame.groupby("label")]).sort_values("row")
    return cap(pool[tune_mask], 700), cap(pool[~tune_mask], 300), excluded


def lower_bound(correct, total):
    """One-sided Wilson screening bound on calibration case precision."""
    z = 1.6448536269514722
    precision = correct / total
    return ((precision + z*z/(2*total)
             - z*math.sqrt((precision*(1-precision) + z*z/(4*total))/total))
            / (1 + z*z/total))


def loc_threshold(cases, tune, minimum):
    if minimum is None:
        return None
    truth = dict(zip(tune.row.astype(str), tune.label))
    pairs = [(case["confidence"], truth[case["image"]] == "Loc") for case in cases
             if case["predicted_classes"] == ["Loc"] and case["route"] == "accepted_by_pipeline"
             and case["confidence"] >= minimum]
    for threshold in sorted({confidence for confidence, _ in pairs}):
        labels = [correct for confidence, correct in pairs if confidence >= threshold]
        if len(labels) >= 50 and lower_bound(sum(labels), len(labels)) >= .95:
            return threshold
    return None


def main():
    cards_path = Path(__file__).resolve().parents[1] / "definitions/wm811k/cards.json"
    cards = json.loads(cards_path.read_text())["cards"]
    data = load_split()
    ref, original_calib = (data[data.split == name].copy() for name in ("ref", "calib"))
    tune, holdout, excluded = sampled_lots(data)
    assert not (set(tune.lot) & set(holdout.lot))
    assert not ((set(tune.lot) | set(holdout.lot)) & excluded)
    for split in (ref, original_calib):
        split["features"] = split.waferMap.map(lambda wafer: wafer_features(wafer, local_clusters=True))
    model = fit_model(ref, original_calib)
    original = route(original_calib, geometry_scores(model, original_calib), 0.0, {}, 0.0, cards)
    old = class_thresholds(original, original_calib, .95)
    strict = class_thresholds(original, original_calib, .99)
    old.update({name: strict[name] for name in ("Loc", "none")})
    tune_scores = geometry_scores(model, tune)
    tuning_cases = route(tune, tune_scores, 0.0, {}, 0.0, cards)
    updated = {**old, "Loc": loc_threshold(tuning_cases, tune, old["Loc"])}
    print(f"Frozen Loc thresholds before holdout inference: {old['Loc']} -> {updated['Loc']}", flush=True)
    holdout_scores = geometry_scores(model, holdout)
    results = {"excluded_lots": len(excluded), "calibration_lots": tune.lot.nunique(),
               "holdout_lots": holdout.lot.nunique(),
               "holdout_class_counts": holdout.label.value_counts().to_dict(), "arms": {}}
    with Path("wafer_loc_confirm_cases.jsonl").open("w") as output:
        for name, gate in (("previous", old), ("updated", updated)):
            arm = {"thresholds": gate}
            for split, frame, scores in (("calib", tune, tune_scores), ("holdout", holdout, holdout_scores)):
                cases = route(frame, scores, gate, {}, 0.0, cards)
                arm[split] = score(cases, frame)
                for case in cases:
                    output.write(json.dumps({"arm": name, "split": split, **case}) + "\n")
            results["arms"][name] = arm
            print(name, arm["holdout"]["accepted_accuracy"], arm["holdout"]["reviewed"],
                  arm["holdout"]["accepted_by_predicted_class"]["Loc"], flush=True)
    pd.concat([tune.assign(split="calib"), holdout.assign(split="holdout")])[
        ["row", "lot", "label", "split"]
    ].to_csv("wafer_loc_confirm_manifest.csv", index=False)
    Path("wafer_loc_confirm_eval.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
