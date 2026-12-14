"""Calibrate high-precision gates for four wafer classes and audit on fixed lots."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.wafer_fresh_lots import geometry_scores
from experiments.wafer_fusion_eval import calibrate_review, fit_model
from experiments.wafer_loc_confirm import sampled_lots
from experiments.wafer_loc_eval import class_thresholds, route, score
from experiments.wafer_nine_class_audit import POLICY, fresh_sample, remaining_pool, review_by_truth
from specagent.data.wm811k import load_split
from specagent.wafer_geometry import wafer_features

REOPENED = ("Donut", "Near-full", "Random")


def loc_gate(cases, calibration, *, target=.995, max_margin=.5):
    truth = dict(zip(calibration.row.astype(str), calibration.label))
    samples = [(case["confidence"],
                case["confidence"] - max(value for label, value in
                                         case["wafer_classifier"]["candidate_scores"].items()
                                         if label != "Loc"),
                truth[case["image"]] == "Loc")
               for case in cases if case["predicted_classes"] == ["Loc"]
               and case["route"] == "accepted_by_pipeline"
               and case["confidence"] >= POLICY["Loc"]]
    candidates = []
    for margin in (np.arange(round(max_margin * 100) + 1) / 100).tolist():
        subset = [(conf, correct) for conf, gap, correct in samples if gap >= margin]
        confidence = np.array([conf for conf, _ in subset])
        correct = np.array([correct for _, correct in subset], dtype=bool)
        threshold = calibrate_review(confidence, correct, target, 50)
        if threshold is not None:
            accepted = confidence >= threshold
            candidates.append((int(accepted.sum()), float(correct[accepted].mean()), threshold, margin))
    if not candidates:
        return None, 0.0
    _, _, threshold, margin = max(candidates, key=lambda item: (item[0], item[1]))
    return threshold, margin


def main():
    cards_path = Path(__file__).resolve().parents[1] / "definitions/wm811k/cards.json"
    cards = json.loads(cards_path.read_text())["cards"]
    data = load_split()
    ref, calibration, test = (data[data.split == split].copy() for split in ("ref", "calib", "test"))
    loc_calib, _, _ = sampled_lots(data)
    stress = fresh_sample(remaining_pool(data)[0])
    lots = [set(frame.lot) for frame in (ref, calibration, loc_calib, test, stress)]
    assert sum(map(len, lots)) == len(set.union(*lots))
    for frame in (ref, calibration):
        frame["features"] = frame.waferMap.map(lambda wafer: wafer_features(wafer, local_clusters=True))
    model = fit_model(ref, calibration)
    calib_geometry = geometry_scores(model, calibration)
    loc_geometry = geometry_scores(model, loc_calib)
    original_cases = route(calibration, calib_geometry, 0.0, {}, 0.0, cards)
    loc_cases = route(loc_calib, loc_geometry, 0.0, {}, 0.0, cards)
    reopened = class_thresholds(original_cases, calibration, .98)
    cutoff, margin = loc_gate(original_cases + loc_cases, pd.concat([calibration, loc_calib]))
    policy = {**POLICY, **{label: reopened[label] for label in REOPENED}, "Loc": cutoff}
    margins = {"Loc": margin}
    print(f"Frozen updated policy: {policy}, margins: {margins}", flush=True)
    cohorts = {"calib": (calibration, calib_geometry), "loc_calib": (loc_calib, loc_geometry),
               "historical": (test, geometry_scores(model, test)),
               "stress_replay": (stress, geometry_scores(model, stress))}
    report = {"arms": {}}
    with Path("wafer_nine_gates_cases.jsonl").open("w") as out:
        for name, thresholds, gaps in (("baseline", POLICY, {}), ("updated", policy, margins)):
            result = {"thresholds": thresholds, "minimum_margins": gaps, "cohorts": {}}
            for cohort, (frame, geometry) in cohorts.items():
                cases = route(frame, geometry, thresholds, {}, 0.0, cards, minimum_margins=gaps)
                metrics = score(cases, frame)
                metrics["review_by_truth"] = review_by_truth(cases, frame)
                result["cohorts"][cohort] = metrics
                for case in cases:
                    out.write(json.dumps({"arm": name, "cohort": cohort, **case}) + "\n")
                print(name, cohort, metrics["accepted_accuracy"], metrics["reviewed"],
                      metrics["accepted_by_predicted_class"]["Loc"], flush=True)
            report["arms"][name] = result
    pd.concat([frame.assign(cohort=cohort) for cohort, (frame, _) in cohorts.items()])[
        ["row", "lot", "label", "cohort"]
    ].to_csv("wafer_nine_gates_manifest.csv", index=False)
    Path("wafer_nine_gates_eval.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
