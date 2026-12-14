"""Compare Loc-aware wafer features and per-predicted-class review gates."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from experiments.wafer_fusion_eval import calibrate_review, choose_weight, fit_model, qwen_scores, summarize
from specagent.data.wm811k import CLASSES, load_split
from specagent.orchestrator import Orchestrator
from specagent.wafer_geometry import WaferCandidate, wafer_features


class CachedWaferCandidate(WaferCandidate):
    """Batch the tree inference while exercising the standard candidate and route code."""

    def __init__(self, geometry, threshold, qwen, weight, minimum_margins=None, **candidate_options):
        super().__init__(None, threshold, qwen_scores=lambda image, name: qwen[name],
                         qwen_weight=weight, minimum_margins=minimum_margins, **candidate_options)
        self.geometry = geometry

    def geometry_scores(self, wafer_map, filename):
        return self.geometry[filename]


def route(split, geometry, threshold, qwen, weight, cards, *, minimum_margins=None, **candidate_options):
    candidate = CachedWaferCandidate(geometry, threshold, qwen, weight, minimum_margins, **candidate_options)
    agent = Orchestrator(None, cards, wafer_candidate=candidate)
    return [agent.label(None, str(row.row), measurement_input={
        "kind": "wafer_map", "map": row.waferMap,
    })["case_file"] for row in split.itertuples()]


def class_thresholds(cases, calib, target):
    truth = dict(zip(calib.row.astype(str), calib.label))
    groups = {label: [] for label in CLASSES}
    for case in cases:
        if case["route"] == "accepted_by_pipeline":
            label, = case["predicted_classes"]
            groups[label].append((case["confidence"], label == truth[case["image"]]))
    return {label: calibrate_review(
        np.array([confidence for confidence, _ in group]),
        np.array([correct for _, correct in group], dtype=bool), target, 15,
    ) for label, group in groups.items()}


def score(cases, split):
    result = summarize(cases, split)
    truth = dict(zip(split.row.astype(str), split.label))
    expected = [truth[case["image"]] for case in cases]
    predicted = [case["predicted_classes"][0] for case in cases]
    result["class_report"] = classification_report(expected, predicted, labels=CLASSES,
                                                    output_dict=True, zero_division=0)
    result["confusion"] = confusion_matrix(expected, predicted, labels=CLASSES).tolist()
    result["accepted_by_predicted_class"] = {
        label: {"accepted": len(group),
                "correct": sum(truth[c["image"]] == label for c in group)}
        for label in CLASSES
        for group in [[c for c in cases if c["route"] == "accepted_by_pipeline"
                       and c["predicted_classes"] == [label]]]
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args()
    predictions = args.predictions
    if predictions is None:
        matches = list(Path("/kaggle/input").rglob("predictions.csv"))
        if len(matches) != 1:
            raise ValueError("attach exactly one Qwen predictions.csv")
        predictions = matches[0]
    cards_path = Path(__file__).resolve().parents[1] / "definitions/wm811k/cards.json"
    cards = json.loads(cards_path.read_text())["cards"]
    data = load_split()
    ref, calib, test = (data[data.split == name].copy() for name in ("ref", "calib", "test"))
    lots = [set(split.lot) for split in (ref, calib, test)]
    if len(calib) != 825 or len(test) != 1614 or sum(map(len, lots)) != len(set.union(*lots)):
        raise ValueError("unexpected split size or lot overlap")
    qwen = qwen_scores(predictions, pd.concat([calib, test]))
    target = 0.95
    report = {"classes": CLASSES, "calibration_target": target, "min_class_calibration_accepts": 15,
              "arms": {}}
    with Path("wafer_loc_cases.jsonl").open("w") as output:
        for variant, enhanced in (("baseline", False), ("loc_features", True)):
            for split in (ref, calib, test):
                split["features"] = split.waferMap.map(lambda wafer: wafer_features(wafer, local_clusters=enhanced))
            model = fit_model(ref, calib)
            geometry = {
                str(index): dict(zip(model.classes_, probs))
                for split in (calib, test)
                for index, probs in zip(split.row, model.predict_proba(np.stack(split.features)))
            }
            weight = choose_weight([geometry[str(i)] for i in calib.row],
                                   [qwen[str(i)] for i in calib.row], calib.label)
            candidates = route(calib, geometry, 0.0, qwen, weight, cards)
            eligible = [row for row in candidates if row["route"] == "accepted_by_pipeline"]
            truth = dict(zip(calib.row.astype(str), calib.label))
            global_threshold = calibrate_review(
                np.array([row["confidence"] for row in eligible]),
                np.array([row["predicted_classes"] == [truth[row["image"]]] for row in eligible]),
                target, 30,
            )
            per_class = class_thresholds(candidates, calib, target)
            for gate, threshold in (("global", global_threshold), ("classwise", per_class)):
                arm = f"{variant}_{gate}"
                results = {"threshold": threshold, "qwen_weight": weight}
                for split in (calib, test):
                    name = split.split.iloc[0]
                    cases = route(split, geometry, threshold, qwen, weight, cards)
                    results[name] = score(cases, split)
                    for case in cases:
                        output.write(json.dumps({"arm": arm, "split": name, **case}) + "\n")
                report["arms"][arm] = results
                print(arm, results["test"]["candidate_accuracy"],
                      results["test"]["accepted_accuracy"], results["test"]["review_coverage"], flush=True)
    Path("wafer_loc_eval.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
