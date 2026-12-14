"""Optimize wafer review cutoffs on calibration lots, then replay on untouched lots."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.wafer_fresh_lots import geometry_scores
from experiments.wafer_fusion_eval import fit_model
from experiments.wafer_loc_confirm import loc_threshold, sampled_lots
from experiments.wafer_loc_eval import class_thresholds, route, score
from specagent.data.wm811k import CLASSES, load_split
from specagent.wafer_geometry import wafer_features


def threshold_options(cases, truth, label):
    """Retain the highest accepted count for each number of calibration errors."""
    ranked = sorted(((case["confidence"], truth[case["image"]] != label) for case in cases
                     if case["predicted_classes"] == [label]
                     and case["route"] == "accepted_by_pipeline"), reverse=True)
    options = {0: (0, None)}
    errors = 0
    for index, (threshold, incorrect) in enumerate(ranked, start=1):
        errors += incorrect
        if index >= 15 and (index == len(ranked) or ranked[index][0] < threshold):
            options[errors] = (index, threshold)
    return options


def maximize_acceptance(cases, calibration, loc_cutoff, target):
    """Combine per-class cutoffs under a pooled calibration error budget."""
    truth = dict(zip(calibration.row.astype(str), calibration.label))
    loc = [case for case in cases if case["predicted_classes"] == ["Loc"]
           and case["route"] == "accepted_by_pipeline"
           and loc_cutoff is not None and case["confidence"] >= loc_cutoff]
    wrong_loc = sum(truth[case["image"]] != "Loc" for case in loc)
    states = {wrong_loc: (len(loc), {"Loc": loc_cutoff})}
    max_errors = math_error_budget(len(cases), target)
    for label in CLASSES:
        if label == "Loc":
            continue
        options = threshold_options(cases, truth, label)
        updated = {}
        for used_errors, (accepted, thresholds) in states.items():
            for errors, (count, threshold) in options.items():
                total_errors = used_errors + errors
                total_accepted = accepted + count
                if total_errors <= max_errors and total_accepted > updated.get(total_errors, (-1, {}))[0]:
                    updated[total_errors] = (total_accepted, {**thresholds, label: threshold})
        states = updated
    feasible = [(count, -errors, thresholds) for errors, (count, thresholds) in states.items()
                if count and (count - errors) / count >= target]
    if not feasible:
        raise ValueError("no cutoff set reaches the calibration precision target")
    return max(feasible, key=lambda item: item[:2])[2]


def math_error_budget(count, target):
    return count - int(np.ceil(count * target))


def remaining_holdout(data, calibration, previous_test, excluded):
    seen = excluded | set(calibration.lot) | set(previous_test.lot)
    pool = data[~data.lot.isin(seen)]
    final = pd.concat([group.sample(n=min(len(group), 300), random_state=7037)
                       for _, group in pool.groupby("label")]).sort_values("row")
    return final, seen


def main():
    cards_path = Path(__file__).resolve().parents[1] / "definitions/wm811k/cards.json"
    cards = json.loads(cards_path.read_text())["cards"]
    data = load_split()
    ref, original_calib = (data[data.split == name].copy() for name in ("ref", "calib"))
    calibration, previous_test, excluded = sampled_lots(data)
    holdout, seen = remaining_holdout(data, calibration, previous_test, excluded)
    assert not (set(holdout.lot) & seen)
    for split in (ref, original_calib):
        split["features"] = split.waferMap.map(lambda wafer: wafer_features(wafer, local_clusters=True))
    model = fit_model(ref, original_calib)
    original = route(original_calib, geometry_scores(model, original_calib), 0.0, {}, 0.0, cards)
    baseline = class_thresholds(original, original_calib, .95)
    strict = class_thresholds(original, original_calib, .99)
    baseline.update({label: strict[label] for label in ("none", "Loc")})
    calib_scores = geometry_scores(model, calibration)
    cases = route(calibration, calib_scores, 0.0, {}, 0.0, cards)
    baseline["Loc"] = loc_threshold(cases, calibration, baseline["Loc"])
    gates = {"baseline": baseline,
             "optimized_96": maximize_acceptance(cases, calibration, baseline["Loc"], .96),
             "optimized_97": maximize_acceptance(cases, calibration, baseline["Loc"], .97)}
    print(f"Frozen policies before holdout inference: {gates}", flush=True)
    final_scores = geometry_scores(model, holdout)
    report = {"excluded_lots": len(seen), "calibration_lots": calibration.lot.nunique(),
              "holdout_lots": holdout.lot.nunique(),
              "holdout_class_counts": holdout.label.value_counts().to_dict(), "arms": {}}
    with Path("wafer_coverage_cases.jsonl").open("w") as output:
        for name, thresholds in gates.items():
            result = {"thresholds": thresholds}
            for split, frame, scores in (("calib", calibration, calib_scores),
                                         ("holdout", holdout, final_scores)):
                routed = route(frame, scores, thresholds, {}, 0.0, cards)
                result[split] = score(routed, frame)
                for case in routed:
                    output.write(json.dumps({"arm": name, "split": split, **case}) + "\n")
            report["arms"][name] = result
            m = result["holdout"]
            print(name, m["accepted_accuracy"], m["reviewed"],
                  m["accepted_by_predicted_class"]["Loc"], flush=True)
    pd.concat([calibration.assign(split="calib"), holdout.assign(split="holdout")])[
        ["row", "lot", "label", "split"]
    ].to_csv("wafer_coverage_manifest.csv", index=False)
    Path("wafer_coverage_eval.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
