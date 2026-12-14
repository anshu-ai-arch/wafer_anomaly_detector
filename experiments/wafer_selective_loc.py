"""Train a selective CPU Loc verifier on reference lots and audit its recoveries."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from experiments.wafer_fusion_eval import calibrate_review
from experiments.wafer_loc_eval import route, score
from specagent.data.wm811k import load_split
from specagent.wafer_geometry import wafer_features


def attached(filename):
    path, = Path("/kaggle/input").rglob(filename)
    return path


def features(frame):
    return np.stack(frame.waferMap.map(lambda wafer: wafer_features(wafer, local_clusters=True)))


def recoveries(previous, updated, frame):
    truth = dict(zip(frame.row.astype(str), frame.label))
    recovered = [new["image"] for old, new in zip(previous, updated, strict=True)
                 if old["route"] == "review" and new["route"] == "accepted_by_pipeline"]
    correct = sum(truth[index] == "Loc" for index in recovered)
    return {"total": len(recovered), "correct": correct, "wrong": len(recovered) - correct}


def main():
    cards_path = Path(__file__).resolve().parents[1] / "definitions/wm811k/cards.json"
    cards = json.loads(cards_path.read_text())["cards"]
    manifest = pd.read_csv(attached("wafer_nine_gates_manifest.csv"))
    policy = json.loads(attached("wafer_loc_stress_eval.json").read_text())
    data = load_split()
    ref = data[data.split == "ref"]
    if set(ref.lot) & set(manifest.lot) or sum(manifest.groupby("cohort").lot.nunique()) != manifest.lot.nunique():
        raise ValueError("verifier lots must be disjoint")
    evaluation = manifest.merge(data[["row", "lot", "label", "waferMap"]], on=["row", "lot", "label"], validate="one_to_one")
    baseline = {}
    geometry = {}
    for line in attached("wafer_loc_stress_cases.jsonl").open():
        case = json.loads(line)
        index = case["image"]
        baseline[index] = case
        geometry[index] = case["wafer_classifier"]["geometry_scores"]
    if set(geometry) != set(manifest.row.astype(str)) or len(evaluation) != len(manifest):
        raise ValueError("wafer evidence does not match the evaluation manifest")

    margin = {"Loc": policy["loc_minimum_margin"]}
    thresholds = policy["thresholds"]
    model = HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=15,
                                            learning_rate=.08, random_state=0)
    eligible = {int(index) for index, case in baseline.items()
                if case["predicted_classes"] == ["Loc"] and case["route"] == "review"}
    tuning = evaluation[evaluation.cohort.isin(["calib", "loc_calib"]) & evaluation.row.isin(eligible)]
    with threadpool_limits(limits=2):
        model.fit(features(ref), ref.label == "Loc")
        calibration_scores = model.predict_proba(features(tuning))[:, 1]
        cutoff = calibrate_review(calibration_scores, (tuning.label == "Loc").to_numpy(), .99, 15)
        print(f"Frozen verifier cutoff {cutoff}, calibration candidates {len(tuning)}", flush=True)
        verification_scores = {}
        if cutoff is not None:
            candidates = evaluation[evaluation.row.isin(eligible)]
            verification_scores = dict(zip(candidates.row.astype(str),
                                           model.predict_proba(features(candidates))[:, 1]))

    options = {} if cutoff is None else {
        "loc_verifier": lambda wafer, filename: verification_scores[filename],
        "loc_verifier_threshold": cutoff,
    }
    report = {"threshold": cutoff, "calibration_target": .99, "cohorts": {}}
    with Path("wafer_selective_loc_cases.jsonl").open("w") as out:
        for cohort, frame in evaluation.groupby("cohort"):
            previous = [baseline[str(index)] for index in frame.row]
            updated = route(frame, geometry, thresholds, {}, 0.0, cards,
                            minimum_margins=margin, **options)
            result = {"baseline": score(previous, frame), "updated": score(updated, frame),
                      "recoveries": recoveries(previous, updated, frame)}
            report["cohorts"][cohort] = result
            for case in updated:
                out.write(json.dumps({"cohort": cohort, **case}) + "\n")
            print(cohort, result["recoveries"], result["updated"]["accepted_accuracy"],
                  result["updated"]["accepted_by_predicted_class"]["Loc"], flush=True)
    Path("wafer_selective_loc_eval.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
