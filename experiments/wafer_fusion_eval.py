"""Replay Qwen V2 scores and evaluate the orchestrated wafer path on Kaggle CPU."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score

from experiments.part8_score_cases import score_cases
from specagent.data.wm811k import CLASSES, load_split
from specagent.orchestrator import Orchestrator
from specagent.wafer_geometry import WaferCandidate, fuse_wafer_scores, wafer_features


def qwen_scores(path, df):
    rows = pd.read_csv(path).query("arm == 'V2'").set_index("id")
    expected = df.set_index("row")[["split", "label"]]
    if (not rows.index.is_unique or set(rows.index) != set(expected.index)
            or not rows.loc[expected.index, ["split", "label"]].equals(expected)):
        raise ValueError("saved Qwen cases do not match calibration and test manifests")
    scores = {str(index): json.loads(value) for index, value in rows.probs.items()}
    if any(set(probs) != set(CLASSES) for probs in scores.values()):
        raise ValueError("Qwen V2 scores must cover all wafer classes")
    return scores


def fit_model(train, calib):
    x_train = np.stack(train.features)
    x_calib = np.stack(calib.features)
    candidates = []
    for leaf in (1, 3, 6):
        model = ExtraTreesClassifier(n_estimators=300, min_samples_leaf=leaf, n_jobs=2,
                                     random_state=0, class_weight="balanced")
        model.fit(x_train, train.label)
        candidates.append((f1_score(calib.label, model.predict(x_calib), average="macro"), model))
    return max(candidates, key=lambda item: item[0])[1]


def choose_weight(geometry, qwen, truth):
    def score(weight):
        mixed = [fuse_wafer_scores(g, q, weight) for g, q in zip(geometry, qwen)]
        predicted = [max(probs, key=probs.get) for probs in mixed]
        return f1_score(truth, predicted, average="macro")

    return max(np.linspace(0, 1, 21).tolist(), key=score)


def calibrate_review(confidence, correct, target, min_accepts):
    for threshold in np.unique(confidence):
        accepted = confidence >= threshold
        if accepted.sum() >= min_accepts and correct[accepted].mean() >= target:
            return float(threshold)
    return None


def run_cases(model, threshold, weight, scores, cards, split):
    candidate = WaferCandidate(model, threshold, qwen_weight=weight,
                               qwen_scores=lambda image, filename: scores[filename])
    orchestrator = Orchestrator(None, cards, wafer_candidate=candidate)
    return [orchestrator.label(None, str(row.row),
                               measurement_input={"kind": "wafer_map", "map": row.waferMap})["case_file"]
            for row in split.itertuples()]


def summarize(cases, split):
    truth = {str(row.row): [row.label] for row in split.itertuples()}
    metrics = score_cases(cases, truth)
    labels = [case["predicted_classes"][0] for case in cases]
    expected = [truth[case["image"]][0] for case in cases]
    metrics["candidate_correct"] = sum(a == b for a, b in zip(labels, expected))
    metrics["candidate_accuracy"] = metrics["candidate_correct"] / len(cases)
    metrics["macro_f1"] = f1_score(expected, labels, average="macro")
    metrics["review_coverage"] = metrics["reviewed"] / len(cases)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args()
    predictions = args.predictions
    if predictions is None:
        matches = list(Path("/kaggle/input").rglob("predictions.csv"))
        if len(matches) != 1:
            raise ValueError(f"expected one attached Qwen predictions.csv, found {len(matches)}")
        predictions = matches[0]
    cards_path = Path(__file__).resolve().parents[1] / "definitions" / "wm811k" / "cards.json"
    cards = json.loads(cards_path.read_text())["cards"]
    df = load_split().query("split != 'unused'").copy()
    ref, calib, test = (df[df.split == split].copy() for split in ("ref", "calib", "test"))
    lots = [set(split.lot) for split in (ref, calib, test)]
    if len(calib) != 825 or len(test) != 1614 or sum(map(len, lots)) != len(set.union(*lots)):
        raise ValueError("unexpected split size or lot leakage")
    scores = qwen_scores(predictions, pd.concat([calib, test]))
    for split in (ref, calib):
        split["features"] = split.waferMap.map(wafer_features)
    target, min_accepts = .95, 30
    report = {"target_accepted_accuracy": target, "min_calibration_accepts": min_accepts, "arms": {}}
    with Path("wafer_fusion_cases.jsonl").open("w") as out:
        for name, train in (("5_per_class", ref.groupby("label").sample(n=5, random_state=0)),
                            ("all_references", ref)):
            model = fit_model(train, calib)
            geometry = [dict(zip(model.classes_, probs))
                        for probs in model.predict_proba(np.stack(calib.features))]
            weight = choose_weight(geometry, [scores[str(index)] for index in calib.row], calib.label)
            for arm, qwen_weight in (("geometry", 0.0), ("fusion", weight)):
                calibration = run_cases(model, 0.0, qwen_weight, scores, cards, calib)
                eligible = [case for case in calibration if case["route"] == "accepted_by_pipeline"]
                labels = dict(zip(calib.row.astype(str), calib.label))
                confidence = np.array([case["confidence"] for case in eligible], dtype=float)
                correct = np.array([case["predicted_classes"] == [labels[case["image"]]]
                                    for case in eligible], dtype=bool)
                threshold = calibrate_review(confidence, correct, target, min_accepts)
                calib_cases = run_cases(model, threshold, qwen_weight, scores, cards, calib)
                test_cases = run_cases(model, threshold, qwen_weight, scores, cards, test)
                key = f"{name}_{arm}"
                report["arms"][key] = {"qwen_weight": qwen_weight, "threshold": threshold,
                                       "references": len(train), "calibration": summarize(calib_cases, calib),
                                       "test": summarize(test_cases, test)}
                for split, cases in (("calib", calib_cases), ("test", test_cases)):
                    for case in cases:
                        out.write(json.dumps({"arm": key, "split": split, **case}) + "\n")
    Path("wafer_fusion_eval.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
