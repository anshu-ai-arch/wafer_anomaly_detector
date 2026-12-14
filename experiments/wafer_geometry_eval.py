"""Compare a raw-grid geometry head on the existing lot-disjoint WM-811K split."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from specagent.data.wm811k import CLASSES, load_split
from specagent.wafer_geometry import wafer_features


def evaluate(df):
    ref = df[df.split == "ref"]
    calib = df[df.split == "calib"]
    test = df[df.split == "test"]
    lots = [set(split.lot) for split in (ref, calib, test)]
    if any(lots[i] & lots[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("wafer lots overlap")
    if len(test) != 1614:
        raise ValueError(f"expected 1614 held-out wafers, found {len(test)}")
    x_calib = np.stack(calib.features)
    x_test = np.stack(test.features)
    results = {}
    for shots in (5, 50, None):
        train = (ref.groupby("label").sample(n=shots, random_state=0)
                 if shots else ref)
        x_train = np.stack(train.features)
        candidates = []
        for leaf_size in (1, 3, 6):
            model = ExtraTreesClassifier(n_estimators=300, min_samples_leaf=leaf_size,
                                         n_jobs=2, random_state=0, class_weight="balanced")
            model.fit(x_train, train.label)
            score = f1_score(calib.label, model.predict(x_calib), average="macro")
            candidates.append((score, leaf_size, model))
        score, leaf_size, model = max(candidates, key=lambda candidate: candidate[0])
        predictions = model.predict(x_test)
        results[str(shots or "all")] = {
            "training_counts": train.label.value_counts().to_dict(),
            "calibration_macro_f1": score,
            "leaf_size": leaf_size,
            "test_accuracy": accuracy_score(test.label, predictions),
            "test_report": classification_report(test.label, predictions, labels=CLASSES,
                                                 output_dict=True, zero_division=0),
            "classes": CLASSES,
            "test_confusion": confusion_matrix(test.label, predictions, labels=CLASSES).tolist(),
            "predictions": dict(zip(test.row.astype(str), predictions)),
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("wafer_geometry.json"))
    args = parser.parse_args()
    df = load_split()
    df = df.loc[df.split != "unused"].copy()
    df["features"] = df.waferMap.map(wafer_features)
    report = evaluate(df)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
