"""Cross-validate a gated binary Scratch verifier without changing the nine-class model."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from threadpoolctl import threadpool_limits

from specagent.data.wm811k import load_split
from specagent.wafer_geometry import wafer_features
from specagent.wafer_scratch import scratch_ridge_features


def _features(frame):
    base = np.stack([wafer_features(w, local_clusters=True) for w in frame.waferMap])
    ridge = np.stack([scratch_ridge_features(w) for w in frame.waferMap])
    hysteresis = np.stack([scratch_ridge_features(w, hysteresis=True, low_ratio=.70)
                           for w in frame.waferMap])
    return np.hstack((base, ridge, hysteresis[:, 6:]))


def _ring_score(wafer):
    wm = np.asarray(wafer)
    active, fail = wm > 0, wm == 2
    points = np.argwhere(active)
    center = points.mean(axis=0)
    radius = np.linalg.norm(np.indices(wm.shape).transpose(1, 2, 0) - center, axis=2)
    edges = np.quantile(radius[active], (.25, .5, .75))
    density = [fail[active & (radius <= edges[0])].mean(),
               fail[active & (radius >= edges[2])].mean()]
    return float(density[1] - density[0])


def _fit_main(x, y):
    model = ExtraTreesClassifier(n_estimators=150, min_samples_leaf=3,
                                 class_weight="balanced", random_state=0, n_jobs=2)
    model.fit(x, y)
    return model


def _metrics(pred, truth, scratch, score, threshold, ring):
    guarded = ring > .12
    selected = ((pred == "Scratch") |
                ((score >= threshold) & np.isin(pred, ["Loc", "Edge-Loc", "Random", "none"]) & ~guarded))
    accepted = pred.astype(object).copy()
    accepted[selected] = "Scratch"
    classes = np.unique(truth)
    return {
        "overall_accuracy": float(accuracy_score(truth, accepted)),
        "macro_f1": float(f1_score(truth, accepted, average="macro")),
        "scratch_recall": float(np.mean(accepted[scratch] == "Scratch")),
        "false_scratch": int(np.count_nonzero((accepted == "Scratch") & ~scratch)),
        "overrides": int(np.count_nonzero(selected & (pred != "Scratch"))),
        "donut_as_scratch": int(np.count_nonzero((truth == "Donut") & (accepted == "Scratch"))),
        "per_class": {name: {"correct": int(np.count_nonzero((truth == name) & (accepted == name))),
                              "total": int(np.count_nonzero(truth == name))}
                      for name in classes},
        "threshold": float(threshold),
    }


def main():
    data = load_split().query("split != 'unused'").reset_index(drop=True)
    labels = data.label.to_numpy()
    scratch = labels == "Scratch"
    x = _features(data)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=17)
    fold_results = []
    with threadpool_limits(limits=2):
        for fold, (train_test, test_idx) in enumerate(folds.split(x, labels)):
            fit_idx, calib_idx = train_test_split(
                train_test, test_size=.20, random_state=fold, stratify=labels[train_test])
            main_model = _fit_main(x[fit_idx, :x.shape[1] - 5], labels[fit_idx])
            binary = ExtraTreesClassifier(n_estimators=150, min_samples_leaf=3,
                                          class_weight="balanced", random_state=fold, n_jobs=2)
            binary.fit(x[fit_idx], scratch[fit_idx],
                       sample_weight=np.where(scratch[fit_idx], 1.0,
                                              np.where(np.isin(labels[fit_idx],
                                                               ["Loc", "Edge-Loc", "Random", "none"]), 2.5, .5)))
            calib_prob = binary.predict_proba(x[calib_idx])[:, 1]
            main_calib = main_model.predict(x[calib_idx, :x.shape[1] - 5])
            truth_calib = labels[calib_idx]
            ring_calib = np.array([_ring_score(data.iloc[index].waferMap) for index in calib_idx])
            candidates = np.unique(calib_prob)
            valid = []
            for threshold in candidates:
                metric = _metrics(main_calib, truth_calib, truth_calib == "Scratch",
                                  calib_prob, threshold, ring_calib)
                if metric["false_scratch"] <= 36:
                    valid.append((metric["overrides"], threshold, metric))
            threshold = max(valid, default=(0, float(np.nextafter(calib_prob.max(), np.inf)), {}),
                            key=lambda row: row[0])[1]
            test_prob = binary.predict_proba(x[test_idx])[:, 1]
            test_main = main_model.predict(x[test_idx, :x.shape[1] - 5])
            ring_test = np.array([_ring_score(data.iloc[index].waferMap) for index in test_idx])
            fold_results.append(_metrics(test_main, labels[test_idx], scratch[test_idx],
                                         test_prob, threshold, ring_test) | {"fold": fold})
    report = {"folds": fold_results,
              "mean": {name: float(np.mean([row[name] for row in fold_results]))
                       for name in ("overall_accuracy", "macro_f1", "scratch_recall", "false_scratch", "overrides", "donut_as_scratch")}}
    Path("wafer_scratch_gated_cv.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
