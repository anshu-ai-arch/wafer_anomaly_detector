"""Calibration-only, review-only Loc verifier over frozen baseline cases.

The baseline checkpoint was not saved, so this experiment never refits it.
Checker training uses only calibration lots; test labels are read after the
out-of-fold review threshold is fixed.
"""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold

from specagent.data.wm811k import CLASSES, load_split
from specagent.wafer_geometry import wafer_features

PAIRS = ("Center", "Edge-Loc", "Donut", "Scratch", "none")
SEED = 19


def feature(case, wafer):
    scores = case["wafer_classifier"]["candidate_scores"]
    top = case["predicted_classes"][0]
    return np.r_[wafer_features(wafer, local_clusters=True),
                 [float(scores[c]) for c in CLASSES],
                 [float(scores["Loc"] - scores[top])],
                 [int(top == c) for c in PAIRS]]


def model():
    return RandomForestClassifier(n_estimators=240, max_depth=9,
                                  min_samples_leaf=3, class_weight="balanced_subsample",
                                  n_jobs=2, random_state=SEED)


def metrics(records, flags):
    accepted = np.array([r["route"] == "accepted_by_pipeline" for r in records])
    correct = np.array([r["predicted_classes"][0] == r["truth"] for r in records])
    remaining = accepted & ~flags
    return {"reviewed": int((~remaining).sum()), "review_fraction": float((~remaining).mean()),
            "accepted": int(remaining.sum()), "accepted_correct": int((remaining & correct).sum()),
            "accepted_accuracy": float((remaining & correct).sum() / max(remaining.sum(), 1)),
            "extra_review": int(flags.sum()),
            "loc_misses_caught": int((flags & np.array([r["truth"] == "Loc" for r in records]) & ~correct).sum()),
            "other_cases_flagged": int((flags & np.array([r["truth"] != "Loc" for r in records])).sum()),
            "correct_cases_flagged": int((flags & correct).sum())}


def main():
    paths = list(Path("/kaggle/input").rglob("wafer_loc_stress_cases.jsonl"))
    if len(paths) != 1:
        raise ValueError("attach exactly one frozen baseline case file")
    saved = {}
    for line in paths[0].open():
        case = json.loads(line)
        if case["cohort"] in ("calib", "historical"):
            key = (case["cohort"], case["image"])
            if key in saved:
                raise ValueError(f"duplicate case {key}")
            saved[key] = case
    data = load_split()
    frames = {"calib": data[data.split == "calib"], "historical": data[data.split == "test"]}
    records, vectors = {}, {}
    start = perf_counter()
    for cohort, frame in frames.items():
        records[cohort] = []
        vectors[cohort] = []
        for row in frame.itertuples():
            case = dict(saved[cohort, str(row.row)])
            case["truth"] = row.label
            case["lot"] = str(row.lot)
            records[cohort].append(case)
            vectors[cohort].append(feature(case, row.waferMap))
        vectors[cohort] = np.stack(vectors[cohort])
    feature_ms = (perf_counter() - start) * 1000 / sum(map(len, records.values()))
    if (len(records["calib"]), len(records["historical"])) != (825, 1614):
        raise ValueError("fixed split mismatch")

    train = records["calib"]
    x = vectors["calib"]
    y = np.array([r["truth"] == "Loc" for r in train])
    groups = np.array([r["lot"] for r in train])
    oof = np.full(len(train), np.nan)
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fit, valid in folds.split(x, y, groups):
        clf = model().fit(x[fit], y[fit])
        oof[valid] = clf.predict_proba(x[valid])[:, 1]
    if not np.isfinite(oof).all():
        raise ValueError("out-of-fold coverage incomplete")
    eligible = np.array([r["route"] == "accepted_by_pipeline" and
                         r["predicted_classes"][0] in PAIRS for r in train])
    options = np.unique(oof[eligible])
    viable = []
    for cutoff in options:
        flag = eligible & (oof >= cutoff)
        summary = metrics(train, flag)
        hits = summary["loc_misses_caught"]
        if (hits >= 3 and flag.sum() <= 0.05 * len(train)
                and hits / flag.sum() >= 0.20
                and summary["accepted_accuracy"] >= 0.95):
            viable.append((hits, -int(flag.sum()), float(cutoff)))
    cutoff = max(viable)[2] if viable else None
    calibration_flags = eligible & (oof >= cutoff) if cutoff is not None else np.zeros(len(train), bool)
    report = {"mode": "calibration-only fallback; frozen baseline; review only",
              "policy": "at least 3 Loc misses, >=20% flag precision, <=5% extra reviews, >=95% accepted accuracy",
              "cutoff": cutoff, "feature_ms_per_wafer": feature_ms,
              "calibration": {"before": metrics(train, np.zeros(len(train), bool)),
                              "after": metrics(train, calibration_flags),
                              "eligible": int(eligible.sum()),
                              "eligible_loc": int((eligible & y).sum())}}
    test = records["historical"]
    test_eligible = np.array([r["route"] == "accepted_by_pipeline" and
                              r["predicted_classes"][0] in PAIRS for r in test])
    start = perf_counter()
    clf = model().fit(x, y)
    scores = clf.predict_proba(vectors["historical"])[:, 1]
    report["checker_inference_ms_per_wafer"] = (perf_counter() - start) * 1000 / len(test)
    test_flags = test_eligible & (scores >= cutoff) if cutoff is not None else np.zeros(len(test), bool)
    report["historical_test"] = {"before": metrics(test, np.zeros(len(test), bool)),
                                 "after": metrics(test, test_flags),
                                 "eligible": int(test_eligible.sum()),
                                 "eligible_loc": int((test_eligible & np.array([r["truth"] == "Loc" for r in test])).sum())}
    report["historical_test"]["by_predicted_pair"] = {
        pair: {"flagged": int(sum(test_flags[i] for i, r in enumerate(test) if r["predicted_classes"][0] == pair)),
               "loc_caught": int(sum(test_flags[i] and r["truth"] == "Loc" for i, r in enumerate(test)
                                     if r["predicted_classes"][0] == pair))}
        for pair in PAIRS}
    Path("wafer_loc_pairwise_fallback_eval.json").write_text(json.dumps(report, indent=2) + "\n")
    with Path("wafer_loc_pairwise_fallback_cases.jsonl").open("w") as out:
        for i, r in enumerate(test):
            out.write(json.dumps({"image": r["image"], "truth": r["truth"],
                                  "baseline_label": r["predicted_classes"][0],
                                  "baseline_route": r["route"], "checker_score": float(scores[i]),
                                  "flag": bool(test_flags[i]),
                                  "route": "review" if test_flags[i] else r["route"]}) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
